//! PUT of each part to its presigned URL.

use std::collections::HashMap;
use std::io::SeekFrom;
use std::path::Path;
use std::time::Duration;

use reqwest::header::{CONTENT_LENGTH, ETAG};
use reqwest::{Body, StatusCode};
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::time::timeout_at;
use tokio_util::io::ReaderStream;

use super::retry::{emit_part_retry, is_transient_status, wait_to_retry, Transient};
use super::store_response::StoreResponse;
use super::{FileLabel, MultipartUploadError};
use crate::api::{ApiClient, UploadPartsRequest};
use crate::cloud::coordinators::upload_transfer::{
    FIRST_ATTEMPT_MIN_SPEED_BPS, MAX_RETRIES, RETRY_MIN_SPEED_BPS,
};

/// Number of parts signed by one parts request. At the 32 MiB minimum part
/// size this is 256 MiB, which uploads well within the 7-day URL lifetime.
const PART_URL_WINDOW: usize = 8;

/// Error code in a 400 body when S3 closed a part PUT whose body was too slow.
const REQUEST_TIMEOUT_CODE: &str = "RequestTimeout";

/// Hard deadline for a single part PUT. The upload client has no timeout of
/// its own. A retry of a full part gets all of this time. A 32 MiB part needs
/// 0.67 Mbit/s to finish within it.
const PART_UPLOAD_TIMEOUT: Duration = Duration::from_secs(400);

/// Latency time for each attempt of a part.
const PART_LATENCY_FLOOR: Duration = Duration::from_secs(2);

/// Bytes read from the file at a time to hash or send a part.
pub(super) const READ_BUFFER_BYTES: usize = 256 * 1024;

/// Returns the time limit for one part PUT attempt.
///
/// The limit is the part transfer time at the minimum speed plus the latency
/// time. The minimum speed starts at 1 Mbit/s and halves on each retry, but it
/// is not less than 0.5 Mbit/s. The limit is not more than
/// [`PART_UPLOAD_TIMEOUT`].
fn part_timeout(len: usize, attempt: u32) -> Duration {
    let speed_bps =
        (FIRST_ATTEMPT_MIN_SPEED_BPS / 2f64.powi(attempt as i32)).max(RETRY_MIN_SPEED_BPS);
    let transfer = Duration::from_secs_f64(len as f64 * 8.0 / speed_bps);
    (transfer + PART_LATENCY_FLOOR).min(PART_UPLOAD_TIMEOUT)
}

/// A part's byte range in the file.
pub(super) struct FilePart<'a> {
    pub(super) path: &'a Path,
    pub(super) offset: u64,
    pub(super) len: usize,
}

impl FilePart<'_> {
    /// Streams the range from disk, so an upload holds only a small buffer of
    /// the part.
    async fn body(&self) -> std::io::Result<Body> {
        let mut file = File::open(self.path).await?;
        file.seek(SeekFrom::Start(self.offset)).await?;
        let stream = ReaderStream::with_capacity(file.take(self.len as u64), READ_BUFFER_BYTES);
        Ok(Body::wrap_stream(stream))
    }
}

pub(super) struct PartTracker<'a> {
    pub(super) client: &'a ApiClient,
    pub(super) org_id: &'a str,
    pub(super) upload_id: &'a str,
    pub(super) part_count: u32,
    pub(super) file: FileLabel<'a>,
    pub(super) urls: HashMap<u32, String>,
}

impl PartTracker<'_> {
    /// PUT `part` and return its ETag, fetching fresh URLs when none is known
    /// or the known one no longer works.
    pub(super) async fn send(
        &mut self,
        part_number: u32,
        part: FilePart<'_>,
    ) -> Result<String, MultipartUploadError> {
        for _ in 0..MAX_RETRIES {
            if !self.urls.contains_key(&part_number) {
                self.fetch(part_number).await?;
            }
            let url = self
                .urls
                .get(&part_number)
                .ok_or_else(|| format!("backend returned no URL for part {part_number}"))?;
            if let Some(etag) = put_part(self.client, url, &part, &self.file).await? {
                return Ok(etag);
            }
            tracing::info!(
                trace_id = self.file.trace_id,
                part_number,
                "part URL expired; requesting fresh URLs"
            );
            emit_part_retry(&self.file, 0, "url_expired", Duration::ZERO);
            self.urls.clear();
        }
        Err(MultipartUploadError::Retry(format!(
            "part {part_number} of {} got an expired URL {MAX_RETRIES} times",
            self.file.cloud_filepath
        )))
    }

    /// Fetch URLs for the next [`PART_URL_WINDOW`] parts from `first`.
    async fn fetch(&mut self, first: u32) -> Result<(), MultipartUploadError> {
        let part_numbers = (first..=self.part_count).take(PART_URL_WINDOW).collect();
        let request = UploadPartsRequest {
            upload_id: self.upload_id.to_string(),
            part_numbers,
        };
        let response = self
            .client
            .upload_parts(self.org_id, &[request])
            .await
            .map_err(|error| format!("failed to fetch part URLs: {error}"))?;
        if response
            .missing_upload_ids
            .iter()
            .any(|id| id == self.upload_id)
        {
            return Err(MultipartUploadError::UploadMissing(format!(
                "the backend no longer holds upload {}",
                self.upload_id
            )));
        }
        let upload = response
            .uploads
            .into_iter()
            .find(|upload| upload.upload_id == self.upload_id)
            .ok_or_else(|| format!("parts response has no entry for upload {}", self.upload_id))?;
        self.urls = upload.part_urls;
        Ok(())
    }
}

/// Result of one PUT attempt of a part.
enum PartAttempt {
    Uploaded(String),
    /// 403, 404, or a 400 that names an expired token. The presigned URL has
    /// expired or its upload is gone. The parts route tells which.
    Expired,
    Transient(Transient),
    Rejected(String),
}

/// PUT one part, retrying transport errors, timeouts and transient statuses.
/// Returns the part's ETag, or `None` when the URL has expired.
async fn put_part(
    client: &ApiClient,
    url: &str,
    part: &FilePart<'_>,
    file: &FileLabel<'_>,
) -> Result<Option<String>, String> {
    let mut attempt: u32 = 0;
    loop {
        let reason = match attempt_part(client, url, part, attempt).await {
            PartAttempt::Uploaded(etag) => return Ok(Some(etag)),
            PartAttempt::Expired => return Ok(None),
            PartAttempt::Rejected(message) => return Err(message),
            PartAttempt::Transient(reason) => reason,
        };
        wait_to_retry(client, file, "part PUT", &mut attempt, reason).await?;
    }
}

async fn attempt_part(
    client: &ApiClient,
    url: &str,
    part: &FilePart<'_>,
    attempt: u32,
) -> PartAttempt {
    let deadline = part_timeout(part.len, attempt);
    let expires_at = tokio::time::Instant::now() + deadline;
    let body = match part.body().await {
        Ok(body) => body,
        Err(error) => return PartAttempt::Rejected(format!("part read failed: {error}")),
    };
    // No Authorization header. The presigned URL carries its own signature.
    let request = client
        .raw_client()
        .put(url)
        .header(CONTENT_LENGTH, part.len);
    let send = request.body(body).send();
    let response = match timeout_at(expires_at, send).await {
        Ok(Ok(response)) => response,
        Ok(Err(error)) => {
            let error = error.without_url();
            tracing::warn!(error = ?error, attempt, "part PUT transport error");
            return PartAttempt::Transient(Transient::Transport);
        }
        Err(_elapsed) => {
            tracing::warn!(
                attempt,
                timeout_ms = deadline.as_millis(),
                bytes = part.len,
                "part PUT timed out"
            );
            return PartAttempt::Transient(Transient::Timeout);
        }
    };
    let status = response.status();
    if status.is_success() {
        return match response
            .headers()
            .get(ETAG)
            .and_then(|etag| etag.to_str().ok())
        {
            Some(etag) => PartAttempt::Uploaded(etag.to_string()),
            None => {
                PartAttempt::Rejected(format!("part PUT returned HTTP {status} without an ETag"))
            }
        };
    }
    if matches!(status, StatusCode::FORBIDDEN | StatusCode::NOT_FOUND) {
        return PartAttempt::Expired;
    }
    if is_transient_status(status) {
        return PartAttempt::Transient(Transient::Status(status));
    }
    let Ok(body) = timeout_at(expires_at, response.text()).await else {
        tracing::warn!(attempt, %status, "part PUT error body timed out");
        return PartAttempt::Transient(Transient::Timeout);
    };
    let body = body.unwrap_or_default();
    if status == StatusCode::BAD_REQUEST {
        let response = StoreResponse::parse(&body);
        if response.url_expired() {
            return PartAttempt::Expired;
        }
        if response.code.as_deref() == Some(REQUEST_TIMEOUT_CODE) {
            return PartAttempt::Transient(Transient::Status(status));
        }
    }
    PartAttempt::Rejected(format!("part PUT failed with HTTP {status}: {body}"))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::time::Instant;

    use tempfile::NamedTempFile;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::cloud::coordinators::multipart::test_support::{client, file};

    const PART_SIZE: usize = 32 * 1024 * 1024;
    const ETAG_VALUE: &str = "\"etag-1\"";

    fn stored() -> ResponseTemplate {
        ResponseTemplate::new(200).insert_header("etag", ETAG_VALUE)
    }

    fn source(bytes: &[u8]) -> NamedTempFile {
        let mut source = NamedTempFile::new().unwrap();
        source.write_all(bytes).unwrap();
        source
    }

    fn part_of(source: &NamedTempFile, offset: u64, len: usize) -> FilePart<'_> {
        let path = source.path();
        FilePart { path, offset, len }
    }

    #[test]
    fn part_timeout_small_part_halves_speed_once() {
        // 19,291 bytes at 1 Mbit/s, then 0.5 Mbit/s, plus 2s latency.
        assert_eq!(part_timeout(19_291, 0).as_millis(), 2_154);
        for attempt in 1..MAX_RETRIES {
            assert_eq!(part_timeout(19_291, attempt).as_millis(), 2_308);
        }
    }

    #[test]
    fn part_timeout_full_part_is_capped_on_retry() {
        // 32 MiB at 1 Mbit/s is 268.4s; at 0.5 Mbit/s it is more than the cap.
        assert_eq!(part_timeout(PART_SIZE, 0).as_millis(), 270_435);
        for attempt in 1..MAX_RETRIES {
            assert_eq!(part_timeout(PART_SIZE, attempt), PART_UPLOAD_TIMEOUT);
        }
    }

    #[tokio::test]
    async fn put_part_retries_a_stalled_small_part_without_backoff() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/upload"))
            .respond_with(stored().set_delay(Duration::from_secs(30)))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(path("/upload"))
            .respond_with(stored())
            .mount(&server)
            .await;
        let client = client(server.uri());
        let url = format!("{}/upload", server.uri());
        let source = source(&[0u8; 19_291]);
        let part = part_of(&source, 0, 19_291);

        let started = Instant::now();
        let etag = put_part(&client, &url, &part, &file())
            .await
            .expect("put_part");

        assert_eq!(etag.as_deref(), Some(ETAG_VALUE));
        // The first deadline is about 2.2s. A 1s backoff makes this more than 3s.
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(server.received_requests().await.expect("requests").len(), 2);
    }

    #[tokio::test]
    async fn attempt_part_classifies_every_status() {
        let cases = [
            ("200", stored(), "uploaded"),
            (
                "204",
                ResponseTemplate::new(204).insert_header("etag", ETAG_VALUE),
                "uploaded",
            ),
            ("200 without ETag", ResponseTemplate::new(200), "rejected"),
            ("403", ResponseTemplate::new(403), "expired"),
            ("404", ResponseTemplate::new(404), "expired"),
            (
                "400 ExpiredToken",
                ResponseTemplate::new(400)
                    .set_body_string("<Error><Code>ExpiredToken</Code></Error>"),
                "expired",
            ),
            (
                "400 Request has expired",
                ResponseTemplate::new(400).set_body_string(
                    "<Error><Code>AccessDenied</Code>\
                     <Message>Request has expired</Message></Error>",
                ),
                "expired",
            ),
            (
                "400 RequestTimeout",
                ResponseTemplate::new(400)
                    .set_body_string("<Error><Code>RequestTimeout</Code></Error>"),
                "transient",
            ),
            ("408", ResponseTemplate::new(408), "transient"),
            ("429", ResponseTemplate::new(429), "transient"),
            ("500", ResponseTemplate::new(500), "transient"),
            ("502", ResponseTemplate::new(502), "transient"),
            ("503", ResponseTemplate::new(503), "transient"),
            ("504", ResponseTemplate::new(504), "transient"),
            (
                "400 unrelated body",
                ResponseTemplate::new(400).set_body_string("bad"),
                "rejected",
            ),
            ("401", ResponseTemplate::new(401), "rejected"),
            ("409", ResponseTemplate::new(409), "rejected"),
            ("422", ResponseTemplate::new(422), "rejected"),
        ];
        for (label, response, expected) in cases {
            let server = MockServer::start().await;
            Mock::given(method("PUT"))
                .and(path("/upload"))
                .respond_with(response)
                .mount(&server)
                .await;
            let url = format!("{}/upload", server.uri());

            let source = source(b"part");
            let attempt =
                attempt_part(&client(server.uri()), &url, &part_of(&source, 0, 4), 0).await;

            let actual = match attempt {
                PartAttempt::Uploaded(etag) => {
                    assert_eq!(etag, ETAG_VALUE, "status {label}");
                    "uploaded"
                }
                PartAttempt::Expired => "expired",
                PartAttempt::Transient(_) => "transient",
                PartAttempt::Rejected(_) => "rejected",
            };
            assert_eq!(actual, expected, "status {label}");
        }
    }

    #[tokio::test]
    async fn attempt_part_sends_its_range_of_the_file() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .respond_with(stored())
            .mount(&server)
            .await;
        let source = source(b"skip-part-rest");
        let part = part_of(&source, 5, 4);

        attempt_part(&client(server.uri()), &server.uri(), &part, 0).await;

        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests[0].body, b"part");
        assert_eq!(requests[0].headers["content-length"], "4");
    }
}
