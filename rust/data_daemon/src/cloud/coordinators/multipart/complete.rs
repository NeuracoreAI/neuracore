//! Complete request of a multipart upload.

use std::time::Duration;

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use reqwest::StatusCode;
use serde::Serialize;
use tokio::time::timeout;

use super::retry::{is_transient_status, wait_to_retry, Transient};
use super::store_response::StoreResponse;
use super::{FileLabel, MultipartUploadError};
use crate::api::ApiClient;
use crate::state::UploadedParts;

/// Error codes of a Complete request whose upload is gone or whose listed
/// parts the store does not hold.
const MISSING_UPLOAD_ERRORS: [&str; 3] = ["NoSuchUpload", "NoSuchPart", "InvalidPart"];
/// Response header with the object's CRC32C. A store that does not send it
/// puts `<ChecksumCRC32C>` in the response body.
const CRC32C_HEADER: &str = "x-amz-checksum-crc32c";

/// Hard deadline for a single Complete request.
const COMPLETE_TIMEOUT: Duration = Duration::from_secs(200);

enum CompleteAttempt {
    /// The store completed the upload. Holds the CRC32C it returned, if any.
    Completed(Option<String>),
    /// The upload is gone, a listed part does not match, or the URL expired.
    Missing(String),
    Transient(Transient),
    Rejected(String),
}

/// Complete the upload with `parts`, retrying transport errors, timeouts and
/// transient statuses. Returns the CRC32C of the object.
pub(super) async fn complete_upload(
    client: &ApiClient,
    url: &str,
    parts: &UploadedParts,
    file: &FileLabel<'_>,
) -> Result<u32, MultipartUploadError> {
    let body = complete_body(parts);
    let mut attempt: u32 = 0;
    loop {
        let reason = match attempt_complete(client, url, &body).await {
            CompleteAttempt::Completed(Some(crc32c)) => {
                return decode_crc32c(&crc32c).ok_or_else(|| {
                    MultipartUploadError::UploadMissing(format!(
                        "Complete of {} returned a malformed CRC32C {crc32c}",
                        file.cloud_filepath
                    ))
                });
            }
            CompleteAttempt::Completed(None) => {
                return Err(MultipartUploadError::UploadMissing(format!(
                    "Complete of {} returned no CRC32C",
                    file.cloud_filepath
                )));
            }
            CompleteAttempt::Missing(message) => {
                return Err(MultipartUploadError::UploadMissing(message))
            }
            CompleteAttempt::Rejected(message) => return Err(MultipartUploadError::Retry(message)),
            CompleteAttempt::Transient(reason) => reason,
        };
        wait_to_retry(client, file, "Complete", &mut attempt, reason).await?;
    }
}

async fn attempt_complete(client: &ApiClient, url: &str, body: &str) -> CompleteAttempt {
    let exchange = async {
        // No Authorization header. The presigned URL carries its own signature.
        let response = client
            .raw_client()
            .post(url)
            .body(body.to_string())
            .send()
            .await?;
        let status = response.status();
        let header_crc32c = response
            .headers()
            .get(CRC32C_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_string);
        let response_body = response.text().await?;
        Ok::<_, reqwest::Error>((status, header_crc32c, response_body))
    };
    let (status, header_crc32c, response_body) = match timeout(COMPLETE_TIMEOUT, exchange).await {
        Ok(Ok(exchange)) => exchange,
        Ok(Err(error)) => {
            let error = error.without_url();
            tracing::warn!(error = ?error, "Complete transport error");
            return CompleteAttempt::Transient(Transient::Transport);
        }
        Err(_elapsed) => {
            tracing::warn!("Complete timed out");
            return CompleteAttempt::Transient(Transient::Timeout);
        }
    };
    let response = StoreResponse::parse(&response_body);
    // A store can answer 200 with an error in the body.
    if status.is_success() && response.code.is_none() {
        return CompleteAttempt::Completed(header_crc32c.or(response.checksum_crc32c));
    }
    if matches!(status, StatusCode::FORBIDDEN | StatusCode::NOT_FOUND)
        || response
            .code
            .as_deref()
            .is_some_and(|code| MISSING_UPLOAD_ERRORS.contains(&code))
        || response.url_expired()
    {
        return CompleteAttempt::Missing(format!(
            "Complete failed with HTTP {status}: {response_body}"
        ));
    }
    if is_transient_status(status) {
        return CompleteAttempt::Transient(Transient::Status(status));
    }
    CompleteAttempt::Rejected(format!(
        "Complete failed with HTTP {status}: {response_body}"
    ))
}

/// Body of a Complete request.
#[derive(Serialize)]
#[serde(rename = "CompleteMultipartUpload")]
struct CompleteMultipartUpload<'a> {
    #[serde(rename = "Part")]
    parts: Vec<CompletedPart<'a>>,
}

#[derive(Serialize)]
struct CompletedPart<'a> {
    #[serde(rename = "PartNumber")]
    part_number: u32,
    #[serde(rename = "ETag")]
    etag: &'a str,
}

fn complete_body(parts: &UploadedParts) -> String {
    let body = CompleteMultipartUpload {
        parts: parts
            .iter()
            .map(|(&part_number, etag)| CompletedPart { part_number, etag })
            .collect(),
    };
    quick_xml::se::to_string(&body).expect("the Complete body is always serializable")
}

fn decode_crc32c(encoded: &str) -> Option<u32> {
    let bytes: [u8; 4] = BASE64.decode(encoded.trim()).ok()?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::cloud::coordinators::multipart::test_support::client;

    #[test]
    fn the_complete_body_lists_every_part_in_order_with_escaped_etags() {
        let parts =
            UploadedParts::from([(2, "\"etag-2\"".to_string()), (1, "\"a&b<c>\"".to_string())]);

        assert_eq!(
            complete_body(&parts),
            "<CompleteMultipartUpload>\
             <Part><PartNumber>1</PartNumber><ETag>\"a&amp;b&lt;c&gt;\"</ETag></Part>\
             <Part><PartNumber>2</PartNumber><ETag>\"etag-2\"</ETag></Part>\
             </CompleteMultipartUpload>"
        );
    }

    #[tokio::test]
    async fn attempt_complete_classifies_every_response() {
        let error = |status: u16, code: &str| {
            ResponseTemplate::new(status)
                .set_body_string(format!("<Error><Code>{code}</Code></Error>"))
        };
        let cases = [
            (
                "200 with the CRC in the header",
                ResponseTemplate::new(200)
                    .insert_header(CRC32C_HEADER, "4waSgw==")
                    .set_body_string("<CompleteMultipartUploadResult/>"),
                "completed 4waSgw==",
            ),
            (
                "200 with the CRC in the body",
                ResponseTemplate::new(200).set_body_string(
                    "<CompleteMultipartUploadResult>\
                     <ChecksumCRC32C>4waSgw==</ChecksumCRC32C>\
                     </CompleteMultipartUploadResult>",
                ),
                "completed 4waSgw==",
            ),
            (
                "200 with the CRC in the header and the body",
                ResponseTemplate::new(200)
                    .insert_header(CRC32C_HEADER, "4waSgw==")
                    .set_body_string("<ChecksumCRC32C>AAAAAA==</ChecksumCRC32C>"),
                "completed 4waSgw==",
            ),
            (
                "200 without a CRC",
                ResponseTemplate::new(200).set_body_string("<CompleteMultipartUploadResult/>"),
                "completed none",
            ),
            (
                "200 with InternalError",
                error(200, "InternalError"),
                "rejected",
            ),
            (
                "200 with NoSuchUpload",
                error(200, "NoSuchUpload"),
                "missing",
            ),
            ("404 NoSuchUpload", error(404, "NoSuchUpload"), "missing"),
            ("404 NoSuchPart", error(404, "NoSuchPart"), "missing"),
            ("400 InvalidPart", error(400, "InvalidPart"), "missing"),
            ("400 ExpiredToken", error(400, "ExpiredToken"), "missing"),
            ("403", ResponseTemplate::new(403), "missing"),
            ("408", ResponseTemplate::new(408), "transient"),
            ("429", ResponseTemplate::new(429), "transient"),
            ("500", ResponseTemplate::new(500), "transient"),
            ("502", ResponseTemplate::new(502), "transient"),
            ("503", ResponseTemplate::new(503), "transient"),
            ("504", ResponseTemplate::new(504), "transient"),
            ("400 MalformedXML", error(400, "MalformedXML"), "rejected"),
        ];
        for (label, response, expected) in cases {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/complete"))
                .respond_with(response)
                .mount(&server)
                .await;
            let url = format!("{}/complete", server.uri());

            let attempt = attempt_complete(&client(server.uri()), &url, "<body/>").await;

            let actual = match attempt {
                CompleteAttempt::Completed(crc32c) => {
                    format!("completed {}", crc32c.as_deref().unwrap_or("none"))
                }
                CompleteAttempt::Missing(_) => "missing".to_string(),
                CompleteAttempt::Transient(_) => "transient".to_string(),
                CompleteAttempt::Rejected(_) => "rejected".to_string(),
            };
            assert_eq!(actual, expected, "{label}");
        }
    }

    #[test]
    fn decode_crc32c_reads_base64_of_four_big_endian_bytes() {
        assert_eq!(decode_crc32c("4waSgw=="), Some(0xE306_9283));
        assert_eq!(decode_crc32c("AAAA"), None);
        assert_eq!(decode_crc32c("not base64"), None);
    }
}
