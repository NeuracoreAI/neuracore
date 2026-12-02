//! Wire-level resumable-upload transfer mechanics.
//!
//! The per-file and per-chunk PUT machinery the upload coordinator
//! ([`super::uploader`]) drives: [`upload_one_file`] streams a single on-disk
//! artefact as 16 MiB chunks to the GCS resumable session URI, handling the
//! 308-continue, 410-session-expired, and 401-auth-refresh transitions, and
//! verifies the server-side CRC32C checksum on completion.

use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use bytes::Bytes;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE};
use reqwest::StatusCode;
use tokio::fs::File;
use tokio::io::{AsyncReadExt, AsyncSeekExt};
use tokio::time::{sleep, timeout};

use super::status::StatusUpdate;
use crate::api::ApiClient;
use crate::cloud::OrgIdRx;
use crate::state::{DaemonEvent, EventBus, TraceRecord, TraceWriteHandle};

/// Chunk size used for resumable uploads.
///
/// Must be a multiple of 256 KiB (the GCS resumable-upload requirement for
/// every non-final chunk); 16 MiB = 64 × 256 KiB. Larger chunks raise peak
/// throughput on fast links (fewer sequential PUTs) at the cost of coarser
/// upload-progress granularity, higher per-upload memory, and a higher minimum
/// sustained speed: a chunk must transfer within `CHUNK_UPLOAD_TIMEOUT` (200 s),
/// so the minimum sustained speed is `CHUNK_SIZE / CHUNK_UPLOAD_TIMEOUT`
/// (16 MiB / 200 s ≈ 0.67 Mbit/s).
pub const CHUNK_SIZE: usize = 16 * 1024 * 1024;
/// Persist `bytes_uploaded` to SQLite only every Nth chunk (plus once when the
/// file finishes), instead of every chunk. The per-chunk write took the store's
/// single `write_guard` once per 16 MiB and, at `MAX_CONCURRENT_UPLOADS`
/// in-flight files, serialised all uploads against each other and against the
/// notifiers/progress reporter — eroding the stop-recording SLA. Resume
/// correctness does not depend on this value: the 308-continue path
/// (`parse_resume_offset`) re-derives the committed offset from the server on
/// restart, so a stale DB offset only costs re-sending at most this many chunks.
const PROGRESS_PERSIST_EVERY_CHUNKS: u32 = 4;
/// Maximum retries for a single chunk, part or Complete request.
pub(crate) const MAX_RETRIES: u32 = 5;
/// Hard deadline for a single chunk PUT. Belt-and-braces over the reqwest
/// client-level timeout, which can silently fail to fire for direct GCS
/// resumable session URI uploads. A retry of a full chunk gets all of this time.
const CHUNK_UPLOAD_TIMEOUT: Duration = Duration::from_secs(200);
/// Latency time for each attempt of a chunk.
const CHUNK_LATENCY_FLOOR: Duration = Duration::from_secs(2);
/// Chunks smaller than this are small files: one request sends the whole file.
const SMALL_CHUNK_BYTES: usize = 1024 * 1024;
/// Minimum transfer speed for the first attempt, in bits per second.
pub(crate) const FIRST_ATTEMPT_MIN_SPEED_BPS: f64 = 1_000_000.0;
/// Lowest minimum transfer speed for a retry, in bits per second.
pub(crate) const RETRY_MIN_SPEED_BPS: f64 = 500_000.0;

/// Returns the time limit for one chunk PUT attempt.
///
/// The limit is the chunk transfer time at the minimum speed plus the latency
/// time. The minimum speed starts at 1 Mbit/s and halves on each retry, but it
/// is not less than 0.5 Mbit/s. The limit is not more than
/// [`CHUNK_UPLOAD_TIMEOUT`].
fn chunk_timeout(len: usize, attempt: u32) -> Duration {
    let speed_bps =
        (FIRST_ATTEMPT_MIN_SPEED_BPS / 2f64.powi(attempt as i32)).max(RETRY_MIN_SPEED_BPS);
    let transfer = Duration::from_secs_f64(len as f64 * 8.0 / speed_bps);
    (transfer + CHUNK_LATENCY_FLOOR).min(CHUNK_UPLOAD_TIMEOUT)
}

/// Outcome of [`upload_one_file`]. Carries a refreshed `session_uri` when the
/// server expired the original one mid-upload so the caller can persist it
/// for restart-resume.
pub(crate) struct UploadFileOutcome {
    pub(crate) bytes_uploaded: i64,
    pub(crate) final_session_uri: Option<String>,
}

/// Why [`upload_one_file`] gave up.
pub(crate) enum UploadFileError {
    /// Transient or unclassified: the caller rolls the trace back to `retrying`.
    Retry(String),
    /// The session-URI refetch got 410 `RECORDING_CANCELLED`.
    RecordingCancelled,
    /// The session-URI refetch got 404.
    RecordingNotFound,
}

impl From<String> for UploadFileError {
    fn from(message: String) -> Self {
        UploadFileError::Retry(message)
    }
}

/// Asks the backend for a new resumable session after the current one expired
/// or stalled. `reason` is only used for the retry perf event.
#[allow(clippy::too_many_arguments)]
async fn fetch_fresh_session(
    client: &Arc<ApiClient>,
    org_id: &str,
    recording_id: &str,
    cloud_filepath: &str,
    content_type: &str,
    recording_index: i64,
    trace_id: &str,
    reason: &str,
) -> Result<String, UploadFileError> {
    crate::perf_events::emit(
        "retry_backoff",
        "scheduled",
        Some(recording_index),
        Some(trace_id),
        None,
        serde_json::json!({
            "retry_domain": "upload",
            "reason": reason,
            "filename": cloud_filepath,
            "backoff_ms": 0,
        }),
    );
    match client
        .fetch_resumable_upload_url(org_id, recording_id, cloud_filepath, content_type)
        .await
    {
        Ok(new_uri) => Ok(new_uri),
        Err(error) if error.is_recording_cancelled() => Err(UploadFileError::RecordingCancelled),
        Err(error) if error.is_not_found() => Err(UploadFileError::RecordingNotFound),
        Err(error) => Err(UploadFileError::Retry(format!(
            "failed to fetch fresh session URI: {error}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn upload_one_file(
    client: &Arc<ApiClient>,
    trace_writer: &TraceWriteHandle,
    bus: &EventBus,
    org_rx: &OrgIdRx,
    status_tx: &tokio::sync::mpsc::UnboundedSender<StatusUpdate>,
    trace: &TraceRecord,
    recording_id: &str,
    local_path: &std::path::Path,
    cloud_filepath: &str,
    content_type: &str,
    session_uri: String,
) -> Result<UploadFileOutcome, UploadFileError> {
    let metadata = tokio::fs::metadata(local_path)
        .await
        .map_err(|error| format!("stat {} failed: {error}", local_path.display()))?;
    let total_bytes = metadata.len();
    let original_uri = session_uri.clone();

    let mut file = File::open(local_path)
        .await
        .map_err(|error| format!("open {} failed: {error}", local_path.display()))?;
    let mut offset: u64 = 0;
    let mut crc: u32 = 0;
    let mut server_crc: Option<u32> = None;
    let mut finalised = false;
    let mut session_uri = session_uri;
    let recording_index = trace.recording_index;
    let trace_id = trace.trace_id.clone();
    let Some(org_id) = org_rx.borrow().clone() else {
        return Err(UploadFileError::Retry(
            "no current org_id configured; cannot refresh session URI".to_string(),
        ));
    };

    tracing::info!(
        trace_id,
        path = %local_path.display(),
        bytes = total_bytes,
        "starting file upload"
    );
    let upload_started = Instant::now();
    let mut chunks_since_persist: u32 = 0;
    let mut last_persisted_offset: u64 = 0;
    // Bound consecutive iterations that make no forward progress (e.g. a peer
    // returning repeated zero-advance 308s) so a misbehaving server cannot wedge
    // this upload task — and its concurrency permit — in an infinite loop.
    let mut stalled_iterations: u32 = 0;
    // A stalled small file gets one new session; a second stall retries on it.
    let mut swapped_session_on_stall = false;
    while offset < total_bytes {
        let offset_before = offset;
        let chunk_end = (offset + CHUNK_SIZE as u64).min(total_bytes) - 1;
        let chunk_len = (chunk_end - offset + 1) as usize;
        let mut buffer = vec![0u8; chunk_len];
        file.seek(std::io::SeekFrom::Start(offset))
            .await
            .map_err(|error| format!("seek failed: {error}"))?;
        file.read_exact(&mut buffer)
            .await
            .map_err(|error| format!("read failed: {error}"))?;
        let chunk = Bytes::from(buffer);
        let is_final = chunk_end + 1 == total_bytes;

        let outcome = put_chunk(
            client,
            PutChunkRequest {
                session_uri: &session_uri,
                chunk: chunk.clone(),
                chunk_start: offset,
                chunk_end,
                total_bytes,
                is_final,
                recording_index,
                trace_id: &trace_id,
                cloud_filepath,
                swap_session_on_stall: !swapped_session_on_stall
                    && offset == 0
                    && is_final
                    && chunk_len < SMALL_CHUNK_BYTES,
            },
        )
        .await?;
        match outcome {
            PutChunkOutcome::Accepted { headers, body } => {
                crc = crc32c::crc32c_append(crc, &chunk);
                if is_final {
                    server_crc = extract_server_crc32c(&headers, &body);
                    finalised = true;
                }
                offset += chunk_len as u64;
            }
            PutChunkOutcome::Incomplete { headers } => {
                // 308 — the server reports how much it actually committed via
                // the Range header. GCS commits in 256 KiB units, so it can
                // accept only a *prefix* of a 16 MiB chunk. We must hash exactly
                // the committed prefix: hashing the whole chunk then resuming at
                // `server_offset` re-reads — and re-hashes — the uncommitted
                // tail on the next iteration, double-counting it into the local
                // checksum and failing the final compare with a spurious mismatch.
                let server_offset = parse_resume_offset(&headers).unwrap_or(offset);
                match resume_decision(offset, chunk_len, server_offset) {
                    ResumeDecision::Behind => {
                        return Err(UploadFileError::Retry(format!(
                            "server resume offset {server_offset} is behind local offset \
                             {offset}; refusing to corrupt {}",
                            local_path.display()
                        )));
                    }
                    ResumeDecision::Ahead { new_offset } => {
                        // Server has bytes we didn't send this session (e.g. a
                        // prior session) and can't re-hash — accept its view but
                        // flag the local checksum untrustworthy.
                        tracing::warn!(
                            server_offset,
                            local_offset = offset + chunk_len as u64,
                            path = %local_path.display(),
                            "server resume offset is ahead of local; skipping local checksum"
                        );
                        crc = crc32c::crc32c_append(crc, &chunk);
                        server_crc = None;
                        offset = new_offset;
                    }
                    ResumeDecision::Committed {
                        hash_len,
                        new_offset,
                    } => {
                        // Fold in only the committed prefix; the tail is re-sent
                        // (and hashed) on the next read, so every byte is hashed
                        // exactly once.
                        crc = crc32c::crc32c_append(crc, &chunk[..hash_len]);
                        offset = new_offset;
                    }
                }
            }
            PutChunkOutcome::SessionExpired => {
                tracing::info!(
                    trace_id,
                    path = %local_path.display(),
                    "upload session expired; requesting fresh URI"
                );
                session_uri = fetch_fresh_session(
                    client,
                    &org_id,
                    recording_id,
                    cloud_filepath,
                    content_type,
                    recording_index,
                    &trace_id,
                    "session_expired",
                )
                .await?;
                // A new session means the server has zero bytes for this file;
                // restart from offset 0 and rehash.
                offset = 0;
                crc = 0;
                server_crc = None;
                continue;
            }
            PutChunkOutcome::Stalled => {
                swapped_session_on_stall = true;
                tracing::info!(
                    trace_id,
                    path = %local_path.display(),
                    "upload stalled; requesting fresh URI"
                );
                session_uri = fetch_fresh_session(
                    client,
                    &org_id,
                    recording_id,
                    cloud_filepath,
                    content_type,
                    recording_index,
                    &trace_id,
                    "stalled",
                )
                .await?;
                offset = 0;
                crc = 0;
                server_crc = None;
                continue;
            }
            PutChunkOutcome::Failed { status, body } => {
                return Err(UploadFileError::Retry(format!(
                    "upload failed with HTTP {status} for {}: {body}",
                    local_path.display()
                )));
            }
        }

        if offset > offset_before {
            stalled_iterations = 0;
        } else {
            stalled_iterations += 1;
            if stalled_iterations >= MAX_RETRIES {
                return Err(UploadFileError::Retry(format!(
                    "upload of {} stalled at offset {offset}: server reported no \
                     progress after {MAX_RETRIES} consecutive attempts",
                    local_path.display()
                )));
            }
        }

        bus.publish(DaemonEvent::UploadProgress {
            trace_id: trace_id.clone(),
            recording_index,
            bytes_uploaded: offset as i64,
            total_bytes: Some(total_bytes as i64),
        });
        let _ = status_tx.send(StatusUpdate::in_progress(
            recording_index,
            trace_id.clone(),
            offset as i64,
        ));
        // Persist the rolling progress on a coarse cadence (not every chunk):
        // the in-memory bus/status updates above are debounced downstream, and
        // only the SQLite write contends on the shared write_guard. Resume
        // correctness comes from the server's 308 offset, not this row.
        chunks_since_persist += 1;
        if chunks_since_persist >= PROGRESS_PERSIST_EVERY_CHUNKS {
            persist_upload_offset(trace_writer, &trace_id, offset);
            chunks_since_persist = 0;
            last_persisted_offset = offset;
        }
    }

    // The loop can end on a 308 without a 2xx; only a 2xx means the object
    // exists, so ask the server for the upload's status.
    if !finalised {
        let outcome = put_chunk(
            client,
            PutChunkRequest {
                session_uri: &session_uri,
                chunk: Bytes::new(),
                chunk_start: total_bytes,
                chunk_end: total_bytes,
                total_bytes,
                is_final: true,
                recording_index,
                trace_id: &trace_id,
                cloud_filepath,
                swap_session_on_stall: false,
            },
        )
        .await?;
        if !matches!(outcome, PutChunkOutcome::Accepted { .. }) {
            return Err(format!(
                "upload of {} was not finalised by the server",
                local_path.display()
            )
            .into());
        }
    }

    // Persist the final offset once so the DB row reflects the completed bytes
    // even if the last persisted checkpoint was several chunks back.
    if offset != last_persisted_offset {
        persist_upload_offset(trace_writer, &trace_id, offset);
    }

    tracing::info!(
        trace_id,
        path = %local_path.display(),
        bytes = total_bytes,
        elapsed_ms = upload_started.elapsed().as_millis(),
        "file upload complete"
    );
    if let Some(expected) = server_crc {
        if expected != crc {
            return Err(UploadFileError::Retry(format!(
                "crc32c mismatch for {}: local={crc:#010x} server={expected:#010x}",
                local_path.display()
            )));
        }
    }
    let final_session_uri = (session_uri != original_uri).then_some(session_uri);
    Ok(UploadFileOutcome {
        bytes_uploaded: total_bytes as i64,
        final_session_uri,
    })
}

/// Persist the rolling `bytes_uploaded` checkpoint for a trace via the
/// coalescing write-behind — fire-and-forget, so a burst of concurrent uploads
/// collapses to one batched row write per flush tick instead of a synchronous
/// transaction each. A missed checkpoint only costs re-sending a few chunks on
/// restart, never correctness (resume uses the server's 308 offset).
fn persist_upload_offset(trace_writer: &TraceWriteHandle, trace_id: &str, offset: u64) {
    trace_writer.upload_progress(trace_id, offset as i64);
}

/// Outcome of a single PUT to the resumable session URI. Returned by
/// [`put_chunk`] so [`upload_one_file`] can dispatch on it without re-parsing
/// status codes.
enum PutChunkOutcome {
    /// 2xx — chunk accepted. Headers/body carry the final response on the
    /// last chunk (the server-side CRC32C lives here).
    Accepted { headers: HeaderMap, body: String },
    /// 308 — chunk accepted but the server wants more bytes. The Range
    /// header tells us where it is.
    Incomplete { headers: HeaderMap },
    /// 410/404 — the resumable session is gone. The caller must call
    /// `/resumable_upload_url` to obtain a fresh one.
    SessionExpired,
    /// The first attempt to send a whole small file timed out. The caller
    /// should start a new session and send the file again, instead of sending
    /// it again to the session that did not answer.
    Stalled,
    /// Any other non-retryable status; the caller surfaces it as a hard
    /// error and lets the upload coordinator roll the trace to `retrying`.
    Failed { status: StatusCode, body: String },
}

/// Data needed to send one chunk and attribute its performance events.
struct PutChunkRequest<'a> {
    session_uri: &'a str,
    chunk: Bytes,
    chunk_start: u64,
    chunk_end: u64,
    total_bytes: u64,
    is_final: bool,
    recording_index: i64,
    trace_id: &'a str,
    cloud_filepath: &'a str,
    swap_session_on_stall: bool,
}

async fn put_chunk(
    client: &Arc<ApiClient>,
    request: PutChunkRequest<'_>,
) -> Result<PutChunkOutcome, String> {
    let PutChunkRequest {
        session_uri,
        chunk,
        chunk_start,
        chunk_end,
        total_bytes,
        is_final,
        recording_index,
        trace_id,
        cloud_filepath,
        swap_session_on_stall,
    } = request;
    let mut headers = HeaderMap::new();
    let content_range = if chunk.is_empty() {
        format!("bytes */{total_bytes}")
    } else if is_final {
        format!("bytes {chunk_start}-{chunk_end}/{total_bytes}")
    } else {
        format!("bytes {chunk_start}-{chunk_end}/*")
    };
    headers.insert(
        CONTENT_RANGE,
        HeaderValue::from_str(&content_range).unwrap(),
    );
    headers.insert(CONTENT_LENGTH, HeaderValue::from(chunk.len() as u64));

    let mut attempt: u32 = 0;
    let mut refreshed_auth = false;
    loop {
        let bearer = match client.auth().bearer_token().await {
            Ok(token) => token,
            Err(error) => {
                tracing::warn!(%error, "uploader could not read auth token");
                return Err(format!("auth load failed: {error}"));
            }
        };
        let mut request_headers = headers.clone();
        request_headers.insert(
            AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {bearer}"))
                .map_err(|error| format!("auth header invalid: {error}"))?,
        );

        // `Bytes` is cheaply cloneable (Arc-backed), so re-sending the
        // same chunk on retry is a refcount bump, not a 16 MiB copy.
        let request = client
            .raw_client()
            .put(session_uri)
            .headers(request_headers)
            .body(chunk.clone())
            .build()
            .map_err(|error| format!("failed to build request: {error}"))?;
        tracing::debug!(
            attempt,
            bytes = chunk.len(),
            chunk_start,
            chunk_end,
            "sending upload chunk"
        );
        let chunk_started = Instant::now();
        let chunk_attempt_deadline = chunk_timeout(chunk.len(), attempt);
        let response =
            match timeout(chunk_attempt_deadline, client.raw_client().execute(request)).await {
                Ok(Ok(response)) => response,
                Ok(Err(error)) => {
                    if attempt + 1 >= MAX_RETRIES {
                        return Err(format!("transport error: {error}"));
                    }
                    attempt += 1;
                    tracing::warn!(%error, attempt, "upload chunk transport error; retrying");
                    let delay = backoff(attempt, client.options().max_backoff);
                    emit_upload_retry(
                        recording_index,
                        trace_id,
                        cloud_filepath,
                        attempt,
                        "transport_error",
                        delay,
                    );
                    sleep(delay).await;
                    continue;
                }
                Err(_elapsed) => {
                    tracing::warn!(
                        attempt,
                        timeout_ms = chunk_attempt_deadline.as_millis(),
                        bytes = chunk.len(),
                        "upload chunk PUT timed out; retrying"
                    );
                    if swap_session_on_stall && attempt == 0 {
                        emit_upload_retry(
                            recording_index,
                            trace_id,
                            cloud_filepath,
                            1,
                            "stalled_new_session",
                            Duration::ZERO,
                        );
                        return Ok(PutChunkOutcome::Stalled);
                    }
                    if attempt + 1 >= MAX_RETRIES {
                        return Err(format!(
                            "chunk PUT timed out after {}ms ({MAX_RETRIES} attempts exhausted)",
                            chunk_attempt_deadline.as_millis()
                        ));
                    }
                    attempt += 1;
                    // Retry immediately. The timeout was the wait.
                    emit_upload_retry(
                        recording_index,
                        trace_id,
                        cloud_filepath,
                        attempt,
                        "timeout",
                        Duration::ZERO,
                    );
                    continue;
                }
            };
        tracing::debug!(
            elapsed_ms = chunk_started.elapsed().as_millis(),
            bytes = chunk.len(),
            status = response.status().as_u16(),
            "upload chunk response received"
        );

        let status = response.status();
        let response_headers = response.headers().clone();
        let body = response.text().await.unwrap_or_default();

        if status == StatusCode::UNAUTHORIZED && !refreshed_auth {
            if let Err(error) = client.auth().reload().await {
                return Err(format!("auth reload failed: {error}"));
            }
            refreshed_auth = true;
            emit_upload_retry(
                recording_index,
                trace_id,
                cloud_filepath,
                attempt,
                "auth_refresh",
                Duration::ZERO,
            );
            continue;
        }
        if status.is_success() {
            return Ok(PutChunkOutcome::Accepted {
                headers: response_headers,
                body,
            });
        }
        if status.as_u16() == 308 {
            return Ok(PutChunkOutcome::Incomplete {
                headers: response_headers,
            });
        }
        if matches!(status.as_u16(), 410 | 404) {
            return Ok(PutChunkOutcome::SessionExpired);
        }
        if matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504) && attempt + 1 < MAX_RETRIES {
            attempt += 1;
            tracing::warn!(%status, attempt, "retrying upload chunk after transient failure");
            let delay = backoff(attempt, client.options().max_backoff);
            emit_upload_retry(
                recording_index,
                trace_id,
                cloud_filepath,
                attempt,
                &format!("http_{}", status.as_u16()),
                delay,
            );
            sleep(delay).await;
            continue;
        }
        return Ok(PutChunkOutcome::Failed { status, body });
    }
}

fn emit_upload_retry(
    recording_index: i64,
    trace_id: &str,
    cloud_filepath: &str,
    attempt: u32,
    reason: &str,
    delay: Duration,
) {
    crate::perf_events::emit(
        "retry_backoff",
        "scheduled",
        Some(recording_index),
        Some(trace_id),
        None,
        serde_json::json!({
            "retry_domain": "upload",
            "attempt": attempt,
            "reason": reason,
            "filename": cloud_filepath,
            "backoff_ms": delay.as_secs_f64() * 1_000.0,
        }),
    );
}

/// Exponential backoff (1s, 2s, 4s, …) for a chunk retry, capped at the API
/// client's configured `max_backoff`. At [`MAX_RETRIES`] the cap never binds in
/// production (the largest delay reached is 8s), but exposing it lets tests
/// drive the retry path without real-time sleeps.
pub(crate) fn backoff(attempt: u32, max: Duration) -> Duration {
    let secs = 2u64.saturating_pow(attempt.saturating_sub(1));
    Duration::from_secs(secs).min(max)
}

fn parse_resume_offset(headers: &HeaderMap) -> Option<u64> {
    let value = headers.get("range")?.to_str().ok()?;
    let last = value.split('-').nth(1)?;
    let last_byte: u64 = last.parse().ok()?;
    Some(last_byte + 1)
}

/// How a 308's committed `server_offset` reconciles against the just-sent chunk
/// `[offset, offset + chunk_len)`.
#[derive(Debug, PartialEq, Eq)]
enum ResumeDecision {
    /// Server is behind our local offset — would corrupt the object; abort.
    Behind,
    /// Server is ahead of anything we sent this session (bytes we can't
    /// re-hash); accept its offset but treat the local checksum as unusable.
    Ahead { new_offset: u64 },
    /// Server committed `hash_len` bytes of this chunk; fold exactly that prefix
    /// into the running checksum and resume from `new_offset`.
    Committed { hash_len: usize, new_offset: u64 },
}

/// Decide how many bytes of the just-sent chunk the running checksum should absorb
/// after a 308, given the server's committed `server_offset`. Hashing only the
/// committed prefix is what keeps every byte hashed exactly once across a
/// partial (sub-chunk) commit and the resend of its tail.
fn resume_decision(offset: u64, chunk_len: usize, server_offset: u64) -> ResumeDecision {
    if server_offset < offset {
        ResumeDecision::Behind
    } else if server_offset > offset + chunk_len as u64 {
        ResumeDecision::Ahead {
            new_offset: server_offset,
        }
    } else {
        ResumeDecision::Committed {
            hash_len: (server_offset - offset) as usize,
            new_offset: server_offset,
        }
    }
}

/// Extract the server's CRC32C for the completed object as a `u32`.
///
/// GCS reports CRC32C as base64 of the 4-byte big-endian checksum, via the
/// `x-goog-hash` header (`crc32c=…,md5=…`, components in arbitrary order) on a
/// resumable PUT and via the `crc32c` field of the JSON object resource. Unlike
/// `md5Hash`, CRC32C is present on every object — including composite objects —
/// so the completion check can never be silently skipped.
fn extract_server_crc32c(headers: &HeaderMap, body: &str) -> Option<u32> {
    let decode = |b64: &str| -> Option<u32> {
        let bytes = BASE64.decode(b64).ok()?;
        Some(u32::from_be_bytes(
            <[u8; 4]>::try_from(bytes.as_slice()).ok()?,
        ))
    };
    if let Some(text) = headers
        .get("x-goog-hash")
        .and_then(|value| value.to_str().ok())
    {
        for part in text.split(',') {
            if let Some(b64) = part.trim().strip_prefix("crc32c=") {
                return decode(b64);
            }
        }
    }
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(b64) = json.get("crc32c").and_then(|value| value.as_str()) {
            return decode(b64);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::auth::StaticAuthProvider;
    use crate::api::ApiClientOptions;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn chunk_timeout_small_chunk_halves_speed_once() {
        // 19,291 bytes at 1 Mbit/s, then 0.5 Mbit/s, plus 2s latency.
        assert_eq!(chunk_timeout(19_291, 0).as_millis(), 2_154);
        for attempt in 1..MAX_RETRIES {
            assert_eq!(chunk_timeout(19_291, attempt).as_millis(), 2_308);
        }
    }

    #[test]
    fn chunk_timeout_full_chunk_is_capped_on_retry() {
        // 16 MiB at 1 Mbit/s is 134.2s; at 0.5 Mbit/s it is more than the cap.
        assert_eq!(chunk_timeout(CHUNK_SIZE, 0).as_millis(), 136_217);
        for attempt in 1..MAX_RETRIES {
            assert_eq!(chunk_timeout(CHUNK_SIZE, attempt), CHUNK_UPLOAD_TIMEOUT);
        }
    }

    #[tokio::test]
    async fn put_chunk_retries_a_stalled_small_chunk_without_backoff() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/upload"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(path("/upload"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;
        let client = Arc::new(
            ApiClient::new(
                ApiClientOptions::new(server.uri()),
                Arc::new(StaticAuthProvider::new("test-token")),
            )
            .expect("client"),
        );
        let session_uri = format!("{}/upload", server.uri());
        let chunk = Bytes::from(vec![0u8; 19_291]);

        let started = Instant::now();
        let outcome = put_chunk(
            &client,
            PutChunkRequest {
                session_uri: &session_uri,
                chunk_end: chunk.len() as u64 - 1,
                total_bytes: chunk.len() as u64,
                chunk,
                chunk_start: 0,
                is_final: true,
                recording_index: 1,
                trace_id: "trace",
                cloud_filepath: "JOINT_POSITIONS/trace.json",
                swap_session_on_stall: false,
            },
        )
        .await
        .expect("put_chunk");

        assert!(matches!(outcome, PutChunkOutcome::Accepted { .. }));
        // The first deadline is about 2.2s. A 1s backoff makes this more than 3s.
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(server.received_requests().await.expect("requests").len(), 2);
    }

    #[tokio::test]
    async fn put_chunk_returns_stalled_when_asked_to_swap_the_session() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/upload"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
            .mount(&server)
            .await;
        let client = Arc::new(
            ApiClient::new(
                ApiClientOptions::new(server.uri()),
                Arc::new(StaticAuthProvider::new("test-token")),
            )
            .expect("client"),
        );
        let session_uri = format!("{}/upload", server.uri());
        let chunk = Bytes::from(vec![0u8; 19_291]);

        let started = Instant::now();
        let outcome = put_chunk(
            &client,
            PutChunkRequest {
                session_uri: &session_uri,
                chunk_end: chunk.len() as u64 - 1,
                total_bytes: chunk.len() as u64,
                chunk,
                chunk_start: 0,
                is_final: true,
                recording_index: 1,
                trace_id: "trace",
                cloud_filepath: "JOINT_POSITIONS/trace.json",
                swap_session_on_stall: true,
            },
        )
        .await
        .expect("put_chunk");

        assert!(matches!(outcome, PutChunkOutcome::Stalled));
        // It gives up at the first deadline, about 2.2s, without a second request.
        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(server.received_requests().await.expect("requests").len(), 1);
    }

    #[test]
    fn parse_resume_offset_uses_last_byte_plus_one() {
        // 308 carries a `Range: bytes=0-<last>` header; the offset is
        // `<last> + 1`. The 308 commit path keys off this so anyone
        // refactoring it later sees an explicit covering test.
        let mut headers = HeaderMap::new();
        headers.insert("range", HeaderValue::from_static("bytes=0-99"));
        assert_eq!(parse_resume_offset(&headers), Some(100));
        let mut empty = HeaderMap::new();
        empty.insert("range", HeaderValue::from_static("bytes=*"));
        assert_eq!(parse_resume_offset(&empty), None);
    }

    #[test]
    fn resume_full_chunk_commit_hashes_whole_chunk() {
        // Server committed the entire chunk → hash all of it, advance fully.
        assert_eq!(
            resume_decision(0, CHUNK_SIZE, CHUNK_SIZE as u64),
            ResumeDecision::Committed {
                hash_len: CHUNK_SIZE,
                new_offset: CHUNK_SIZE as u64,
            }
        );
    }

    #[test]
    fn resume_partial_commit_hashes_only_committed_prefix() {
        // M7 regression: GCS commits in 256 KiB units, so a 16 MiB chunk can be
        // committed only up to, say, 16 MiB − 256 KiB. We must hash exactly that
        // committed prefix — NOT the whole chunk — or the re-sent tail is hashed
        // twice and the final checksum spuriously mismatches.
        let committed = (CHUNK_SIZE - 256 * 1024) as u64;
        assert_eq!(
            resume_decision(0, CHUNK_SIZE, committed),
            ResumeDecision::Committed {
                hash_len: committed as usize,
                new_offset: committed,
            }
        );
    }

    #[test]
    fn resume_zero_advance_hashes_nothing() {
        // Server has nothing yet (missing/zero Range) → hash nothing, retry the
        // same offset; otherwise the whole chunk would be double-hashed.
        assert_eq!(
            resume_decision(100, CHUNK_SIZE, 100),
            ResumeDecision::Committed {
                hash_len: 0,
                new_offset: 100,
            }
        );
    }

    #[test]
    fn resume_ahead_marks_checksum_untrustworthy() {
        assert_eq!(
            resume_decision(0, CHUNK_SIZE, CHUNK_SIZE as u64 + 1),
            ResumeDecision::Ahead {
                new_offset: CHUNK_SIZE as u64 + 1,
            }
        );
    }

    #[test]
    fn resume_behind_is_a_corruption_guard() {
        assert_eq!(resume_decision(100, CHUNK_SIZE, 50), ResumeDecision::Behind);
    }

    #[test]
    fn crc32c_matches_known_vector() {
        // Castagnoli CRC32C of the standard check string; guards against a
        // future swap to the wrong (zlib/ISO) polynomial, which would compile
        // fine but never match a GCS-reported checksum.
        assert_eq!(crc32c::crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn extract_server_crc32c_reads_x_goog_hash_in_any_order() {
        let expected = crc32c::crc32c(b"hello world");
        let b64 = BASE64.encode(expected.to_be_bytes());
        let mut headers = HeaderMap::new();
        // md5 first, crc32c second — component order is arbitrary, md5 ignored.
        let value = format!("md5=ignored, crc32c={b64}");
        headers.insert("x-goog-hash", HeaderValue::from_str(&value).unwrap());
        assert_eq!(extract_server_crc32c(&headers, ""), Some(expected));
    }

    #[test]
    fn extract_server_crc32c_falls_back_to_json_body() {
        let expected = crc32c::crc32c(b"resumable-payload");
        let b64 = BASE64.encode(expected.to_be_bytes());
        let body = format!(r#"{{"crc32c":"{b64}","md5Hash":"ignored"}}"#);
        assert_eq!(
            extract_server_crc32c(&HeaderMap::new(), &body),
            Some(expected)
        );
    }

    #[test]
    fn extract_server_crc32c_absent_is_none() {
        // No crc32c anywhere → None → completion check is skipped, not failed.
        assert_eq!(extract_server_crc32c(&HeaderMap::new(), ""), None);
    }
}
