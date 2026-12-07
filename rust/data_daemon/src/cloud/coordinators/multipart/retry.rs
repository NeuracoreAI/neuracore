//! Retries of part PUT and Complete requests.

use std::time::Duration;

use reqwest::StatusCode;
use tokio::time::sleep;

use super::FileLabel;
use crate::api::ApiClient;
use crate::cloud::coordinators::upload_transfer::{backoff, MAX_RETRIES};

#[derive(Clone, Copy)]
pub(super) enum Transient {
    Transport,
    Timeout,
    Status(StatusCode),
}

impl std::fmt::Display for Transient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Transient::Transport => formatter.write_str("transport_error"),
            Transient::Timeout => formatter.write_str("timeout"),
            Transient::Status(status) => write!(formatter, "http_{}", status.as_u16()),
        }
    }
}

/// True for the statuses a part PUT or Complete request is sent again for.
pub(super) fn is_transient_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

/// Count a failed attempt of `request` and wait before the next one. Fails
/// once [`MAX_RETRIES`] attempts have failed.
pub(super) async fn wait_to_retry(
    client: &ApiClient,
    file: &FileLabel<'_>,
    request: &str,
    attempt: &mut u32,
    reason: Transient,
) -> Result<(), String> {
    *attempt += 1;
    if *attempt >= MAX_RETRIES {
        return Err(format!(
            "{request} failed after {MAX_RETRIES} attempts: {reason}"
        ));
    }
    // Retry a timeout immediately. The timeout was the wait.
    let delay = match reason {
        Transient::Timeout => Duration::ZERO,
        Transient::Transport | Transient::Status(_) => {
            backoff(*attempt, client.options().max_backoff)
        }
    };
    tracing::warn!(attempt = *attempt, %reason, request, "retrying upload request");
    emit_part_retry(file, *attempt, &reason.to_string(), delay);
    sleep(delay).await;
    Ok(())
}

pub(super) fn emit_part_retry(file: &FileLabel<'_>, attempt: u32, reason: &str, delay: Duration) {
    crate::perf_events::emit(
        "retry_backoff",
        "scheduled",
        Some(file.recording_index),
        Some(file.trace_id),
        None,
        serde_json::json!({
            "retry_domain": "upload",
            "attempt": attempt,
            "reason": reason,
            "filename": file.cloud_filepath,
            "backoff_ms": delay.as_secs_f64() * 1_000.0,
        }),
    );
}
