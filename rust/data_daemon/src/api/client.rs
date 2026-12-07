//! Shared HTTP client used by every cloud coordinator.
//!
//! Centralises the auth header, retry policy, timeouts, and base URL so each
//! coordinator (registration, uploader, status updater, progress reporter)
//! talks to the backend through a single configured instance. The retry
//! policy is max 3 attempts on `{408, 425, 429, 500..504}`, with exponential
//! backoff capped at 30 s.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use data_daemon_shared::microseconds_to_seconds;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use reqwest::{Client, Method, Request, Response, StatusCode};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::time::sleep;

use crate::api::auth::{AuthError, AuthProvider};
use crate::api::models::{
    BatchRegisterResponse, DatasetSummary, OrgSummary, RecordingStartResponse,
    RegisterTraceRequest, ResumableUploadUrlResponse, RobotRegistrationResponse, TraceStatusUpdate,
    UploadPartsRequest, UploadPartsResponse,
};

/// Retry policy constants — match `const.py::BACKEND_API_*`.
pub const BACKEND_API_MAX_RETRIES: u32 = 3;
/// Cap for exponential backoff between retries (seconds).
pub const BACKEND_API_MAX_BACKOFF_SECONDS: u64 = 30;
/// Status codes the client retries on automatically.
pub const RETRYABLE_STATUS_CODES: &[u16] = &[408, 425, 429, 500, 502, 503, 504];

/// Construction-time configuration for [`ApiClient`].
#[derive(Debug, Clone)]
pub struct ApiClientOptions {
    /// Base URL, e.g. `https://api.neuracore.com/api`.
    pub base_url: String,
    /// Per-request timeout. Defaults to 30 seconds.
    pub timeout: Duration,
    /// Retry budget on retryable status codes.
    pub max_retries: u32,
    /// Cap on the exponential backoff between retries.
    pub max_backoff: Duration,
}

impl ApiClientOptions {
    /// Build options for the given backend base URL with the policy defaults.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            timeout: Duration::from_secs(30),
            max_retries: BACKEND_API_MAX_RETRIES,
            max_backoff: Duration::from_secs(BACKEND_API_MAX_BACKOFF_SECONDS),
        }
    }
}

/// Errors raised by the API client.
#[derive(Debug, Error)]
pub enum ApiClientError {
    /// Underlying transport failure (DNS, timeout, TLS, etc.).
    #[error(transparent)]
    Transport(#[from] reqwest::Error),
    /// Auth provider failed to supply a token (file missing, malformed, etc.).
    #[error(transparent)]
    Auth(#[from] AuthError),
    /// Non-retryable response status.
    #[error("backend responded with HTTP {status}: {body}")]
    Status {
        /// HTTP status code returned by the backend.
        status: StatusCode,
        /// Response body (truncated to a few KiB for the log line).
        body: String,
    },
    /// Response body did not deserialise.
    #[error("failed to decode backend response: {0}")]
    Decode(#[source] serde_json::Error),
    /// Response was missing a header the client expected.
    #[error("response missing required header {0}")]
    MissingHeader(&'static str),
}

impl ApiClientError {
    /// True when the backend responded `404 Not Found`.
    ///
    /// The recording notifiers use this to treat "the recording is already not
    /// open on the backend" as the desired post-condition rather than a
    /// failure: a cancel/stop POST that 404s means the recording was already
    /// closed, or that the backend reaped it as an abandoned pending recording,
    /// so there is nothing left to do.
    pub fn is_not_found(&self) -> bool {
        matches!(self, ApiClientError::Status { status, .. } if *status == StatusCode::NOT_FOUND)
    }

    /// True when the backend responded `403 Forbidden`.
    pub fn is_forbidden(&self) -> bool {
        matches!(self, ApiClientError::Status { status, .. } if *status == StatusCode::FORBIDDEN)
    }

    /// True when the backend answered `410 Gone` with `RECORDING_CANCELLED`.
    ///
    /// The only response that means the recording's data should be discarded:
    /// a plain 404 carries no error type, so it cannot tell a cancelled
    /// recording from a saved or reaped one, or from an unrelated 404.
    pub fn is_recording_cancelled(&self) -> bool {
        self.error_type(StatusCode::GONE).as_deref() == Some("RECORDING_CANCELLED")
    }

    /// True when the robot upsert was refused because the robot is archived
    /// (409 `ROBOT_ARCHIVED`). Unarchiving it on the dashboard lifts this.
    pub fn is_robot_archived(&self) -> bool {
        self.error_type(StatusCode::CONFLICT).as_deref() == Some("ROBOT_ARCHIVED")
    }

    /// True when registering a new robot instance was refused because the
    /// organization is at its plan's robot instance limit (406
    /// `ROBOT_INSTANCE_LIMIT_REACHED`). Archiving an instance or upgrading the
    /// plan lifts this. A plain 406 does not count.
    pub fn is_robot_instance_limit_reached(&self) -> bool {
        self.error_type(StatusCode::NOT_ACCEPTABLE).as_deref()
            == Some("ROBOT_INSTANCE_LIMIT_REACHED")
    }

    /// True when creating a shared dataset was refused because the account
    /// may not upload shared data (403 `SHARED_UPLOAD_NOT_ALLOWED`). Any other
    /// 403 is the organisation and role check.
    pub fn is_shared_upload_refused(&self) -> bool {
        self.error_type(StatusCode::FORBIDDEN).as_deref() == Some("SHARED_UPLOAD_NOT_ALLOWED")
    }

    /// True when a cancel lost the race with upload completion (409
    /// `RECORDING_ALREADY_UPLOADED`). Other conflicts are not terminal.
    pub fn is_recording_already_uploaded(&self) -> bool {
        self.error_type(StatusCode::CONFLICT).as_deref() == Some("RECORDING_ALREADY_UPLOADED")
    }

    /// True when an import recording's session is gone (404
    /// `IMPORT_SESSION_NOT_FOUND`). A plain 404 may come from a backend
    /// without the import endpoint, so it does not count.
    pub fn is_import_session_not_found(&self) -> bool {
        self.error_type(StatusCode::NOT_FOUND).as_deref() == Some("IMPORT_SESSION_NOT_FOUND")
    }

    /// True when another recording already holds an import item (409
    /// `IMPORT_SESSION_ITEM_ALREADY_SAVED`).
    pub fn is_import_item_already_saved(&self) -> bool {
        self.error_type(StatusCode::CONFLICT).as_deref()
            == Some("IMPORT_SESSION_ITEM_ALREADY_SAVED")
    }

    /// The backend's `detail.error_type` when it responded with `expected`.
    fn error_type(&self, expected: StatusCode) -> Option<String> {
        let ApiClientError::Status { status, body } = self else {
            return None;
        };
        if *status != expected {
            return None;
        }
        serde_json::from_str::<serde_json::Value>(body)
            .ok()?
            .get("detail")?
            .get("error_type")?
            .as_str()
            .map(str::to_owned)
    }
}

/// The slowest link a robot package upload is given time for, in bytes per
/// second.
const PACKAGE_UPLOAD_MIN_BYTES_PER_SEC: u64 = 50_000;

/// How long uploading a robot package of `bytes` may take: the usual
/// `request_timeout` plus the time to send it at
/// [`PACKAGE_UPLOAD_MIN_BYTES_PER_SEC`]. A large package on a slow link is
/// not cut off, and a small one still fails about as fast as any request.
fn package_upload_timeout(request_timeout: Duration, bytes: usize) -> Duration {
    let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
    request_timeout
        + Duration::from_millis(bytes.saturating_mul(1000) / PACKAGE_UPLOAD_MIN_BYTES_PER_SEC)
}

/// Upload connection-pool tuning for [`build_upload_client`]. Sized together for
/// the uploader's burst of concurrent per-file PUTs:
/// - `MAX_IDLE_PER_HOST` matches the uploader's `MAX_CONCURRENT_UPLOADS` so a
///   full burst can each keep its connection warm for the next file instead of
///   being evicted between files.
/// - `IDLE_TIMEOUT` keeps an idle connection warm across the gap between
///   consecutive recordings, so the next burst reuses the pool rather than
///   re-handshaking TLS.
/// - `TCP_KEEPALIVE` holds a warm-but-idle path open (and detects a dead one)
///   rather than letting it silently go half-open.
const UPLOAD_POOL_MAX_IDLE_PER_HOST: usize = 128;
const UPLOAD_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const UPLOAD_TCP_KEEPALIVE: Duration = Duration::from_secs(60);

/// Build the dedicated client the uploader PUTs file chunks through.
///
/// Pinned to **HTTP/1.1** so the uploader's concurrent per-file PUTs open
/// *parallel* TCP connections (each with its own congestion window) instead of
/// multiplexing onto a single HTTP/2 connection. A single h2 connection shares
/// one slow-start congestion window across every upload, so a burst of small
/// files finishes before the window ramps and never reaches link speed; N
/// parallel h1 connections fill the bandwidth-delay product immediately. The
/// generous idle pool + TCP keepalive keep those connections warm so files
/// 2..N (and the next recording's burst) reuse them instead of re-handshaking.
///
/// Deliberately sets **no client-level `timeout`**: a streaming chunk PUT is
/// bounded by `upload_transfer::CHUNK_UPLOAD_TIMEOUT` (a per-chunk tokio
/// timeout), which tolerates a full 16 MiB chunk on a slow link. The API
/// client's short overall timeout would cap that sustained-throughput floor.
fn build_upload_client() -> Result<Client, reqwest::Error> {
    Client::builder()
        .http1_only()
        .pool_max_idle_per_host(UPLOAD_POOL_MAX_IDLE_PER_HOST)
        .pool_idle_timeout(Some(UPLOAD_POOL_IDLE_TIMEOUT))
        .tcp_keepalive(Some(UPLOAD_TCP_KEEPALIVE))
        .build()
}

/// Generic HTTP client wrapping a [`reqwest::Client`] with auth + retry.
pub struct ApiClient {
    /// Control-plane client for the Neuracore API (registration, lifecycle,
    /// status). HTTP/2-capable: many small request/response calls benefit from
    /// multiplexing over one connection.
    inner: Client,
    /// Data-plane client for direct-to-GCS chunk PUTs. HTTP/1.1 with a warm
    /// connection pool — see [`build_upload_client`].
    upload_inner: Client,
    options: ApiClientOptions,
    auth: Arc<dyn AuthProvider>,
}

impl ApiClient {
    /// Build a client with the given options and auth provider.
    pub fn new(
        options: ApiClientOptions,
        auth: Arc<dyn AuthProvider>,
    ) -> Result<Self, ApiClientError> {
        let inner = Client::builder()
            .timeout(options.timeout)
            .http2_adaptive_window(true)
            .pool_max_idle_per_host(128)
            .build()?;
        let upload_inner = build_upload_client()?;
        Ok(Self {
            inner,
            upload_inner,
            options,
            auth,
        })
    }

    /// Borrow the dedicated upload client — exposed for the uploader, which PUTs
    /// chunks straight to GCS-issued URLs that are not relative to the configured
    /// `base_url`. This is the HTTP/1.1, warm-pool client (see
    /// [`build_upload_client`]), kept separate from the control-plane `inner`
    /// client so concurrent file PUTs fan out across parallel connections.
    pub fn raw_client(&self) -> &Client {
        &self.upload_inner
    }

    /// Borrow the configured auth provider.
    pub fn auth(&self) -> &Arc<dyn AuthProvider> {
        &self.auth
    }

    /// Borrow the configured options.
    pub fn options(&self) -> &ApiClientOptions {
        &self.options
    }

    /// Build a URL beneath the configured `base_url`. The `path` is appended
    /// verbatim (and may start with `/`).
    pub fn url(&self, path: &str) -> String {
        if path.starts_with("http://") || path.starts_with("https://") {
            return path.to_string();
        }
        let base = self.options.base_url.trim_end_matches('/');
        if let Some(stripped) = path.strip_prefix('/') {
            format!("{base}/{stripped}")
        } else {
            format!("{base}/{path}")
        }
    }

    /// `HEAD /status/health` — used by the connection monitor.
    ///
    /// Returns `true` when the backend reports any non-5xx status.
    pub async fn health_check(&self) -> Result<bool, ApiClientError> {
        let request = self.inner.head(self.url("/status/health")).build()?;
        let response = self.inner.execute(request).await?;
        Ok(response.status().as_u16() < 500)
    }

    /// `POST /org/{org}/recording/traces/batch-register`.
    pub async fn batch_register(
        &self,
        org_id: &str,
        traces: &[RegisterTraceRequest],
    ) -> Result<BatchRegisterResponse, ApiClientError> {
        let path = format!("/org/{org_id}/recording/traces/batch-register");
        #[derive(Serialize)]
        struct Body<'a> {
            traces: &'a [RegisterTraceRequest],
        }
        let body = Body { traces };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        let bytes = response.bytes().await?;
        serde_json::from_slice::<BatchRegisterResponse>(&bytes).map_err(ApiClientError::Decode)
    }

    /// `POST /v2/org/{org}/recording/traces/batch-register`.
    pub async fn batch_register_multipart(
        &self,
        org_id: &str,
        traces: &[RegisterTraceRequest],
    ) -> Result<BatchRegisterResponse, ApiClientError> {
        let path = format!("/v2/org/{org_id}/recording/traces/batch-register");
        #[derive(Serialize)]
        struct Body<'a> {
            traces: &'a [RegisterTraceRequest],
        }
        let body = Body { traces };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        let bytes = response.bytes().await?;
        serde_json::from_slice::<BatchRegisterResponse>(&bytes).map_err(ApiClientError::Decode)
    }

    /// `POST /v2/org/{org}/uploads/parts`.
    pub async fn upload_parts(
        &self,
        org_id: &str,
        uploads: &[UploadPartsRequest],
    ) -> Result<UploadPartsResponse, ApiClientError> {
        let path = format!("/v2/org/{org_id}/uploads/parts");
        #[derive(Serialize)]
        struct Body<'a> {
            uploads: &'a [UploadPartsRequest],
        }
        let body = Body { uploads };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        let bytes = response.bytes().await?;
        serde_json::from_slice::<UploadPartsResponse>(&bytes).map_err(ApiClientError::Decode)
    }

    /// `GET /org/{org}/recording/{rec}/resumable_upload_url`.
    pub async fn fetch_resumable_upload_url(
        &self,
        org_id: &str,
        recording_id: &str,
        filepath: &str,
        content_type: &str,
    ) -> Result<String, ApiClientError> {
        let path = format!("/org/{org_id}/recording/{recording_id}/resumable_upload_url");
        let query = [("filepath", filepath), ("content_type", content_type)];
        let response = self
            .send_with_retry(Method::GET, &path, |builder| builder.query(&query))
            .await?;
        let bytes = response.bytes().await?;
        let parsed: ResumableUploadUrlResponse =
            serde_json::from_slice(&bytes).map_err(ApiClientError::Decode)?;
        Ok(parsed.url)
    }

    /// `PUT /org/{org}/recording/{rec}/traces/batch-update`.
    pub async fn batch_update_traces(
        &self,
        org_id: &str,
        recording_id: &str,
        updates: &HashMap<String, TraceStatusUpdate>,
    ) -> Result<(), ApiClientError> {
        let path = format!("/org/{org_id}/recording/{recording_id}/traces/batch-update");
        #[derive(Serialize)]
        struct Body<'a> {
            updates: &'a HashMap<String, TraceStatusUpdate>,
        }
        let body = Body { updates };
        let _ = self
            .send_with_retry(Method::PUT, &path, |builder| builder.json(&body))
            .await?;
        Ok(())
    }

    /// `POST /org/{org}/recording/{rec}/traces-metadata`.
    pub async fn report_progress(
        &self,
        org_id: &str,
        recording_id: &str,
        traces: &HashMap<String, i64>,
    ) -> Result<(), ApiClientError> {
        let path = format!("/org/{org_id}/recording/{recording_id}/traces-metadata");
        #[derive(Serialize)]
        struct Body<'a> {
            traces: &'a HashMap<String, i64>,
        }
        let body = Body { traces };
        let _ = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        Ok(())
    }

    /// `POST /org/{org}/recording/stop` with a JSON body carrying
    /// `recording_id`, the producer-captured `end_timestamp_us` and the same
    /// instant in seconds as `end_time`. Non-empty `tags` are sent as the
    /// `tags` field; empty ones are left out of the body.
    ///
    /// The end is the recording window's real upper bound captured by the
    /// producer, so the backend reports the true duration even for recordings
    /// notified late (e.g. after reconnecting).
    pub async fn recording_stop(
        &self,
        org_id: &str,
        recording_id: &str,
        end_timestamp_us: i64,
        tags: &[String],
    ) -> Result<(), ApiClientError> {
        self.recording_lifecycle_post(
            org_id,
            "stop",
            recording_id,
            microseconds_to_seconds(end_timestamp_us),
            Some(end_timestamp_us),
            tags,
        )
        .await
    }

    /// Shared body/send for the `/recording/stop` and `/recording/cancel`
    /// POSTs. They differ in the trailing URL segment (`action`) and in
    /// `end_timestamp_us` and `tags`, which only the stop carries.
    async fn recording_lifecycle_post(
        &self,
        org_id: &str,
        action: &str,
        recording_id: &str,
        end_time: f64,
        end_timestamp_us: Option<i64>,
        tags: &[String],
    ) -> Result<(), ApiClientError> {
        let path = format!("/org/{org_id}/recording/{action}");
        #[derive(Serialize)]
        struct Body<'a> {
            recording_id: &'a str,
            end_time: f64,
            #[serde(skip_serializing_if = "Option::is_none")]
            end_timestamp_us: Option<i64>,
            #[serde(skip_serializing_if = "<[String]>::is_empty")]
            tags: &'a [String],
        }
        let body = Body {
            recording_id,
            end_time,
            end_timestamp_us,
            tags,
        };
        let _ = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        Ok(())
    }

    /// `POST /org/{org}/recording/cancel` with the JSON body
    /// `{recording_id, end_time}`, where `end_time` is the cancel time in Unix
    /// seconds. The stop body also carries `end_timestamp_us`.
    ///
    /// Cancels the recording server-side, discarding its data. The daemon's
    /// cancel notifier owns this call, making it best-effort once the cloud
    /// `recording_id` is known.
    pub async fn recording_cancel(
        &self,
        org_id: &str,
        recording_id: &str,
        end_timestamp_us: i64,
    ) -> Result<(), ApiClientError> {
        self.recording_lifecycle_post(
            org_id,
            "cancel",
            recording_id,
            microseconds_to_seconds(end_timestamp_us),
            None,
            &[],
        )
        .await
    }

    /// `POST /org/{org}/recording/start`.
    ///
    /// Opens a recording server-side and returns the backend-minted cloud
    /// `recording_id`. Mirrors [`recording_stop`](Self::recording_stop): the
    /// SDK no longer makes this call inline — the daemon's recording-start
    /// notifier POSTs it in the background once the local recording row
    /// exists, absorbing staging POST tail latency off the SDK's hot path.
    /// The body carries the source identity plus the client-captured
    /// `start_timestamp_us` and the same instant in seconds as `start_time`,
    /// which the backend requires; the response is `{"id": "..."}`.
    pub async fn recording_start(
        &self,
        org_id: &str,
        robot_id: &str,
        instance: i64,
        dataset_id: &str,
        start_timestamp_us: i64,
    ) -> Result<String, ApiClientError> {
        let path = format!("/org/{org_id}/recording/start");
        #[derive(Serialize)]
        struct Body<'a> {
            robot_id: &'a str,
            instance: i64,
            dataset_id: &'a str,
            start_time: f64,
            start_timestamp_us: i64,
        }
        let body = Body {
            robot_id,
            instance,
            dataset_id,
            start_time: microseconds_to_seconds(start_timestamp_us),
            start_timestamp_us,
        };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        let bytes = response.bytes().await?;
        let parsed: RecordingStartResponse =
            serde_json::from_slice(&bytes).map_err(ApiClientError::Decode)?;
        Ok(parsed.id)
    }

    /// `POST /org/{org}/robots?is_shared=`: register a robot instance.
    ///
    /// An upsert by name: it returns the robot of that name, creating it if
    /// there is none, and registers `instance` on it.
    pub async fn robot_upsert(
        &self,
        org_id: &str,
        name: &str,
        instance: i64,
        shared: bool,
    ) -> Result<RobotRegistrationResponse, ApiClientError> {
        let path = format!("/org/{org_id}/robots");
        #[derive(Serialize)]
        struct Body<'a> {
            name: &'a str,
            instance: i64,
        }
        let body = Body { name, instance };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| {
                builder.query(&[("is_shared", shared)]).json(&body)
            })
            .await?;
        let bytes = response.bytes().await?;
        serde_json::from_slice(&bytes).map_err(ApiClientError::Decode)
    }

    /// `PUT /org/{org}/robots/{robot}/package?is_shared=`: upload a robot's
    /// URDF package, the zip `nc.connect_robot` builds.
    pub async fn upload_robot_package(
        &self,
        org_id: &str,
        robot_id: &str,
        shared: bool,
        package: &[u8],
    ) -> Result<(), ApiClientError> {
        let path = format!("/org/{org_id}/robots/{robot_id}/package");
        let timeout = package_upload_timeout(self.options.timeout, package.len());
        let _ = self
            .send_with_retry(Method::PUT, &path, |builder| {
                // A form is consumed by sending, so each attempt builds its own.
                let part = reqwest::multipart::Part::bytes(package.to_vec())
                    .file_name("robot_package.zip")
                    .mime_str("application/zip")
                    .expect("a valid MIME type");
                builder
                    .timeout(timeout)
                    .query(&[("is_shared", shared)])
                    .multipart(reqwest::multipart::Form::new().part("robot_package", part))
            })
            .await?;
        Ok(())
    }

    /// `GET /org/{org}/datasets/search/by-name?name=`: the dataset of that
    /// name in the org, or `None` when there is none.
    pub async fn dataset_by_name(
        &self,
        org_id: &str,
        name: &str,
    ) -> Result<Option<DatasetSummary>, ApiClientError> {
        let path = format!("/org/{org_id}/datasets/search/by-name");
        let response = match self
            .send_with_retry(Method::GET, &path, |builder| {
                builder.query(&[("name", name)])
            })
            .await
        {
            Ok(response) => response,
            Err(error) if error.is_not_found() => return Ok(None),
            Err(error) => return Err(error),
        };
        let bytes = response.bytes().await?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(ApiClientError::Decode)
    }

    /// `GET /org-management/my-orgs`: the organisations the account is a
    /// member of, whatever its role. The backend names no other.
    pub async fn my_orgs(&self) -> Result<Vec<OrgSummary>, ApiClientError> {
        #[derive(Deserialize)]
        struct Membership {
            org: OrgSummary,
        }
        let response = self
            .send_with_retry(Method::GET, "/org-management/my-orgs", |builder| builder)
            .await?;
        let bytes = response.bytes().await?;
        let memberships: Vec<Membership> =
            serde_json::from_slice(&bytes).map_err(ApiClientError::Decode)?;
        Ok(memberships
            .into_iter()
            .map(|membership| membership.org)
            .collect())
    }

    /// `POST /org/{org}/datasets`: create a dataset, or `None` when one of
    /// that name already exists (409).
    pub async fn dataset_create(
        &self,
        org_id: &str,
        name: &str,
        description: Option<&str>,
        tags: &[String],
        shared: bool,
    ) -> Result<Option<DatasetSummary>, ApiClientError> {
        let path = format!("/org/{org_id}/datasets");
        #[derive(Serialize)]
        struct Body<'a> {
            name: &'a str,
            description: Option<&'a str>,
            tags: &'a [String],
            is_shared: bool,
        }
        let body = Body {
            name,
            description,
            tags,
            is_shared: shared,
        };
        let response = match self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await
        {
            Ok(response) => response,
            Err(ApiClientError::Status { status, .. }) if status == StatusCode::CONFLICT => {
                return Ok(None)
            }
            Err(error) => return Err(error),
        };
        let bytes = response.bytes().await?;
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(ApiClientError::Decode)
    }

    /// `POST /org/{org}/import-sessions/{session}/recordings`.
    ///
    /// The import counterpart of [`recording_start`](Self::recording_start):
    /// the backend takes the robot and dataset from the session, so the body
    /// carries only the item and the start instant.
    pub async fn import_recording_start(
        &self,
        org_id: &str,
        import_session_id: &str,
        item_key: &str,
        start_timestamp_us: i64,
    ) -> Result<String, ApiClientError> {
        let path = format!("/org/{org_id}/import-sessions/{import_session_id}/recordings");
        #[derive(Serialize)]
        struct Body<'a> {
            item_key: &'a str,
            start_time: f64,
            start_timestamp_us: i64,
        }
        let body = Body {
            item_key,
            start_time: microseconds_to_seconds(start_timestamp_us),
            start_timestamp_us,
        };
        let response = self
            .send_with_retry(Method::POST, &path, |builder| builder.json(&body))
            .await?;
        let bytes = response.bytes().await?;
        let parsed: RecordingStartResponse =
            serde_json::from_slice(&bytes).map_err(ApiClientError::Decode)?;
        Ok(parsed.id)
    }

    /// `PUT /org/{org}/recording/{rec}/expected-trace-count`.
    ///
    /// Tells the backend how many traces to expect for this recording so it
    /// can promote the recording into its parent dataset once all traces are
    /// uploaded. Without this the recording stays hidden from
    /// `nc.get_dataset(...)` indefinitely even after every trace is uploaded.
    pub async fn put_expected_trace_count(
        &self,
        org_id: &str,
        recording_id: &str,
        expected_trace_count: i64,
        daemon_id: &str,
    ) -> Result<(), ApiClientError> {
        let path = format!("/org/{org_id}/recording/{recording_id}/expected-trace-count");
        #[derive(Serialize)]
        struct Body<'a> {
            expected_trace_count: i64,
            daemon_id: &'a str,
        }
        let body = Body {
            expected_trace_count,
            daemon_id,
        };
        let _ = self
            .send_with_retry(Method::PUT, &path, |builder| builder.json(&body))
            .await?;
        Ok(())
    }

    /// Send a request with the daemon's standard retry policy.
    ///
    /// `build` is invoked on a fresh `RequestBuilder` so the body / query
    /// closure is *re-evaluated* on every retry (`reqwest::RequestBuilder`
    /// captures the body up front; sharing one across retries would
    /// re-transmit the same buffer, which is what we want here).
    async fn send_with_retry<F>(
        &self,
        method: Method,
        path: &str,
        build: F,
    ) -> Result<Response, ApiClientError>
    where
        F: Fn(reqwest::RequestBuilder) -> reqwest::RequestBuilder,
    {
        let url = self.url(path);
        let mut refreshed_auth = false;
        let mut attempt: u32 = 0;
        loop {
            let headers = self.authorised_headers().await?;
            let builder = self
                .inner
                .request(method.clone(), &url)
                .headers(headers.clone());
            let builder = build(builder);
            let request: Request = builder.build()?;
            let response = match self.inner.execute(request).await {
                Ok(response) => response,
                Err(error) => {
                    // Transport-level failures — connection resets, DNS blips,
                    // TLS errors, and request timeouts — are the common failure
                    // on a flaky robot link and would otherwise bypass the
                    // status-code retry below entirely. Retry them within the
                    // same attempt budget; a non-transient error (or an
                    // exhausted budget) propagates.
                    if (error.is_timeout() || error.is_connect())
                        && attempt + 1 < self.options.max_retries
                    {
                        attempt += 1;
                        let backoff = self.backoff(attempt);
                        tracing::warn!(%url, %error, attempt, "retrying after transport error");
                        sleep(backoff).await;
                        continue;
                    }
                    return Err(error.into());
                }
            };

            let status = response.status();
            if status == StatusCode::UNAUTHORIZED && !refreshed_auth {
                tracing::debug!(%url, "received 401, reloading auth token");
                self.auth.reload().await?;
                refreshed_auth = true;
                continue;
            }

            if status.is_success() {
                return Ok(response);
            }

            if RETRYABLE_STATUS_CODES.contains(&status.as_u16())
                && attempt + 1 < self.options.max_retries
            {
                attempt += 1;
                let backoff = self.backoff(attempt);
                tracing::warn!(
                    %url,
                    %status,
                    attempt,
                    "retrying after retryable status"
                );
                sleep(backoff).await;
                continue;
            }

            let body = response.text().await.unwrap_or_default();
            return Err(ApiClientError::Status { status, body });
        }
    }

    /// Build the `Authorization` header map applied to every outgoing request.
    ///
    /// Fetches a fresh bearer token from the auth provider and formats it as
    /// `Authorization: Bearer <token>`. The token comes from user-controlled
    /// config, so a value that cannot be encoded into a header byte string is
    /// surfaced as [`ApiClientError::Decode`]. This is the only header set at the
    /// client level — bodied `POST`/`PUT` calls add their own
    /// `Content-Type: application/json` via the request builder.
    async fn authorised_headers(&self) -> Result<HeaderMap, ApiClientError> {
        let token = self.auth.bearer_token().await?;
        let mut headers = HeaderMap::new();
        let value = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
            // The token came from user-controlled JSON, but a value that
            // cannot fit in a header byte string would mean the file is
            // corrupt — surface it as a Decode error so it shows up in the
            // tracing log alongside other parse failures.
            ApiClientError::Decode(serde_json::Error::io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "bearer token contains invalid header characters",
            )))
        })?;
        headers.insert(AUTHORIZATION, value);
        // Only the Authorization header is shared across methods. The bodied
        // POST/PUT calls set `Content-Type: application/json` themselves via
        // `.json(..)`, so the bodyless GET (and HEAD) don't advertise a JSON body.
        Ok(headers)
    }

    fn backoff(&self, attempt: u32) -> Duration {
        let secs = 2u64.saturating_pow(attempt.saturating_sub(1));
        let capped = secs.min(self.options.max_backoff.as_secs().max(1));
        // Equal jitter: a fixed half plus a random half in `[0, base/2]`. Pure
        // `2^n` backoff makes every client that backed off together retry on the
        // same tick, stampeding the backend the instant it recovers; spreading
        // each client's wake over a window decorrelates them. (Mean wait is also
        // ≤ the old fixed value.)
        let base_ms = capped.saturating_mul(1000);
        let half = base_ms / 2;
        let jitter = if half > 0 { jitter_below(half) } else { 0 };
        Duration::from_millis(half + jitter)
    }
}

/// A pseudo-random value in `[0, upper]`, seeded from the wall clock's
/// nanosecond component. Good enough to decorrelate retry delays across
/// clients without pulling in a `rand` dependency for a non-cryptographic use.
fn jitter_below(upper: u64) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    (nanos % (u128::from(upper) + 1)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::auth::StaticAuthProvider;
    use crate::encoding::video_encoder::LossyVideoCodec;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::matchers::{body_json, body_string_contains, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn options(base_url: String) -> ApiClientOptions {
        ApiClientOptions {
            base_url,
            timeout: Duration::from_secs(5),
            max_retries: 3,
            // Tighten the backoff cap so retry-tests run inside their own
            // tokio time advance window without waiting real seconds.
            max_backoff: Duration::from_secs(1),
        }
    }

    fn client(server: &MockServer) -> ApiClient {
        let auth = Arc::new(StaticAuthProvider::new("test-token"));
        ApiClient::new(options(server.uri()), auth).expect("client")
    }

    #[tokio::test]
    async fn health_check_returns_true_on_2xx() {
        let server = MockServer::start().await;
        Mock::given(method("HEAD"))
            .and(path("/status/health"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server);
        assert!(client.health_check().await.unwrap());
    }

    #[tokio::test]
    async fn health_check_returns_false_on_5xx() {
        let server = MockServer::start().await;
        Mock::given(method("HEAD"))
            .and(path("/status/health"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server);
        assert!(!client.health_check().await.unwrap());
    }

    #[tokio::test]
    async fn robot_upsert_sends_the_name_instance_and_namespace() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/robots"))
            .and(query_param("is_shared", "true"))
            .and(body_json(serde_json::json!({"name": "arm", "instance": 2})))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "robot_id": "robot-9",
                "has_urdf": false,
                "archived": null,
            })))
            .expect(1)
            .mount(&server)
            .await;

        let registered = client(&server)
            .robot_upsert("org-1", "arm", 2, true)
            .await
            .unwrap();

        assert_eq!(
            registered,
            RobotRegistrationResponse {
                robot_id: "robot-9".into(),
                has_urdf: false,
            }
        );
    }

    #[tokio::test]
    async fn robot_upsert_surfaces_a_403() {
        // The role or org check: the user is not allowed to connect robots here.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/robots"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;

        let error = client(&server)
            .robot_upsert("org-1", "arm", 0, false)
            .await
            .unwrap_err();

        assert!(error.is_forbidden());
    }

    #[tokio::test]
    async fn upload_robot_package_sends_the_zip_as_robot_package() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/org/org-1/robots/robot-9/package"))
            .and(query_param("is_shared", "false"))
            .and(body_string_contains("name=\"robot_package\""))
            .and(body_string_contains("filename=\"robot_package.zip\""))
            .and(body_string_contains("zip bytes"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;

        client(&server)
            .upload_robot_package("org-1", "robot-9", false, b"zip bytes")
            .await
            .unwrap();
    }

    #[test]
    fn a_package_upload_gets_time_for_its_size_on_a_slow_link() {
        let request_timeout = Duration::from_secs(30);
        assert_eq!(package_upload_timeout(request_timeout, 0), request_timeout);
        assert_eq!(
            package_upload_timeout(request_timeout, 1_000_000),
            Duration::from_secs(50)
        );
        assert_eq!(
            package_upload_timeout(request_timeout, 10_000_000),
            Duration::from_secs(230)
        );
    }

    #[tokio::test]
    async fn upload_robot_package_resends_the_zip_on_a_retry() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/org/org-1/robots/robot-9/package"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("PUT"))
            .and(path("/org/org-1/robots/robot-9/package"))
            .and(body_string_contains("zip bytes"))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;

        client(&server)
            .upload_robot_package("org-1", "robot-9", false, b"zip bytes")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn dataset_by_name_returns_the_dataset() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/org/org-1/datasets/search/by-name"))
            .and(query_param("name", "pick & place"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "dataset-3",
                "name": "pick & place",
                "is_shared": false,
                "size_bytes": 0,
            })))
            .expect(1)
            .mount(&server)
            .await;

        let dataset = client(&server)
            .dataset_by_name("org-1", "pick & place")
            .await
            .unwrap();

        assert_eq!(
            dataset,
            Some(DatasetSummary {
                id: "dataset-3".into(),
                is_shared: false,
            })
        );
    }

    #[tokio::test]
    async fn my_orgs_lists_the_organisations_the_account_is_in() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/org-management/my-orgs"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!([{
                    "org_membership": { "role": "viewer" },
                    "org": { "id": "org-1", "name": "Acme Robotics", "created_at": 0.0 },
                }])),
            )
            .expect(1)
            .mount(&server)
            .await;

        let orgs = client(&server).my_orgs().await.unwrap();

        assert_eq!(
            orgs,
            vec![OrgSummary {
                id: "org-1".into(),
                name: "Acme Robotics".into(),
            }]
        );
    }

    #[tokio::test]
    async fn dataset_by_name_is_none_when_there_is_no_such_dataset() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/org/org-1/datasets/search/by-name"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let dataset = client(&server)
            .dataset_by_name("org-1", "warehouse")
            .await
            .unwrap();

        assert_eq!(dataset, None);
    }

    #[tokio::test]
    async fn dataset_create_sends_the_details() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/datasets"))
            .and(body_json(serde_json::json!({
                "name": "warehouse",
                "description": "pick and place",
                "tags": ["day-1", "shelf-a"],
                "is_shared": false,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "dataset-4",
                "name": "warehouse",
                "is_shared": false,
            })))
            .expect(1)
            .mount(&server)
            .await;

        let dataset = client(&server)
            .dataset_create(
                "org-1",
                "warehouse",
                Some("pick and place"),
                &["day-1".to_string(), "shelf-a".to_string()],
                false,
            )
            .await
            .unwrap();

        assert_eq!(
            dataset,
            Some(DatasetSummary {
                id: "dataset-4".into(),
                is_shared: false,
            })
        );
    }

    #[tokio::test]
    async fn dataset_create_is_none_when_the_dataset_already_exists() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/datasets"))
            .respond_with(ResponseTemplate::new(409))
            .mount(&server)
            .await;

        let dataset = client(&server)
            .dataset_create("org-1", "warehouse", None, &[], false)
            .await
            .unwrap();

        assert_eq!(dataset, None);
    }

    #[tokio::test]
    async fn dataset_create_surfaces_a_forbidden_shared_dataset() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/datasets"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&server)
            .await;

        let error = client(&server)
            .dataset_create("org-1", "warehouse", None, &[], true)
            .await
            .unwrap_err();

        assert!(error.is_forbidden());
    }

    #[tokio::test]
    async fn batch_register_round_trips_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {"rgb/cam_0/lossy.mp4": "https://upload.example/1"}
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server);

        let traces = vec![RegisterTraceRequest {
            recording_id: "rec-1".to_string(),
            data_type: "RGB_IMAGES".to_string(),
            trace_id: "trace-1".to_string(),
            cloud_files: vec![],
            codec: Some(LossyVideoCodec::LosslessPlusPreview),
            daemon_id: "daemon-1".to_string(),
        }];
        let outcome = client.batch_register("org-1", &traces).await.unwrap();
        assert_eq!(outcome.registered_traces.len(), 1);
        assert_eq!(outcome.registered_traces[0].trace_id, "trace-1");
    }

    #[tokio::test]
    async fn batch_register_round_trips_multipart_uploads() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "uploads": [{
                        "filepath": "rgb/cam_0/lossy.mp4",
                        "upload_id": "upload-1",
                        "part_size_bytes": 16_777_216,
                        "complete_url": "https://upload.example/complete"
                    }]
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server);

        let traces = vec![RegisterTraceRequest {
            recording_id: "rec-1".to_string(),
            data_type: "RGB_IMAGES".to_string(),
            trace_id: "trace-1".to_string(),
            cloud_files: vec![],
            codec: Some(LossyVideoCodec::LosslessPlusPreview),
            daemon_id: "daemon-1".to_string(),
        }];
        let outcome = client
            .batch_register_multipart("org-1", &traces)
            .await
            .unwrap();
        assert_eq!(outcome.registered_traces.len(), 1);
        assert_eq!(outcome.registered_traces[0].trace_id, "trace-1");
    }

    #[tokio::test]
    async fn expected_trace_count_body_carries_the_daemon_id() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/org/org-1/recording/rec-1/expected-trace-count"))
            .and(body_json(serde_json::json!({
                "expected_trace_count": 3,
                "daemon_id": "daemon-1"
            })))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;
        let client = client(&server);

        client
            .put_expected_trace_count("org-1", "rec-1", 3, "daemon-1")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn retry_on_5xx_until_success() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [], "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server);
        let result = client.batch_register("org-1", &[]).await.unwrap();
        assert!(result.registered_traces.is_empty());
    }

    #[tokio::test]
    async fn reloads_auth_on_401() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/org/org-1/recording/rec-1/resumable_upload_url"))
            .respond_with(ResponseTemplate::new(401))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/org/org-1/recording/rec-1/resumable_upload_url"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "url": "https://upload.example/abc"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let calls = Arc::new(AtomicUsize::new(0));
        struct CountingProvider {
            calls: Arc<AtomicUsize>,
        }
        #[async_trait::async_trait]
        impl AuthProvider for CountingProvider {
            async fn bearer_token(&self) -> Result<String, AuthError> {
                Ok("token".to_string())
            }
            async fn reload(&self) -> Result<(), AuthError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let auth = Arc::new(CountingProvider {
            calls: Arc::clone(&calls),
        });
        let client = ApiClient::new(options(server.uri()), auth).unwrap();
        let url = client
            .fetch_resumable_upload_url("org-1", "rec-1", "path", "application/json")
            .await
            .unwrap();
        assert_eq!(url, "https://upload.example/abc");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn upload_parts_reloads_auth_on_401() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/org/org-1/uploads/parts"))
            .respond_with(ResponseTemplate::new(401))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v2/org/org-1/uploads/parts"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "uploads": [], "missing_upload_ids": ["upload-1"]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let calls = Arc::new(AtomicUsize::new(0));
        struct CountingProvider {
            calls: Arc<AtomicUsize>,
        }
        #[async_trait::async_trait]
        impl AuthProvider for CountingProvider {
            async fn bearer_token(&self) -> Result<String, AuthError> {
                Ok("token".to_string())
            }
            async fn reload(&self) -> Result<(), AuthError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let auth = Arc::new(CountingProvider {
            calls: Arc::clone(&calls),
        });
        let client = ApiClient::new(options(server.uri()), auth).unwrap();
        let response = client
            .upload_parts(
                "org-1",
                &[UploadPartsRequest {
                    upload_id: "upload-1".to_string(),
                    part_numbers: vec![1],
                }],
            )
            .await
            .unwrap();
        assert_eq!(response.missing_upload_ids, vec!["upload-1"]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn exhausts_retry_budget_then_surfaces_status() {
        // A persistently failing retryable status must stop after the budget
        // (`max_retries` attempts total) and surface the error rather than
        // retrying forever. `expect(3)` pins the bounded attempt count.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(503))
            .expect(3)
            .mount(&server)
            .await;

        let client = client(&server);
        let error = client.batch_register("org-1", &[]).await.unwrap_err();
        match error {
            ApiClientError::Status { status, .. } => {
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[tokio::test]
    async fn reloads_auth_at_most_once_on_repeated_401() {
        // A 401 triggers exactly one token reload; a second 401 surfaces as an
        // error instead of looping forever on reload + retry.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;

        let calls = Arc::new(AtomicUsize::new(0));
        struct CountingProvider {
            calls: Arc<AtomicUsize>,
        }
        #[async_trait::async_trait]
        impl AuthProvider for CountingProvider {
            async fn bearer_token(&self) -> Result<String, AuthError> {
                Ok("token".to_string())
            }
            async fn reload(&self) -> Result<(), AuthError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }
        let auth = Arc::new(CountingProvider {
            calls: Arc::clone(&calls),
        });
        let client = ApiClient::new(options(server.uri()), auth).unwrap();

        let error = client.batch_register("org-1", &[]).await.unwrap_err();
        assert!(
            matches!(error, ApiClientError::Status { status, .. } if status == StatusCode::UNAUTHORIZED),
            "a repeated 401 surfaces as an error, not an infinite reload loop"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "auth is reloaded exactly once, not on every 401"
        );
    }

    fn status_error(status: u16, body: serde_json::Value) -> ApiClientError {
        ApiClientError::Status {
            status: StatusCode::from_u16(status).unwrap(),
            body: body.to_string(),
        }
    }

    #[test]
    fn a_cancelled_410_is_told_apart_from_a_404() {
        let cancelled = status_error(
            410,
            serde_json::json!({ "detail": { "error_type": "RECORDING_CANCELLED" } }),
        );
        assert!(cancelled.is_recording_cancelled());
        assert!(!cancelled.is_not_found());

        let not_found = status_error(404, serde_json::json!({ "detail": "Recording not found." }));
        assert!(!not_found.is_recording_cancelled());
        assert!(not_found.is_not_found());
    }

    #[test]
    fn a_410_without_the_cancelled_code_is_not_a_cancellation() {
        // An expired upload session is also 410; only the code means cancelled.
        let expired = status_error(410, serde_json::json!({ "detail": "gone" }));
        assert!(!expired.is_recording_cancelled());
        assert!(!expired.is_not_found());

        let wrong_status = status_error(
            404,
            serde_json::json!({ "detail": { "error_type": "RECORDING_CANCELLED" } }),
        );
        assert!(!wrong_status.is_recording_cancelled());
    }

    #[test]
    fn only_the_instance_limit_code_marks_an_instance_limit_refusal() {
        let limited = status_error(
            406,
            serde_json::json!({ "detail": { "error_type": "ROBOT_INSTANCE_LIMIT_REACHED" } }),
        );
        assert!(limited.is_robot_instance_limit_reached());

        let plain = status_error(406, serde_json::json!({ "detail": "not acceptable" }));
        assert!(!plain.is_robot_instance_limit_reached());

        let wrong_status = status_error(
            409,
            serde_json::json!({ "detail": { "error_type": "ROBOT_INSTANCE_LIMIT_REACHED" } }),
        );
        assert!(!wrong_status.is_robot_instance_limit_reached());
    }

    #[test]
    fn only_the_shared_upload_code_marks_a_shared_refusal() {
        let refused = status_error(
            403,
            serde_json::json!({ "detail": { "error_type": "SHARED_UPLOAD_NOT_ALLOWED" } }),
        );
        assert!(refused.is_shared_upload_refused());

        // The organisation and role check, and the same words with no code.
        for body in [
            serde_json::json!({ "detail": "Insufficient permissions" }),
            serde_json::json!({
                "detail": { "error": "User is not authorized to upload shared datasets." }
            }),
        ] {
            assert!(!status_error(403, body).is_shared_upload_refused());
        }
        let wrong_status = status_error(
            409,
            serde_json::json!({ "detail": { "error_type": "SHARED_UPLOAD_NOT_ALLOWED" } }),
        );
        assert!(!wrong_status.is_shared_upload_refused());
    }

    #[tokio::test]
    async fn non_retryable_status_surfaces_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(400).set_body_string("bad request"))
            .expect(1)
            .mount(&server)
            .await;

        let client = client(&server);
        let error = client.batch_register("org-1", &[]).await.unwrap_err();
        match error {
            ApiClientError::Status { status, body } => {
                assert_eq!(status, StatusCode::BAD_REQUEST);
                assert!(body.contains("bad request"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
}
