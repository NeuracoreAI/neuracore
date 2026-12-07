//! Strongly-typed rows and lifecycle enums for the daemon's SQLite tables.
//!
//! The enum string values are part of the integration-test contract: the
//! constants in `tests/integration/platform/data_daemon/shared/db_constants.py`
//! pin the string columns, so the stored spellings must stay stable.

use std::collections::BTreeMap;
use std::str::FromStr;

use chrono::NaiveDateTime;
use serde::{Deserialize, Serialize};
use sqlx::Row;
use thiserror::Error;

macro_rules! string_enum {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $(
                $(#[$variant_meta:meta])*
                $variant:ident => $value:literal,
            )+
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        $vis enum $name {
            $(
                $(#[$variant_meta])*
                $variant,
            )+
        }

        impl $name {
            /// Wire-format string used in the SQLite column.
            pub fn as_str(self) -> &'static str {
                match self {
                    $(
                        Self::$variant => $value,
                    )+
                }
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = ParseEnumError;
            fn from_str(value: &str) -> Result<Self, Self::Err> {
                match value {
                    $(
                        $value => Ok(Self::$variant),
                    )+
                    other => Err(ParseEnumError {
                        kind: stringify!($name),
                        value: other.to_string(),
                    }),
                }
            }
        }
    };
}

/// Returned when a status string read from SQLite does not match any known
/// variant. Surfaced as a `StateStoreError::Decode` by the store
/// implementation.
#[derive(Debug, Clone, Error)]
#[error("invalid {kind} value: '{value}'")]
pub struct ParseEnumError {
    /// Enum type name that failed to parse.
    pub kind: &'static str,
    /// Offending column value.
    pub value: String,
}

string_enum! {
    /// Write/persistence lifecycle for a trace.
    ///
    /// Matches `TraceWriteStatus` in `neuracore/data_daemon/models.py`.
    pub enum TraceWriteStatus {
        Pending         => "pending",
        Initializing    => "initializing",
        Writing         => "writing",
        PendingMetadata => "pending_metadata",
        Written         => "written",
        Failed          => "failed",
    }
}

string_enum! {
    /// Backend registration lifecycle for a trace.
    pub enum TraceRegistrationStatus {
        Pending     => "pending",
        Registering => "registering",
        Registered  => "registered",
        Retrying    => "retrying",
        Failed      => "failed",
    }
}

string_enum! {
    /// Upload lifecycle for a trace.
    pub enum TraceUploadStatus {
        Pending   => "pending",
        Queued    => "queued",
        Uploading => "uploading",
        Paused    => "paused",
        Uploaded  => "uploaded",
        Retrying  => "retrying",
        Failed    => "failed",
    }
}

string_enum! {
    /// Standardised error codes for trace failures.
    pub enum TraceErrorCode {
        Unknown             => "unknown",
        WriteFailed         => "write_failed",
        EncodeFailed        => "encode_failed",
        UploadFailed        => "upload_failed",
        DiskFull            => "disk_full",
        NetworkError        => "network_error",
        ProgressReportError => "progress_report_error",
        RecordingCancelled  => "recording_cancelled",
        RecordingNotPending => "recording_not_pending",
    }
}

string_enum! {
    /// Status of progress report for a recording.
    pub enum ProgressReportStatus {
        Pending   => "pending",
        Reporting => "reporting",
        Reported  => "reported",
    }
}

string_enum! {
    /// Whether the server has confirmed a robot or dataset row.
    pub enum ResolutionStatus {
        /// The server has yet to confirm the row: it is new, or connected or
        /// selected again and due to be checked.
        Pending => "pending",
        /// The server confirmed the row; its server id is set.
        Done    => "done",
        /// The server refused the row for good.
        Failed  => "failed",
    }
}

string_enum! {
    /// Why a robot or dataset row is held `pending`, or why it `failed`.
    pub enum ResolutionReason {
        /// The account cannot record in the row's organization.
        NotInOrg           => "not_in_org",
        /// The API key was rejected or is missing.
        Credentials        => "credentials",
        /// A dataset of the other kind, shared or private, has the name.
        NameTaken          => "name_taken",
        /// The robot instance is archived.
        RobotArchived      => "robot_archived",
        /// The organization is at its robot instance limit.
        RobotInstanceLimit => "robot_instance_limit",
        /// The account may not create shared datasets. Final.
        SharedNotAllowed   => "shared_not_allowed",
        /// The server rejected the request itself. Final.
        Rejected           => "rejected",
    }
}

/// The item of an import session a recording imports.
///
/// An import recording has no robot instance; this pair identifies it locally
/// and to the backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportItem {
    /// The backend import session the item belongs to.
    pub import_session_id: String,
    /// The item's stable key within the session.
    pub item_key: String,
}

impl ImportItem {
    fn from_columns(import_session_id: Option<String>, item_key: Option<String>) -> Option<Self> {
        Some(ImportItem {
            import_session_id: import_session_id?,
            item_key: item_key?,
        })
    }
}

/// A row from the `recordings` table.
///
/// The daemon owns recording identity: `recording_index` is the local primary
/// key (AUTOINCREMENT), allocated when the `StartRecording` envelope is first
/// seen; `recording_id` is the cloud handle, filled asynchronously by the
/// recording-start notifier once `/recording/start` lands. The two are
/// independent — never aliased.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordingRow {
    /// Local primary key (AUTOINCREMENT). The daemon keys every internal
    /// structure and the `traces` foreign key on this.
    pub recording_index: i64,
    /// Cloud handle. `None` until `/recording/start` is notified. Every cloud
    /// URL reads this straight from the row; downstream coordinators wait for
    /// it, so an offline recording stays pending until the daemon is online.
    pub recording_id: Option<String>,
    /// Robot identifier — first half of the source key.
    pub robot_id: Option<String>,
    /// Robot instance — second half of the source key.
    pub robot_instance: Option<i64>,
    /// Dataset identifier, when supplied.
    pub dataset_id: Option<String>,
    /// The recording's row in `robots`.
    pub robot_index: Option<i64>,
    /// The recording's row in `datasets`.
    pub dataset_index: Option<i64>,
    /// When the reaper first saw that the recording can never upload. It
    /// deletes the recording a fixed time later.
    pub failed_at: Option<NaiveDateTime>,
    /// Caller's start of the recording in microseconds on its data clock.
    pub start_timestamp_us: Option<i64>,
    /// Wall-clock time of the start (Unix nanoseconds): the producer's publish time, or the daemon's clock when the daemon
    /// observed or received it.
    pub start_publish_timestamp_ns: Option<i64>,
    /// Caller's stop or cancel of the recording in microseconds on its data
    /// clock.
    pub stop_timestamp_us: Option<i64>,
    /// Wall-clock time of the stop or cancel (Unix nanoseconds): the producer's publish time, or the daemon's clock when the daemon
    /// observed or received it.
    pub stop_publish_timestamp_ns: Option<i64>,
    /// Expected number of traces, set when the producer declares it.
    pub expected_trace_count: Option<i64>,
    /// `1` once the expected trace count has been reported to the backend.
    pub expected_trace_count_reported: i64,
    /// Progress-report lifecycle for this recording.
    pub progress_reported: ProgressReportStatus,
    /// User tag names given with the stop, sent to the backend with
    /// `/recording/stop`. Empty when the stop carried none.
    pub stop_tags: Vec<String>,
    /// Set when the producer issues a stop command.
    pub stopped_at: Option<NaiveDateTime>,
    /// Set when the producer issues a cancel command. Cancelled recordings
    /// are ignored by the cloud coordinators and skipped by the progress
    /// reporter.
    pub cancelled_at: Option<NaiveDateTime>,
    /// Set when the recording-start notifier successfully POSTed
    /// `/recording/start` and persisted the cloud `recording_id`.
    pub backend_start_notified_at: Option<NaiveDateTime>,
    /// Set when the recording-stop notifier successfully POSTed
    /// `/recording/stop` to the backend. `None` means the backend has not
    /// yet been notified — typically a recording stopped while the daemon
    /// was offline; the notifier sweeps these on startup.
    pub backend_stop_notified_at: Option<NaiveDateTime>,
    /// Set when the recording-cancel notifier successfully POSTed
    /// `/recording/cancel` to the backend. `None` means either the recording
    /// was never cancelled, or cancellation has not yet been notified.
    pub backend_cancel_notified_at: Option<NaiveDateTime>,
    /// Set when the backend answered 404 for the recording's uploads or
    /// progress. Its remaining uploads are failed and its files kept.
    pub backend_not_found_at: Option<NaiveDateTime>,
    /// The import session item, for a recording that imports one.
    pub import_item: Option<ImportItem>,
    /// First-seen timestamp.
    pub created_at: NaiveDateTime,
    /// Last write timestamp; bumped on every row mutation.
    pub last_updated: NaiveDateTime,
}

impl RecordingRow {
    /// Decode a SQLite row into a [`RecordingRow`].
    pub(crate) fn from_row(row: &sqlx::sqlite::SqliteRow) -> Result<Self, sqlx::Error> {
        let progress_reported = parse_column::<ProgressReportStatus>(row, "progress_reported")?;
        let stop_tags = row
            .try_get::<Option<String>, _>("stop_tags")?
            .map(|json| serde_json::from_str(&json))
            .transpose()
            .map_err(|error| sqlx::Error::ColumnDecode {
                index: "stop_tags".into(),
                source: Box::new(error),
            })?
            .unwrap_or_default();
        Ok(RecordingRow {
            recording_index: row.try_get("recording_index")?,
            recording_id: row.try_get("recording_id")?,
            robot_id: row.try_get("robot_id")?,
            robot_instance: row.try_get("robot_instance")?,
            dataset_id: row.try_get("dataset_id")?,
            robot_index: row.try_get("robot_index")?,
            dataset_index: row.try_get("dataset_index")?,
            failed_at: row.try_get("failed_at")?,
            start_timestamp_us: row.try_get("start_timestamp_us")?,
            start_publish_timestamp_ns: row.try_get("start_publish_timestamp_ns")?,
            stop_timestamp_us: row.try_get("stop_timestamp_us")?,
            stop_publish_timestamp_ns: row.try_get("stop_publish_timestamp_ns")?,
            expected_trace_count: row.try_get("expected_trace_count")?,
            expected_trace_count_reported: row.try_get("expected_trace_count_reported")?,
            progress_reported,
            stop_tags,
            stopped_at: row.try_get("stopped_at")?,
            cancelled_at: row.try_get("cancelled_at")?,
            backend_start_notified_at: row.try_get("backend_start_notified_at")?,
            backend_stop_notified_at: row.try_get("backend_stop_notified_at")?,
            backend_cancel_notified_at: row.try_get("backend_cancel_notified_at")?,
            backend_not_found_at: row.try_get("backend_not_found_at")?,
            import_item: ImportItem::from_columns(
                row.try_get("import_session_id")?,
                row.try_get("item_key")?,
            ),
            created_at: row.try_get("created_at")?,
            last_updated: row.try_get("last_updated")?,
        })
    }
}

/// A row from the `robots` table: one robot instance, connected online or
/// offline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RobotRow {
    /// Primary key; what the rest of the daemon uses for this robot instance.
    pub robot_index: i64,
    /// The organization it is connected in. `None` only for a row made for a
    /// recording that predates the `robots` table.
    pub org_id: Option<String>,
    /// `None` only for a row made for a recording that predates the table.
    pub name: Option<String>,
    pub shared: bool,
    pub instance: i64,
    /// Overwrite the server's URDF with the saved package.
    pub overwrite_urdf: bool,
    /// The URDF package the SDK saved for the server, until it is sent.
    pub package_path: Option<String>,
    /// The server's id, once confirmed.
    pub cloud_robot_id: Option<String>,
    pub status: ResolutionStatus,
    pub reason: Option<ResolutionReason>,
    /// When the server may next be asked about a pending row; `None`: now.
    pub next_attempt_at: Option<NaiveDateTime>,
    pub last_used_at: NaiveDateTime,
    pub created_at: NaiveDateTime,
}

impl RobotRow {
    /// Decode a SQLite row into a [`RobotRow`].
    pub(crate) fn from_row(row: &sqlx::sqlite::SqliteRow) -> Result<Self, sqlx::Error> {
        Ok(RobotRow {
            robot_index: row.try_get("robot_index")?,
            org_id: row.try_get("org_id")?,
            name: row.try_get("name")?,
            shared: row.try_get("shared")?,
            instance: row.try_get("instance")?,
            overwrite_urdf: row.try_get("overwrite_urdf")?,
            package_path: row.try_get("package_path")?,
            cloud_robot_id: row.try_get("cloud_robot_id")?,
            status: parse_column(row, "status")?,
            reason: parse_optional_column(row, "reason")?,
            next_attempt_at: row.try_get("next_attempt_at")?,
            last_used_at: row.try_get("last_used_at")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

/// A row from the `datasets` table: one dataset, selected online or offline,
/// or named by a recording started from the web app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DatasetRow {
    /// Primary key; what the rest of the daemon uses for this dataset.
    pub dataset_index: i64,
    /// `None` only for a row made for a recording that predates the table.
    pub org_id: Option<String>,
    /// `None` for a row made for a recording that predates the table, or for
    /// a recording started from the web app.
    pub name: Option<String>,
    pub shared: bool,
    pub description: Option<String>,
    pub tags: Vec<String>,
    /// The server's id, once confirmed.
    pub cloud_dataset_id: Option<String>,
    pub status: ResolutionStatus,
    pub reason: Option<ResolutionReason>,
    /// When the server may next be asked about a pending row; `None`: now.
    pub next_attempt_at: Option<NaiveDateTime>,
    pub last_used_at: NaiveDateTime,
    pub created_at: NaiveDateTime,
}

impl DatasetRow {
    /// Decode a SQLite row into a [`DatasetRow`].
    pub(crate) fn from_row(row: &sqlx::sqlite::SqliteRow) -> Result<Self, sqlx::Error> {
        let tags: String = row.try_get("tags")?;
        let tags = serde_json::from_str(&tags).map_err(|error| sqlx::Error::ColumnDecode {
            index: "tags".into(),
            source: Box::new(error),
        })?;
        Ok(DatasetRow {
            dataset_index: row.try_get("dataset_index")?,
            org_id: row.try_get("org_id")?,
            name: row.try_get("name")?,
            shared: row.try_get("shared")?,
            description: row.try_get("description")?,
            tags,
            cloud_dataset_id: row.try_get("cloud_dataset_id")?,
            status: parse_column(row, "status")?,
            reason: parse_optional_column(row, "reason")?,
            next_attempt_at: row.try_get("next_attempt_at")?,
            last_used_at: row.try_get("last_used_at")?,
            created_at: row.try_get("created_at")?,
        })
    }
}

/// A row from the `traces` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRecord {
    /// Primary key (daemon-minted UUID).
    pub trace_id: String,
    /// Parent recording (local `recording_index`).
    pub recording_index: i64,
    /// Write lifecycle.
    pub write_status: TraceWriteStatus,
    /// Registration lifecycle.
    pub registration_status: TraceRegistrationStatus,
    /// Upload lifecycle.
    pub upload_status: TraceUploadStatus,
    /// Wire data-type label (e.g. `"video"`); free-form string carried verbatim.
    pub data_type: Option<String>,
    /// Producer-supplied data-type name.
    pub data_type_name: Option<String>,
    /// Filesystem path to the on-disk artefact.
    pub path: Option<String>,
    /// Bytes written so far.
    pub bytes_written: i64,
    /// Total bytes once finalised (`0` while in progress).
    pub total_bytes: i64,
    /// Bytes uploaded so far.
    pub bytes_uploaded: i64,
    /// Latest error code, if any.
    pub error_code: Option<TraceErrorCode>,
    /// Latest error message, if any.
    pub error_message: Option<String>,
    /// JSON-encoded `{filepath: session_uri}` map populated by the
    /// registration coordinator. The uploader reads this back on
    /// `ReadyForUpload` and dispatches one resumable upload per entry.
    pub upload_session_uris: Option<String>,
    /// When the status coordinator's `UPLOAD_COMPLETE` PUT for this trace
    /// was acknowledged by the backend. `NULL` until then; the reaper only
    /// reclaims recordings whose traces are all stamped (or have exhausted
    /// [`completion_report_attempts`](Self::completion_report_attempts)).
    /// Note: failed traces emit a terminal status through the same path, so
    /// a stamp means "final status acked", NOT "uploaded successfully" —
    /// `upload_status` stays the authority on upload success.
    pub completion_reported_at: Option<NaiveDateTime>,
    /// How many times the reconcile pass has re-driven this trace's
    /// completion PUT; reclaim opens once the attempts are exhausted.
    pub completion_report_attempts: i64,
    /// How many times the uploader restarted this trace's uploads.
    pub upload_restarts: i64,
    /// First-seen timestamp.
    pub created_at: NaiveDateTime,
    /// Last write timestamp; bumped on every row mutation.
    pub last_updated: NaiveDateTime,
}

impl TraceRecord {
    /// Decode a SQLite row into a [`TraceRecord`].
    pub(crate) fn from_row(row: &sqlx::sqlite::SqliteRow) -> Result<Self, sqlx::Error> {
        let write_status = parse_column::<TraceWriteStatus>(row, "write_status")?;
        let registration_status =
            parse_column::<TraceRegistrationStatus>(row, "registration_status")?;
        let upload_status = parse_column::<TraceUploadStatus>(row, "upload_status")?;
        let error_code = row
            .try_get::<Option<String>, _>("error_code")?
            .map(|raw| {
                TraceErrorCode::from_str(&raw).map_err(|error| decode_error("error_code", error))
            })
            .transpose()?;
        Ok(TraceRecord {
            trace_id: row.try_get("trace_id")?,
            recording_index: row.try_get("recording_index")?,
            write_status,
            registration_status,
            upload_status,
            data_type: row.try_get("data_type")?,
            data_type_name: row.try_get("data_type_name")?,
            path: row.try_get("path")?,
            bytes_written: row.try_get("bytes_written")?,
            total_bytes: row.try_get("total_bytes")?,
            bytes_uploaded: row.try_get("bytes_uploaded")?,
            error_code,
            error_message: row.try_get("error_message")?,
            upload_session_uris: row.try_get("upload_session_uris")?,
            completion_reported_at: row.try_get("completion_reported_at")?,
            completion_report_attempts: row.try_get("completion_report_attempts")?,
            upload_restarts: row.try_get("upload_restarts")?,
            created_at: row.try_get("created_at")?,
            last_updated: row.try_get("last_updated")?,
        })
    }
}

/// One file's S3 multipart upload, a row of the `trace_uploads` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartUpload {
    /// Backend ID of the upload.
    pub upload_id: String,
    /// Size of every part except the last.
    pub part_size_bytes: u64,
    /// Presigned PUT URL of the next part to send, when it is known.
    pub active_part_url: Option<String>,
    /// Presigned POST URL that completes the upload.
    pub complete_url: String,
    /// Whether the store completed the upload with the file's CRC32C.
    pub completed: bool,
}

impl MultipartUpload {
    /// Decode a `trace_uploads` row into its filepath and upload.
    pub(crate) fn from_row(row: &sqlx::sqlite::SqliteRow) -> Result<(String, Self), sqlx::Error> {
        Ok((
            row.try_get("filepath")?,
            MultipartUpload {
                upload_id: row.try_get("upload_id")?,
                part_size_bytes: row.try_get("part_size_bytes")?,
                active_part_url: row.try_get("active_part_url")?,
                complete_url: row.try_get("complete_url")?,
                completed: row.try_get("completed")?,
            },
        ))
    }
}

/// A trace's multipart uploads, keyed by cloud filepath.
pub type MultipartUploads = BTreeMap<String, MultipartUpload>;

/// The ETag of each part the store accepted for one upload, by part number.
pub type UploadedParts = BTreeMap<u32, String>;

fn parse_column<T>(row: &sqlx::sqlite::SqliteRow, column: &'static str) -> Result<T, sqlx::Error>
where
    T: FromStr<Err = ParseEnumError>,
{
    let raw: String = row.try_get(column)?;
    T::from_str(&raw).map_err(|error| decode_error(column, error))
}

fn parse_optional_column<T>(
    row: &sqlx::sqlite::SqliteRow,
    column: &'static str,
) -> Result<Option<T>, sqlx::Error>
where
    T: FromStr<Err = ParseEnumError>,
{
    let raw: Option<String> = row.try_get(column)?;
    raw.map(|raw| T::from_str(&raw).map_err(|error| decode_error(column, error)))
        .transpose()
}

fn decode_error(column: &'static str, error: ParseEnumError) -> sqlx::Error {
    sqlx::Error::ColumnDecode {
        index: column.to_string(),
        source: Box::new(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enum_round_trip_through_str() {
        for status in [
            TraceWriteStatus::Pending,
            TraceWriteStatus::Initializing,
            TraceWriteStatus::Writing,
            TraceWriteStatus::PendingMetadata,
            TraceWriteStatus::Written,
            TraceWriteStatus::Failed,
        ] {
            assert_eq!(TraceWriteStatus::from_str(status.as_str()).unwrap(), status);
        }
    }

    #[test]
    fn enum_string_values_match_on_disk_contract() {
        // Spot-check a few values that integration tests assert on.
        assert_eq!(
            TraceWriteStatus::PendingMetadata.as_str(),
            "pending_metadata"
        );
        assert_eq!(TraceUploadStatus::Uploaded.as_str(), "uploaded");
        assert_eq!(ProgressReportStatus::Reported.as_str(), "reported");
        assert_eq!(TraceErrorCode::DiskFull.as_str(), "disk_full");
    }

    #[test]
    fn parse_rejects_unknown_value() {
        let error = TraceUploadStatus::from_str("bogus").unwrap_err();
        assert_eq!(error.value, "bogus");
        assert_eq!(error.kind, "TraceUploadStatus");
    }
}
