//! SQLite-backed implementation of the daemon's [`StateStore`].
//!
//! The persistence layer: schema migration via `sqlx`, WAL pragmas on every
//! connection, and the CRUD operations the per-trace actors and registration
//! coordinator rely on.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use chrono::{NaiveDateTime, Utc};
use data_daemon_shared::{
    limit_reasons, resolution_detail, DatasetSpec, ReasonCount, RecordingCount, RobotSpec, Subject,
    SubjectKind, NANOSECONDS_PER_MICROSECOND,
};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{ConnectOptions, SqliteConnection, SqlitePool};
use thiserror::Error;

use crate::state::schema::{
    DatasetRow, MultipartUpload, MultipartUploads, ProgressReportStatus, RecordingRow,
    ResolutionReason, ResolutionStatus, RobotRow, TraceErrorCode, TraceRecord,
    TraceRegistrationStatus, TraceUploadStatus, TraceWriteStatus, UploadedParts,
};

/// Embedded migrations, applied on every [`SqliteStateStore::open`].
static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

/// Busy timeout (`PRAGMA busy_timeout`) applied to every connection.
///
/// With the read/write pool split only one connection ever writes, but a
/// background WAL checkpoint or an external reader can still briefly hold the
/// database lock; 5 s comfortably absorbs those transient holds without masking
/// a genuine deadlock.
const BUSY_TIMEOUT_MS: u32 = 5000;

/// Connections in the read pool. Only the cloud coordinators (a handful of
/// periodic tasks) read concurrently, so a small pool is ample; the writer
/// lives on its own single-connection pool and never competes for these.
const READ_POOL_CONNECTIONS: u32 = 4;

/// How many reconcile re-sends a trace's completion PUT gets before the
/// recording reaper is allowed to reclaim the recording anyway. At the
/// reconcile cadence this bounds a persistently-rejected completion to
/// roughly ten minutes of retention, instead of pinning the disk forever.
pub const MAX_COMPLETION_REPORT_ATTEMPTS: i64 = 20;

/// Errors surfaced by [`StateStore`] operations.
#[derive(Debug, Error)]
pub enum StateStoreError {
    /// Wrapped `sqlx` error from a query or migration.
    #[error(transparent)]
    Sqlx(#[from] sqlx::Error),
    /// Wrapped migration error.
    #[error(transparent)]
    Migration(#[from] sqlx::migrate::MigrateError),
    /// Failed to create the SQLite parent directory.
    #[error("failed to prepare state directory {path}: {source}")]
    Io {
        /// Directory whose creation failed.
        path: PathBuf,
        /// Underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// An import recording has no organization to upload to. Its
    /// organization is captured when the import starts; no other one is
    /// substituted.
    #[error("import recording {recording_index} has no organization")]
    ImportWithoutOrg {
        /// The recording missing its organization.
        recording_index: i64,
    },
}

/// One recording start, stop or cancel, with its caller and wall-clock times.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecordingTimestamp {
    /// Wall-clock time (Unix nanoseconds): the producer's publish time, or the daemon's clock when the daemon
    /// observed or received it.
    pub publish_timestamp_ns: i64,
    /// Caller's timestamp in microseconds on its data clock. `None` for a
    /// stop the daemon observed itself: the store then derives it on the
    /// recording's own clock as the start plus the publish time elapsed since
    /// the start. The daemon always gives a start the caller's value; the
    /// store's fallback to the publish time in microseconds for a start is
    /// only test support for rows that tests create directly.
    pub timestamp_us: Option<i64>,
}

impl RecordingTimestamp {
    /// A recording timestamp for a boundary the daemon observed itself at `publish_timestamp_ns`.
    pub fn observed_at(publish_timestamp_ns: i64) -> Self {
        Self {
            publish_timestamp_ns,
            timestamp_us: None,
        }
    }
}

/// Parameters for inserting a new recording row.
///
/// The daemon supplies the source identity and metadata from the
/// `StartRecording` envelope; the store allocates the `recording_index`.
#[derive(Debug, Clone, Default)]
pub struct NewRecording<'a> {
    /// Robot identifier — first half of the source key.
    pub robot_id: Option<&'a str>,
    /// Robot instance — second half of the source key.
    pub robot_instance: Option<i64>,
    /// Dataset identifier.
    pub dataset_id: Option<&'a str>,
    /// The recording's row in `robots`.
    pub robot_index: Option<i64>,
    /// The recording's row in `datasets`.
    pub dataset_index: Option<i64>,
    /// The import session, for a recording that imports one of its items.
    pub import_session_id: Option<&'a str>,
    /// The imported item's key within its session.
    pub item_key: Option<&'a str>,
    /// The organization an import uploads to, captured when it started.
    pub import_org_id: Option<&'a str>,
    /// The recording's start.
    pub start: RecordingTimestamp,
}

/// SQL condition on `recordings r`: the recording can never upload. It is not
/// registered with the server and its robot or dataset row was refused, the
/// server no longer holds it, or one of its traces failed to write, register
/// or upload. Callers add `r.cancelled_at IS NULL`: a cancelled recording
/// fails its traces too, and the reaper removes it once the cancel is sent.
const NEVER_UPLOADS: &str = "((r.recording_id IS NULL \
         AND (EXISTS (SELECT 1 FROM robots rb_never \
                       WHERE rb_never.robot_index = r.robot_index \
                         AND rb_never.status = 'failed') \
              OR EXISTS (SELECT 1 FROM datasets ds_never \
                          WHERE ds_never.dataset_index = r.dataset_index \
                            AND ds_never.status = 'failed'))) \
       OR r.backend_not_found_at IS NOT NULL \
       OR EXISTS (SELECT 1 FROM traces t \
                   WHERE t.recording_index = r.recording_index \
                     AND (t.write_status = 'failed' \
                          OR t.registration_status = 'failed' \
                          OR t.upload_status = 'failed')))";

/// What the recordings on this machine are waiting on, for the status query.
///
/// Cancelled recordings, and ones the server no longer has, are left out:
/// they are on their way to being cleaned up, not to the server.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatusCounts {
    /// Recordings the server has not heard of yet that can still upload,
    /// including the ones held back.
    pub waiting: RecordingCount,
    /// Recordings the server has started whose data is still uploading.
    pub uploading: RecordingCount,
    /// Robot and dataset rows held back until the user fixes something, by
    /// reason, with the recordings waiting on them. A recording whose robot
    /// and dataset are both held back counts once under each reason.
    pub blocked: Vec<ReasonCount>,
    /// Recordings that will never upload, and robot and dataset rows the
    /// server refused, by reason.
    pub failed: Vec<ReasonCount>,
}

/// What [`StateStore::delete_unused_rows`] deleted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UnusedRows {
    pub robots: u64,
    pub datasets: u64,
    /// Saved packages the deleted robot rows named, still to delete.
    pub packages: Vec<String>,
}

/// A robot instance's row after [`StateStore::connect_robot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedRobot {
    pub robot_index: i64,
    /// A saved package the new one replaced before it was sent, for the
    /// caller to delete.
    pub replaced_package: Option<String>,
}

/// Persistence interface for daemon state.
///
/// Covers the operations the dispatcher, per-trace actors, and cloud
/// coordinators need: recording / trace lifecycle transitions, upload
/// bookkeeping, and reconciliation queries. Recordings are keyed by the local
/// `recording_index` the store allocates; the cloud `recording_id` is a
/// separate, nullable column filled asynchronously.
#[async_trait]
pub trait StateStore: Send + Sync {
    /// Insert a new recording row, allocating its `recording_index`, and
    /// return it. Each `StartRecording` envelope opens a distinct recording,
    /// so this always inserts (never upserts).
    async fn create_recording(
        &self,
        new: NewRecording<'_>,
    ) -> Result<RecordingRow, StateStoreError>;

    /// Fetch a recording by its local index, returning `None` when absent.
    async fn get_recording(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Find or create the row for `spec`'s robot instance and mark it for the
    /// server to confirm: `pending`, due now and with no reason, keeping any
    /// server id: connecting again is a fresh attempt. A
    /// package in `spec` replaces one not yet sent, with its `overwrite_urdf`;
    /// a process connecting without one changes neither, so a camera process
    /// cannot undo the owner's request.
    async fn connect_robot(&self, spec: &RobotSpec) -> Result<ConnectedRobot, StateStoreError>;

    /// Find or create the row for `spec`'s dataset and mark it for the server
    /// to confirm, as [`Self::connect_robot`]. A description or tags in `spec`
    /// replace the row's; a process giving none keeps them. Returns its index.
    async fn select_dataset(&self, spec: &DatasetSpec) -> Result<i64, StateStoreError>;

    /// Fetch a robot row by its index.
    async fn get_robot(&self, robot_index: i64) -> Result<Option<RobotRow>, StateStoreError>;

    /// Fetch a dataset row by its index.
    async fn get_dataset(&self, dataset_index: i64) -> Result<Option<DatasetRow>, StateStoreError>;

    /// The robot rows the server is due to confirm at `now`: `pending`, with
    /// no wait running.
    async fn robots_to_resolve(&self, now: NaiveDateTime)
        -> Result<Vec<RobotRow>, StateStoreError>;

    /// The dataset rows the server is due to confirm at `now`, as
    /// [`Self::robots_to_resolve`].
    async fn datasets_to_resolve(
        &self,
        now: NaiveDateTime,
    ) -> Result<Vec<DatasetRow>, StateStoreError>;

    /// The earliest time a `pending` robot row may be asked about again:
    /// `now` for one that may be asked about already, `None` when no row is
    /// pending.
    async fn next_robot_attempt_at(
        &self,
        now: NaiveDateTime,
    ) -> Result<Option<NaiveDateTime>, StateStoreError>;

    /// As [`Self::next_robot_attempt_at`], for dataset rows.
    async fn next_dataset_attempt_at(
        &self,
        now: NaiveDateTime,
    ) -> Result<Option<NaiveDateTime>, StateStoreError>;

    /// Record that the server confirmed a robot row as `cloud_robot_id`, and
    /// dealt with `package`, the saved package the resolver read (sent, or
    /// not needed). The row is `done` only if no new package was saved for it
    /// meanwhile; otherwise it stays `pending` with the id, so the new package
    /// is sent too. Returns whether the row is `done`.
    async fn resolve_robot(
        &self,
        robot_index: i64,
        cloud_robot_id: &str,
        package: Option<&str>,
    ) -> Result<bool, StateStoreError>;

    /// Record that the server confirmed a dataset row as `cloud_dataset_id`.
    async fn resolve_dataset(
        &self,
        dataset_index: i64,
        cloud_dataset_id: &str,
    ) -> Result<(), StateStoreError>;

    /// Keep a `pending` robot row waiting until `until`, with `reason` when
    /// the user must fix something. Without a reason the earlier one stays:
    /// an outage does not show the user fixed it.
    async fn hold_robot(
        &self,
        robot_index: i64,
        reason: Option<ResolutionReason>,
        until: NaiveDateTime,
    ) -> Result<(), StateStoreError>;

    /// As [`Self::hold_robot`], for a dataset row.
    async fn hold_dataset(
        &self,
        dataset_index: i64,
        reason: Option<ResolutionReason>,
        until: NaiveDateTime,
    ) -> Result<(), StateStoreError>;

    /// The organization a recording's server calls go to: its robot row's,
    /// or for an import the one captured when it started. `None` when a
    /// robot recording has no robot row, or a row made for a recording that
    /// predates the `robots` table. An import without one is an error.
    async fn recording_org_id(
        &self,
        recording_index: i64,
    ) -> Result<Option<String>, StateStoreError>;

    /// The robot row whose server id is `cloud_robot_id` for `instance`, in
    /// `org_id` (or a row made before the `robots` table): the row a recording
    /// started from the web app is matched to, as its robot's logged data is
    /// labelled with that row. `None` when no row has the id yet.
    async fn robot_index_for_cloud_id(
        &self,
        org_id: &str,
        cloud_robot_id: &str,
        instance: i64,
    ) -> Result<Option<i64>, StateStoreError>;

    /// The dataset row for the server's dataset `cloud_dataset_id` in
    /// `org_id`, made already confirmed (and with no name) when there is none:
    /// a dataset the SDK read from the server, or one a recording started from
    /// the web app names, is known by its server id.
    async fn dataset_index_for_cloud_id(
        &self,
        org_id: &str,
        cloud_dataset_id: &str,
    ) -> Result<i64, StateStoreError>;

    /// Every saved robot package a robot row names, waiting to be sent.
    async fn robot_package_paths(&self) -> Result<Vec<String>, StateStoreError>;

    /// Count what the recordings, robots and datasets on this machine are
    /// waiting on, for the status query. Read-only. `failed_retention` is how
    /// long after a recording is stamped `failed_at` the reaper deletes it, or
    /// `None` when the reaper is off; a recording not stamped yet counts from
    /// now.
    async fn status_counts(
        &self,
        failed_retention: Option<std::time::Duration>,
    ) -> Result<StatusCounts, StateStoreError>;

    /// Clear `failed_at` on every recording that can upload again, such as
    /// one whose refused dataset was selected again, so a later failure gets
    /// the full retention. Then stamp `failed_at = now` on every recording
    /// that can never upload and is not stamped yet: it was not registered and its robot or dataset row was
    /// refused, the server no longer holds it, or a trace failed to write,
    /// register or upload. Cancelled recordings are left alone. Returns how
    /// many were stamped.
    async fn stamp_failed_recordings(&self) -> Result<u64, StateStoreError>;

    /// List the recordings that can never upload and were stamped `failed_at`
    /// at or before `cutoff`, for the reaper to delete. Oldest first.
    async fn recordings_failed_before(
        &self,
        cutoff: NaiveDateTime,
    ) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// Set robot row `robot_index`'s `last_used_at` to now: its data is still
    /// arriving, so the reaper keeps it.
    async fn mark_robot_used(&self, robot_index: i64) -> Result<(), StateStoreError>;

    /// Delete the robot and dataset rows the reaper no longer needs: `done` or
    /// `failed`, used by no recording, and last used at or before `cutoff`. A
    /// process that connects or selects one again gets a new row. Returns the
    /// saved packages the deleted robot rows named, for the caller to delete.
    async fn delete_unused_rows(
        &self,
        cutoff: NaiveDateTime,
    ) -> Result<UnusedRows, StateStoreError>;

    /// The start notifier's periodic set, oldest first: recordings not yet
    /// started on the server that are cancelled (to settle), or whose start
    /// was never sent and whose robot and dataset rows, if any, are confirmed
    /// (an import waits on neither).
    async fn recordings_for_start_resweep(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// Stamp that the start notifier is sending the recording's start, so a
    /// re-check never sends it again.
    async fn mark_start_sent(&self, recording_index: i64) -> Result<(), StateStoreError>;

    /// Mark a `pending` robot row refused for good, with `reason`.
    async fn fail_robot(
        &self,
        robot_index: i64,
        reason: ResolutionReason,
    ) -> Result<(), StateStoreError>;

    /// Mark a `pending` dataset row refused for good, with `reason`.
    async fn fail_dataset(
        &self,
        dataset_index: i64,
        reason: ResolutionReason,
    ) -> Result<(), StateStoreError>;

    /// Return the most recently created recordings for a source, ordered by
    /// `recording_index` ascending. Used by the recovery sweep and the
    /// integration tests to correlate a recorded session to its DB rows.
    #[allow(dead_code)]
    async fn recordings_for_source(
        &self,
        robot_index: i64,
        robot_instance: i64,
    ) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// Stamp the cloud `recording_id` **and** `backend_start_notified_at`
    /// after the recording-start notifier successfully POSTed
    /// `/recording/start`. Idempotent.
    async fn mark_recording_start_notified(
        &self,
        recording_index: i64,
        recording_id: &str,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Look up the local `recording_index` already assigned to `recording_id`,
    /// if any.
    async fn recording_index_for_cloud_id(
        &self,
        recording_id: &str,
    ) -> Result<Option<i64>, StateStoreError>;

    /// Look up a recording that has `recording_id` as its cloud id, or that
    /// has no cloud id yet and started within `tolerance_us` of
    /// `start_timestamp_us` for this source. A stopped or cancelled recording
    /// counts: its start POST can still be in flight.
    async fn recording_index_for_known_recording(
        &self,
        recording_id: &str,
        robot_index: i64,
        robot_instance: i64,
        start_timestamp_us: i64,
        tolerance_us: u64,
    ) -> Result<Option<i64>, StateStoreError>;

    /// List recordings whose `/recording/start` POST has not yet succeeded:
    /// `recording_id IS NULL` and `backend_start_notified_at IS NULL`. The
    /// start notifier's startup sweep.
    ///
    /// Cancelled rows are included so the notifier can settle a cancel that
    /// happened before `/recording/start`, allowing the reaper to remove it.
    async fn recordings_pending_start_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// Insert a trace row in the [`TraceWriteStatus::Initializing`] state under
    /// an existing recording. Idempotent on `trace_id`.
    #[allow(dead_code)]
    async fn create_trace(
        &self,
        recording_index: i64,
        trace_id: &str,
        data_type: Option<&str>,
        data_type_name: Option<&str>,
    ) -> Result<TraceRecord, StateStoreError>;

    /// Apply a partial update to an existing trace.
    ///
    /// Only set fields are written; unset fields preserve their existing value.
    /// Returns `Ok(())` whether or not a row matched (a missing `trace_id` is a
    /// no-op `UPDATE`).
    async fn update_trace(
        &self,
        trace_id: &str,
        update: TraceUpdate,
    ) -> Result<(), StateStoreError>;

    /// Fetch a trace by ID, returning `None` when absent.
    async fn get_trace(&self, trace_id: &str) -> Result<Option<TraceRecord>, StateStoreError>;

    /// Mark a trace registered and store the multipart upload of each of its
    /// files in place of any it had, with no uploaded parts.
    async fn mark_trace_registered(
        &self,
        trace_id: &str,
        uploads: &MultipartUploads,
    ) -> Result<(), StateStoreError>;

    /// Return the multipart uploads of a trace's files, keyed by cloud
    /// filepath. Empty before the trace is registered.
    async fn get_trace_uploads(&self, trace_id: &str) -> Result<MultipartUploads, StateStoreError>;

    /// Return the parts of a file's upload that the store accepted.
    async fn get_uploaded_parts(
        &self,
        trace_id: &str,
        filepath: &str,
    ) -> Result<UploadedParts, StateStoreError>;

    /// In one transaction, store the ETag of a part the store accepted and set
    /// the file's `active_part_url` to `next_part_url`.
    async fn save_uploaded_part(
        &self,
        trace_id: &str,
        filepath: &str,
        part_number: u32,
        etag: &str,
        next_part_url: Option<&str>,
    ) -> Result<(), StateStoreError>;

    /// Mark a file's upload completed and clear its `active_part_url`.
    async fn mark_trace_upload_completed(
        &self,
        trace_id: &str,
        filepath: &str,
    ) -> Result<(), StateStoreError>;

    /// Return all traces for the given recording, ordered by `created_at`.
    async fn list_traces_for_recording(
        &self,
        recording_index: i64,
    ) -> Result<Vec<TraceRecord>, StateStoreError>;

    /// Claim up to `limit` traces in [`TraceWriteStatus::Written`] /
    /// [`TraceRegistrationStatus::Pending`] for registration.
    ///
    /// Traces are eligible immediately when at least `limit` are ready (size
    /// trigger) or when their `last_updated` is older than `max_wait_secs`
    /// (age trigger) — the registration coordinator's debounce policy.
    ///
    /// Claimed rows are transitioned to
    /// [`TraceRegistrationStatus::Registering`] atomically inside a single
    /// transaction so two coordinators cannot double-claim.
    async fn claim_traces_for_registration(
        &self,
        limit: usize,
        max_wait_secs: f64,
    ) -> Result<Vec<TraceRecord>, StateStoreError>;

    /// Mark a recording as stopped, setting `stopped_at` (daemon wall clock)
    /// and the `stop` timestamp.
    ///
    /// Non-empty `tags` replace the stored stop tags. Empty `tags` keep them,
    /// so a stop without tags cannot erase the tags of an earlier one.
    ///
    /// Idempotent: re-stopping a recording that already has a `stopped_at`
    /// leaves the existing timestamps untouched so a duplicate `StopRecording`
    /// envelope does not slide the window forward.
    async fn mark_recording_stopped(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
        tags: &[String],
    ) -> Result<RecordingRow, StateStoreError>;

    /// Refine a retired recording's stop timestamp to the true stop that arrived
    /// after a later recording had already started (an inverted start/stop
    /// pair). Unlike [`mark_recording_stopped`](Self::mark_recording_stopped)
    /// this overwrites the stop timestamp even when already set, because the stop
    /// that superseded it was the *earlier*, accurate one; `stopped_at` (wall
    /// clock, already set when the recording was retired) is preserved. `tags`
    /// behave as in [`mark_recording_stopped`](Self::mark_recording_stopped).
    async fn refine_recording_stop(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
        tags: &[String],
    ) -> Result<RecordingRow, StateStoreError>;

    /// Store the user tag names given with a recording's stop.
    ///
    /// Empty `tags` change nothing, so a stop without tags cannot erase the
    /// tags of an earlier one.
    /// Stamp `backend_stop_notified_at = now` after the recording-stop
    /// notifier successfully POSTed `/recording/stop`. Idempotent: a second
    /// call leaves the existing timestamp untouched.
    async fn mark_recording_stop_notified(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Stamp `backend_cancel_notified_at = now` after the recording-cancel
    /// notifier successfully POSTed `/recording/cancel`. Idempotent.
    async fn mark_recording_cancel_notified(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// List recordings that have a cloud `recording_id` AND `cancelled_at IS
    /// NOT NULL` but whose backend cancel notification has not yet been
    /// delivered. Used by the recording-cancel notifier's startup sweep.
    async fn recordings_pending_cancel_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// List recordings that have been stopped, have a cloud `recording_id`,
    /// but whose backend `/recording/stop` notification has not yet been
    /// delivered. Skips cancelled recordings and recordings whose `/start` was
    /// never notified (a NULL `recording_id` means there is nothing to stop
    /// server-side; the start notifier fills it first, then this sweep fires).
    async fn recordings_pending_stop_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// List every recording row currently in the DB.
    ///
    /// Used by the progress reporter to discover stopped recordings whose
    /// traces have all finished uploading. Returned in `created_at` order.
    async fn list_recordings(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// List the `trace_id`s of every trace currently ready to upload
    /// (`upload_status` is `queued` or `retrying`).
    ///
    /// Server-side filtered via `idx_traces_upload_status` so the uploader's
    /// post-completion rescan does not walk every recording's full trace set
    /// (an O(recordings × traces) N+1 scan after each completed upload).
    async fn traces_ready_for_upload(&self) -> Result<Vec<String>, StateStoreError>;

    /// Promote every trace that is now both `registered` and `written` (and not
    /// already queued/uploading/uploaded) to `upload_status = queued`, returning
    /// the `(trace_id, recording_index)` of each one this call transitioned.
    ///
    /// Idempotent (each trace promotes at most once) and meant to be run on
    /// every registration drain: with pre-registration, registration can land
    /// before the trace's bytes are written, and `TraceWritten` is published
    /// before the write-behind batcher commits `write_status = written`. Running
    /// this on the periodic tick is the safety net that promotes such a trace
    /// once the write finally commits.
    async fn promote_ready_traces_to_queued(&self) -> Result<Vec<(String, i64)>, StateStoreError>;

    /// List recordings the progress reporter still has work for: stopped,
    /// neither cancelled nor not found, with a cloud id, and not yet fully
    /// reported (the progress report or the expected-trace-count PUT is still
    /// outstanding).
    ///
    /// Server-side filtered so fully-settled recordings drop out of the
    /// reporter's periodic sweep instead of being scanned (and their traces
    /// re-fetched) forever. Returned in `created_at` order.
    async fn recordings_pending_progress(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// List recordings the reaper can reclaim *now*: either cancelled with the
    /// backend cancel notified, or stopped + stop-notified + progress-reported
    /// with every declared trace uploaded (expected count met, none non-
    /// `uploaded`). The per-trace "all uploaded" test is folded into the query
    /// so the reaper neither walks every recording nor re-fetches the traces of
    /// a recording stuck on a permanently-failed upload on every 60 s sweep.
    /// Returned in `created_at` order.
    async fn recordings_pending_reclaim(&self) -> Result<Vec<RecordingRow>, StateStoreError>;

    /// Stamp `completion_reported_at = now` on the given traces after the
    /// status coordinator's batch PUT carrying their `UPLOAD_COMPLETE` was
    /// acknowledged by the backend. Idempotent: already-stamped traces keep
    /// their original timestamp.
    async fn mark_traces_completion_reported(
        &self,
        trace_ids: &[String],
    ) -> Result<(), StateStoreError>;

    /// Claim uploaded traces whose completion was never acknowledged
    /// (`completion_reported_at IS NULL`) so the status coordinator's
    /// reconcile pass can re-send them. Only traces untouched for
    /// `older_than_secs` are eligible (a freshly-queued completion stamps
    /// within the flush deadline), and each claim increments
    /// `completion_report_attempts`; traces at
    /// [`MAX_COMPLETION_REPORT_ATTEMPTS`] are never claimed again — at that
    /// point the reclaim gate opens instead.
    async fn claim_unreported_completions(
        &self,
        older_than_secs: i64,
        limit: i64,
    ) -> Result<Vec<TraceRecord>, StateStoreError>;

    /// Atomically transition `progress_reported` for `recording_id`.
    ///
    /// `expected` is the status the caller observed before the request — if
    /// the row no longer matches (e.g. another tick already advanced it) the
    /// update is a no-op and the current row is returned. Returns `None` when
    /// the recording is not present.
    async fn set_progress_report_status(
        &self,
        recording_index: i64,
        expected: ProgressReportStatus,
        next: ProgressReportStatus,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Stamp the recording's `expected_trace_count` once the producer-side
    /// trace set is known to be final. Idempotent: the value is only written
    /// when currently NULL so two reporters cannot race each other into
    /// inconsistent state.
    async fn set_expected_trace_count(
        &self,
        recording_index: i64,
        expected_trace_count: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Stamp the recording's `expected_trace_count_reported` to `count` once
    /// the backend has acknowledged the `expected-trace-count` PUT. Stored as
    /// a non-zero integer so the reporter can use a single column to mean
    /// both "reported" (non-zero) and "what we told the backend".
    async fn mark_expected_trace_count_reported(
        &self,
        recording_index: i64,
        count: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError>;

    /// Re-arm pipeline rows that were mid-flight when the daemon last
    /// stopped. Mirrors `reset_retrying_to_written` in
    /// `state_store_sqlite.py`. Called on startup so a SIGKILL or panic does
    /// not leave traces wedged in transient `registering` / `uploading`
    /// states the coordinators no longer scan.
    ///
    /// Returns the number of trace rows rewritten.
    async fn reset_stale_pipeline_states(&self) -> Result<u64, StateStoreError>;

    /// Mark trace rows whose writer-side state is stale (`writing` /
    /// `initializing` / `pending_metadata`) and whose `last_updated` is older
    /// than `stale_threshold_secs` as `failed`.
    ///
    /// On startup these rows belong to a previous daemon process — by
    /// definition no current actor is touching them — and leaving them in a
    /// transient state would forever block their parent recording from
    /// reaching the "all traces written" gate the progress reporter waits on.
    /// The age threshold is a defence against accidentally clobbering a row
    /// that the current daemon has just begun writing (the row's
    /// `last_updated` is touched on creation, so a fresh row will not be
    /// caught by the sweep).
    ///
    /// Returns the number of trace rows rewritten.
    async fn mark_stale_writing_traces_failed(
        &self,
        stale_threshold_secs: i64,
    ) -> Result<u64, StateStoreError>;

    /// Atomically mark a recording as cancelled and burn every non-terminal
    /// trace it owns to terminal states the cloud coordinators ignore
    /// (`write_status = failed`, `upload_status = failed`,
    /// `registration_status = failed` if not already `registered`).
    ///
    /// A cancel is a recording stop that discards data, so it also sets the
    /// stop timestamp just like
    /// [`mark_recording_stopped`](Self::mark_recording_stopped).
    ///
    /// Idempotent: re-cancelling a recording that already has a `cancelled_at`
    /// leaves both timestamps untouched. Returns the recording row after the
    /// update and the number of write-phase trace rows transitioned to `failed`
    /// (the later upload/registration burns can touch further rows that this
    /// count does not include).
    async fn cancel_recording(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
    ) -> Result<(RecordingRow, u64), StateStoreError>;

    /// Record that the backend answered 404 for this recording: stamp
    /// `backend_not_found_at` and fail every trace upload that has not
    /// finished, tagged `recording_not_pending`.
    ///
    /// Unlike [`cancel_recording`](Self::cancel_recording) this keeps the
    /// files: `cancelled_at` stays unset and the failed uploads fail the
    /// reaper's all-uploaded gate. Idempotent. Returns the number of traces
    /// whose upload was failed.
    async fn mark_recording_not_found(&self, recording_index: i64) -> Result<u64, StateStoreError>;

    /// Send an uploading trace back to registration with no uploads and count
    /// the restart in `upload_restarts`. Returns whether the trace was
    /// restarted.
    async fn restart_trace_uploads(&self, trace_id: &str) -> Result<bool, StateStoreError>;

    /// Delete a recording and all of its trace rows in a single transaction.
    ///
    /// Called by the recording reaper once a recording is fully settled (every
    /// trace uploaded and the backend notified), after its on-disk artefacts
    /// have been removed. Returns the number of trace rows deleted.
    async fn delete_recording_cascade(&self, recording_index: i64) -> Result<u64, StateStoreError>;
}

/// Optional fields to update on a trace row.
///
/// Fields left as `None` are not written. Use `Default::default()` and set
/// only the fields the caller intends to change.
#[derive(Debug, Clone, Default)]
pub struct TraceUpdate {
    /// New write lifecycle state.
    pub write_status: Option<TraceWriteStatus>,
    /// New registration lifecycle state.
    pub registration_status: Option<TraceRegistrationStatus>,
    /// New upload lifecycle state.
    pub upload_status: Option<TraceUploadStatus>,
    /// On-disk artefact path.
    pub path: Option<String>,
    /// Bytes written so far.
    pub bytes_written: Option<i64>,
    /// Final byte total (set on finalise).
    pub total_bytes: Option<i64>,
    /// Bytes uploaded so far.
    pub bytes_uploaded: Option<i64>,
    /// JSON-encoded `{filepath: session_uri}` map persisted by the
    /// registration coordinator.
    pub upload_session_uris: Option<String>,
    /// Set the latest error code (use `Some(None)` to clear, `None` to leave
    /// untouched).
    pub error_code: Option<Option<TraceErrorCode>>,
    /// Set the latest error message (use `Some(None)` to clear, `None` to
    /// leave untouched).
    pub error_message: Option<Option<String>>,
}

impl TraceUpdate {
    /// True when every field is unset and no SQL write is needed.
    fn is_empty(&self) -> bool {
        self.write_status.is_none()
            && self.registration_status.is_none()
            && self.upload_status.is_none()
            && self.path.is_none()
            && self.bytes_written.is_none()
            && self.total_bytes.is_none()
            && self.bytes_uploaded.is_none()
            && self.upload_session_uris.is_none()
            && self.error_code.is_none()
            && self.error_message.is_none()
    }
}

/// Row-creation fields for a trace, carried on the *first* coalesced write so
/// the batcher can insert the row instead of the actor blocking on a
/// synchronous `create_trace`. A trace is created the moment its actor spawns —
/// which can happen at any point in a recording (a sensor that starts logging
/// midway), not only at the boundary — so this rides every actor's first write.
#[derive(Debug, Clone)]
pub struct TraceCreate {
    /// Parent recording's local index.
    pub recording_index: i64,
    /// Wire data-type label.
    pub data_type: Option<String>,
    /// Per-stream sensor label (persisted to `data_type_name`).
    pub data_type_name: Option<String>,
}

/// One coalesced set of actor-owned column updates for a single trace — the
/// unit the [`crate::state::trace_event_database_writer::TraceEventDatabaseWriter`] batcher flushes.
///
/// The per-trace actor owns the write-phase columns (`write_status`, the
/// on-disk byte counter, `total_bytes`, the write-phase error). The uploader's
/// rolling `bytes_uploaded` checkpoint is also coalesced here — it is the one
/// cloud-owned column that is hot (one write every few parts or chunks per
/// concurrent upload), purely advisory (resume correctness comes from the
/// server's 308 offset or the saved part ETags, not this row), and
/// last-writer-wins, so it fits the
/// write-behind exactly. The remaining cloud columns (`upload_status`,
/// `registration_status`, `upload_session_uris`, the `trace_uploads` rows,
/// `path`) stay on the synchronous write path: they gate reads (e.g.
/// `traces_ready_for_upload`) and must be ordered against the bus
/// events the coordinators publish, so deferring them would reintroduce
/// read-after-write races. `None` fields are left untouched
/// (`COALESCE`-preserved). `create` is set only on the trace's first write and
/// triggers an idempotent row insert.
#[derive(Debug, Clone, Default)]
pub struct CoalescedTraceWrite {
    /// Target trace row.
    pub trace_id: String,
    /// Row-creation fields, present only on the trace's first coalesced write.
    pub create: Option<TraceCreate>,
    /// New write-lifecycle state, if it changed.
    pub write_status: Option<TraceWriteStatus>,
    /// Latest absolute on-disk byte count.
    pub bytes_written: Option<i64>,
    /// Final byte total (set on finalise).
    pub total_bytes: Option<i64>,
    /// Latest rolling upload offset (advisory progress checkpoint).
    pub bytes_uploaded: Option<i64>,
    /// Write-phase error code.
    pub error_code: Option<TraceErrorCode>,
    /// Write-phase error message.
    pub error_message: Option<String>,
}

impl CoalescedTraceWrite {
    /// True when a write-phase column changed and the guarded write-phase
    /// UPDATE must run. A create-only write (and an upload-progress-only write)
    /// skips it; `bytes_uploaded` is applied by its own statement because it
    /// updates legitimately *after* the row has reached the terminal
    /// `written` state, which the write-phase guard forbids.
    fn has_write_column_update(&self) -> bool {
        self.write_status.is_some()
            || self.bytes_written.is_some()
            || self.total_bytes.is_some()
            || self.error_code.is_some()
            || self.error_message.is_some()
    }
}

/// SQLite-backed [`StateStore`].
///
/// Writers serialise on a dedicated single-connection [`write_pool`], so the
/// daemon needs no app-level write mutex: only one connection ever writes, so
/// WAL never returns `SQLITE_BUSY` between the daemon's own writers and nothing
/// is held across a transaction's `.await`s. The earlier `Arc<Mutex<()>>`
/// guard (mirroring `state_store_sqlite.py`'s `asyncio.Semaphore(1)`) was held
/// across `begin..commit` and dominated the DB-layer profile (~96% of time was
/// spent waiting on it under load); letting the single write connection
/// serialise writers removes that wait entirely.
///
/// Reads run on a separate multi-connection [`read_pool`] so they never queue
/// behind the writer — under WAL a reader observes a consistent snapshot while
/// the writer commits.
///
/// [`write_pool`]: SqliteStateStore::write_pool
/// [`read_pool`]: SqliteStateStore::read_pool
#[derive(Clone)]
pub struct SqliteStateStore {
    read_pool: SqlitePool,
    write_pool: SqlitePool,
    daemon_id: Arc<str>,
}

impl SqliteStateStore {
    /// Open the SQLite database at `db_path`, creating it (and the parent
    /// directory) if missing, applying WAL pragmas, and running pending
    /// migrations.
    pub async fn open(db_path: &Path) -> Result<Self, StateStoreError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|source| StateStoreError::Io {
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }

        let options = SqliteConnectOptions::new()
            .filename(db_path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(std::time::Duration::from_millis(BUSY_TIMEOUT_MS as u64))
            // sqlx prints every statement at INFO by default; quiet that down so
            // the daemon's tracing output isn't drowned out by the same SQL on
            // every trace write.
            .log_statements(tracing::log::LevelFilter::Debug);

        // Single writer: serialises commits without an app-level mutex and makes
        // SQLITE_BUSY between the daemon's own writers impossible.
        let write_pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options.clone())
            .await?;
        // Migrations are writes, so they run on the write connection.
        MIGRATOR.run(&write_pool).await?;

        // Reads run concurrently on their own pool so they never wait behind the
        // writer. Opened after the migrations: a connection that loaded the
        // schema before them decodes `SELECT *` rows with the old column list
        // (see `upgrade_splits_nanosecond_rows_into_microseconds_and_publish_times`).
        let read_pool = SqlitePoolOptions::new()
            .max_connections(READ_POOL_CONNECTIONS)
            .connect_with(options)
            .await?;

        let daemon_id: String =
            sqlx::query_scalar("SELECT daemon_id FROM daemon_identity WHERE id = 1")
                .fetch_one(&write_pool)
                .await?;

        Ok(SqliteStateStore {
            read_pool,
            write_pool,
            daemon_id: daemon_id.into(),
        })
    }

    pub fn daemon_id(&self) -> &str {
        &self.daemon_id
    }

    /// Borrow the read pool, e.g. for diagnostics in tests.
    #[allow(dead_code)]
    pub fn pool(&self) -> &SqlitePool {
        &self.read_pool
    }

    /// Borrow the write pool. Test-only: production code reaches the write
    /// connection exclusively through the typed write methods.
    #[cfg(test)]
    pub(crate) fn write_pool(&self) -> &SqlitePool {
        &self.write_pool
    }

    /// Close both pools, draining outstanding connections.
    pub async fn close(self) {
        self.write_pool.close().await;
        self.read_pool.close().await;
    }

    /// Apply a batch of coalesced per-trace writes in a single transaction.
    ///
    /// The [`crate::state::trace_event_database_writer::TraceEventDatabaseWriter`] batcher coalesces many
    /// actors' per-frame progress / status / finalise updates (last-writer-wins
    /// per trace) and flushes them together here, so the per-transaction
    /// (begin/commit) cost is amortised across the whole batch instead of paid
    /// per row. Each SET clause is a fixed `COALESCE(?, col)`
    /// form (only supplied columns change; statement stays prepared-cache
    /// friendly) and there is no read-back `SELECT`.
    ///
    /// The write-phase `WHERE` guard keys off the *target* lifecycle state so a
    /// flush is monotonic w.r.t. terminal states — a late coalesced progress
    /// write can never resurrect a row a concurrent
    /// [`StateStore::cancel_recording`] already burned to `failed`, nor
    /// un-finish a `written` row. That invariant is what lets the batcher run
    /// without tight coordination with the cancel path. The three guard
    /// variants are fixed `const` statements (not `format!`-ed per row) so they
    /// stay friendly to sqlx's prepared-statement cache.
    pub async fn apply_trace_writes(
        &self,
        writes: &[CoalescedTraceWrite],
    ) -> Result<(), StateStoreError> {
        // The write-phase UPDATE, one fixed statement per terminal guard so
        // sqlx's prepared-statement cache sees the same SQL every flush. Bind
        // order is identical across the three: ?1 write_status, ?2
        // bytes_written, ?3 total_bytes, ?4 error_code, ?5 error_message, ?6
        // last_updated, ?7 trace_id; only the trailing guard differs.
        //
        // Finalise: apply unless cancel already burned the row.
        const SQL_WRITE_FINALISE: &str = "UPDATE traces SET \
             write_status = COALESCE(?1, write_status), \
             bytes_written = COALESCE(?2, bytes_written), \
             total_bytes = COALESCE(?3, total_bytes), \
             error_code = COALESCE(?4, error_code), \
             error_message = COALESCE(?5, error_message), \
             last_updated = ?6 \
           WHERE trace_id = ?7 AND write_status != 'failed'";
        // Fail: apply unless the trace already finished writing.
        const SQL_WRITE_FAIL: &str = "UPDATE traces SET \
             write_status = COALESCE(?1, write_status), \
             bytes_written = COALESCE(?2, bytes_written), \
             total_bytes = COALESCE(?3, total_bytes), \
             error_code = COALESCE(?4, error_code), \
             error_message = COALESCE(?5, error_message), \
             last_updated = ?6 \
           WHERE trace_id = ?7 AND write_status != 'written'";
        // Progress / Writing / byte-only: live (non-terminal) rows only.
        const SQL_WRITE_PROGRESS: &str = "UPDATE traces SET \
             write_status = COALESCE(?1, write_status), \
             bytes_written = COALESCE(?2, bytes_written), \
             total_bytes = COALESCE(?3, total_bytes), \
             error_code = COALESCE(?4, error_code), \
             error_message = COALESCE(?5, error_message), \
             last_updated = ?6 \
           WHERE trace_id = ?7 AND write_status NOT IN ('written', 'failed')";
        // The advisory upload checkpoint. Updates while the upload is live;
        // skipped once it has settled (`uploaded`/`failed`) so a late flush
        // can't touch a terminal row. Bind order: ?1 bytes_uploaded,
        // ?2 last_updated, ?3 trace_id.
        const SQL_UPLOAD_PROGRESS: &str = "UPDATE traces SET \
             bytes_uploaded = ?1, last_updated = ?2 \
           WHERE trace_id = ?3 AND upload_status NOT IN ('uploaded', 'failed')";

        if writes.is_empty() {
            return Ok(());
        }
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        for write in writes {
            // First write for a trace carries its create fields: insert the row
            // (idempotent) before applying any column update. This folds the
            // per-actor `create_trace` into the batch, so the boundary's spawn
            // burst becomes one batched transaction instead of N.
            if let Some(create) = &write.create {
                sqlx::query(
                    "INSERT INTO traces (trace_id, recording_index, write_status, \
                                         data_type, data_type_name, created_at, last_updated) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6) \
                     ON CONFLICT(trace_id) DO NOTHING",
                )
                .bind(&write.trace_id)
                .bind(create.recording_index)
                .bind(TraceWriteStatus::Initializing.as_str())
                .bind(create.data_type.as_deref())
                .bind(create.data_type_name.as_deref())
                .bind(now)
                .execute(&mut *tx)
                .await?;
            }

            if write.has_write_column_update() {
                let sql = match write.write_status {
                    Some(TraceWriteStatus::Written) => SQL_WRITE_FINALISE,
                    Some(TraceWriteStatus::Failed) => SQL_WRITE_FAIL,
                    _ => SQL_WRITE_PROGRESS,
                };
                sqlx::query(sql)
                    .bind(write.write_status.as_ref().map(|status| status.as_str()))
                    .bind(write.bytes_written)
                    .bind(write.total_bytes)
                    .bind(write.error_code.as_ref().map(|code| code.as_str()))
                    .bind(write.error_message.as_deref())
                    .bind(now)
                    .bind(&write.trace_id)
                    .execute(&mut *tx)
                    .await?;
            }

            if let Some(bytes_uploaded) = write.bytes_uploaded {
                sqlx::query(SQL_UPLOAD_PROGRESS)
                    .bind(bytes_uploaded)
                    .bind(now)
                    .bind(&write.trace_id)
                    .execute(&mut *tx)
                    .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    /// Fetch a recording row by its local index inside an open connection.
    async fn fetch_recording_locked(
        conn: &mut SqliteConnection,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, sqlx::Error> {
        let row = sqlx::query("SELECT * FROM recordings WHERE recording_index = ?1")
            .bind(recording_index)
            .fetch_optional(&mut *conn)
            .await?;
        match row {
            Some(row) => Ok(Some(RecordingRow::from_row(&row)?)),
            None => Ok(None),
        }
    }
}

/// `StateStore` for [`SqliteStateStore`] — see the struct for the read/write
/// connection-pool split. The per-frame hot path never calls these methods
/// directly: actor updates funnel through the coalescing write-behind batcher
/// ([`crate::state::trace_event_database_writer::TraceEventDatabaseWriter`]) and
/// are applied here as one batched transaction.
/// Encode stop tags as JSON, or `None` when empty so the stored tags stay.
fn stop_tags_json(tags: &[String]) -> Result<Option<String>, StateStoreError> {
    if tags.is_empty() {
        return Ok(None);
    }
    serde_json::to_string(tags)
        .map(Some)
        .map_err(|error| sqlx::Error::Encode(Box::new(error)).into())
}

/// Tables that hold a trace's uploads, keyed by `trace_id`.
const TRACE_UPLOAD_TABLES: [&str; 2] = ["trace_upload_parts", "trace_uploads"];

/// Delete a trace's uploads and their uploaded parts.
async fn delete_trace_uploads(
    connection: &mut SqliteConnection,
    trace_id: &str,
) -> Result<(), sqlx::Error> {
    for table in TRACE_UPLOAD_TABLES {
        sqlx::query(&format!("DELETE FROM {table} WHERE trace_id = ?1"))
            .bind(trace_id)
            .execute(&mut *connection)
            .await?;
    }
    Ok(())
}

/// The two tables of rows the server confirms.
#[derive(Clone, Copy)]
enum Table {
    Robots,
    Datasets,
}

impl Table {
    fn name(self) -> &'static str {
        match self {
            Table::Robots => "robots",
            Table::Datasets => "datasets",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Table::Robots => "robot_index",
            Table::Datasets => "dataset_index",
        }
    }
}

/// Rows of `table` that are `pending` (`?1`) and due at `?2`.
fn rows_to_resolve_sql(table: Table) -> String {
    format!(
        "SELECT * FROM {table} \
          WHERE status = ?1 AND (next_attempt_at IS NULL OR next_attempt_at <= ?2) \
       ORDER BY {key}",
        table = table.name(),
        key = table.key(),
    )
}

impl SqliteStateStore {
    async fn next_attempt_at(
        &self,
        table: Table,
        now: NaiveDateTime,
    ) -> Result<Option<NaiveDateTime>, StateStoreError> {
        let next = sqlx::query_scalar(&format!(
            "SELECT MIN(COALESCE(next_attempt_at, ?1)) FROM {} WHERE status = ?2",
            table.name()
        ))
        .bind(now)
        .bind(ResolutionStatus::Pending.as_str())
        .fetch_one(&self.read_pool)
        .await?;
        Ok(next)
    }

    async fn hold(
        &self,
        table: Table,
        index: i64,
        reason: Option<ResolutionReason>,
        until: NaiveDateTime,
    ) -> Result<(), StateStoreError> {
        sqlx::query(&format!(
            "UPDATE {} SET next_attempt_at = ?2, reason = COALESCE(?3, reason) \
              WHERE {} = ?1 AND status = ?4",
            table.name(),
            table.key()
        ))
        .bind(index)
        .bind(until)
        .bind(reason.map(ResolutionReason::as_str))
        .bind(ResolutionStatus::Pending.as_str())
        .execute(&self.write_pool)
        .await?;
        Ok(())
    }

    async fn fail(
        &self,
        table: Table,
        index: i64,
        reason: ResolutionReason,
    ) -> Result<(), StateStoreError> {
        sqlx::query(&format!(
            "UPDATE {} SET status = ?2, reason = ?3, next_attempt_at = NULL \
              WHERE {} = ?1 AND status = ?4",
            table.name(),
            table.key()
        ))
        .bind(index)
        .bind(ResolutionStatus::Failed.as_str())
        .bind(reason.as_str())
        .bind(ResolutionStatus::Pending.as_str())
        .execute(&self.write_pool)
        .await?;
        Ok(())
    }
}

#[async_trait]
impl StateStore for SqliteStateStore {
    async fn create_recording(
        &self,
        new: NewRecording<'_>,
    ) -> Result<RecordingRow, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        let result = sqlx::query(
            "INSERT INTO recordings ( \
                 robot_id, robot_instance, dataset_id, \
                 start_timestamp_us, start_publish_timestamp_ns, \
                 created_at, last_updated, robot_index, dataset_index, \
                 import_session_id, item_key, import_org_id \
             ) VALUES (?1, ?2, ?3, COALESCE(?4, ?5 / ?7), ?5, ?6, ?6, ?8, ?9, ?10, ?11, ?12)",
        )
        .bind(new.robot_id)
        .bind(new.robot_instance)
        .bind(new.dataset_id)
        .bind(new.start.timestamp_us)
        .bind(new.start.publish_timestamp_ns)
        .bind(now)
        .bind(NANOSECONDS_PER_MICROSECOND)
        .bind(new.robot_index)
        .bind(new.dataset_index)
        .bind(new.import_session_id)
        .bind(new.item_key)
        .bind(new.import_org_id)
        .execute(&mut *tx)
        .await?;

        let recording_index = result.last_insert_rowid();
        // A recording uses its robot and dataset rows: the reaper keeps rows
        // that were used recently.
        if let Some(robot_index) = new.robot_index {
            sqlx::query("UPDATE robots SET last_used_at = ?2 WHERE robot_index = ?1")
                .bind(robot_index)
                .bind(now)
                .execute(&mut *tx)
                .await?;
        }
        if let Some(dataset_index) = new.dataset_index {
            sqlx::query("UPDATE datasets SET last_used_at = ?2 WHERE dataset_index = ?1")
                .bind(dataset_index)
                .bind(now)
                .execute(&mut *tx)
                .await?;
        }
        let row = Self::fetch_recording_locked(&mut tx, recording_index)
            .await?
            .ok_or_else(|| sqlx::Error::RowNotFound)?;
        tx.commit().await?;
        Ok(row)
    }

    async fn get_recording(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let row = sqlx::query("SELECT * FROM recordings WHERE recording_index = ?1")
            .bind(recording_index)
            .fetch_optional(&self.read_pool)
            .await?;
        Ok(match row {
            Some(row) => Some(RecordingRow::from_row(&row)?),
            None => None,
        })
    }

    async fn connect_robot(&self, spec: &RobotSpec) -> Result<ConnectedRobot, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        let existing: Option<(i64, Option<String>)> = sqlx::query_as(
            "SELECT robot_index, package_path FROM robots \
              WHERE org_id = ?1 AND name = ?2 AND shared = ?3 AND instance = ?4",
        )
        .bind(&spec.org_id)
        .bind(&spec.name)
        .bind(spec.shared)
        .bind(spec.instance)
        .fetch_optional(&mut *tx)
        .await?;
        let connected = match existing {
            Some((robot_index, saved_package)) => {
                sqlx::query(
                    "UPDATE robots \
                        SET status = ?2, reason = NULL, next_attempt_at = NULL, \
                            overwrite_urdf = CASE WHEN ?4 IS NULL THEN overwrite_urdf ELSE ?3 END, \
                            package_path = COALESCE(?4, package_path), \
                            last_used_at = ?5 \
                      WHERE robot_index = ?1",
                )
                .bind(robot_index)
                .bind(ResolutionStatus::Pending.as_str())
                .bind(spec.overwrite_urdf)
                .bind(spec.package_path.as_deref())
                .bind(now)
                .execute(&mut *tx)
                .await?;
                let replaced_package = saved_package
                    .filter(|saved| spec.package_path.as_ref().is_some_and(|new| new != saved));
                ConnectedRobot {
                    robot_index,
                    replaced_package,
                }
            }
            None => {
                let result = sqlx::query(
                    "INSERT INTO robots ( \
                         org_id, name, shared, instance, overwrite_urdf, package_path, \
                         status, last_used_at, created_at \
                     ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?8)",
                )
                .bind(&spec.org_id)
                .bind(&spec.name)
                .bind(spec.shared)
                .bind(spec.instance)
                .bind(spec.overwrite_urdf)
                .bind(spec.package_path.as_deref())
                .bind(ResolutionStatus::Pending.as_str())
                .bind(now)
                .execute(&mut *tx)
                .await?;
                ConnectedRobot {
                    robot_index: result.last_insert_rowid(),
                    replaced_package: None,
                }
            }
        };
        tx.commit().await?;
        Ok(connected)
    }

    async fn select_dataset(&self, spec: &DatasetSpec) -> Result<i64, StateStoreError> {
        let tags = serde_json::to_string(&spec.tags)
            .map_err(|error| sqlx::Error::Encode(Box::new(error)))?;
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        let existing: Option<i64> = sqlx::query_scalar(
            "SELECT dataset_index FROM datasets WHERE org_id = ?1 AND name = ?2 AND shared = ?3",
        )
        .bind(&spec.org_id)
        .bind(&spec.name)
        .bind(spec.shared)
        .fetch_optional(&mut *tx)
        .await?;
        let dataset_index = match existing {
            Some(dataset_index) => {
                sqlx::query(
                    "UPDATE datasets \
                        SET status = ?2, reason = NULL, next_attempt_at = NULL, \
                            description = COALESCE(?3, description), \
                            tags = CASE WHEN ?4 = '[]' THEN tags ELSE ?4 END, last_used_at = ?5 \
                      WHERE dataset_index = ?1",
                )
                .bind(dataset_index)
                .bind(ResolutionStatus::Pending.as_str())
                .bind(spec.description.as_deref())
                .bind(&tags)
                .bind(now)
                .execute(&mut *tx)
                .await?;
                dataset_index
            }
            None => sqlx::query(
                "INSERT INTO datasets ( \
                     org_id, name, shared, description, tags, status, last_used_at, created_at \
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
            )
            .bind(&spec.org_id)
            .bind(&spec.name)
            .bind(spec.shared)
            .bind(spec.description.as_deref())
            .bind(&tags)
            .bind(ResolutionStatus::Pending.as_str())
            .bind(now)
            .execute(&mut *tx)
            .await?
            .last_insert_rowid(),
        };
        tx.commit().await?;
        Ok(dataset_index)
    }

    async fn get_robot(&self, robot_index: i64) -> Result<Option<RobotRow>, StateStoreError> {
        let row = sqlx::query("SELECT * FROM robots WHERE robot_index = ?1")
            .bind(robot_index)
            .fetch_optional(&self.read_pool)
            .await?;
        Ok(row.as_ref().map(RobotRow::from_row).transpose()?)
    }

    async fn get_dataset(&self, dataset_index: i64) -> Result<Option<DatasetRow>, StateStoreError> {
        let row = sqlx::query("SELECT * FROM datasets WHERE dataset_index = ?1")
            .bind(dataset_index)
            .fetch_optional(&self.read_pool)
            .await?;
        Ok(row.as_ref().map(DatasetRow::from_row).transpose()?)
    }

    async fn robots_to_resolve(
        &self,
        now: NaiveDateTime,
    ) -> Result<Vec<RobotRow>, StateStoreError> {
        let rows = sqlx::query(&rows_to_resolve_sql(Table::Robots))
            .bind(ResolutionStatus::Pending.as_str())
            .bind(now)
            .fetch_all(&self.read_pool)
            .await?;
        rows.iter()
            .map(RobotRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn datasets_to_resolve(
        &self,
        now: NaiveDateTime,
    ) -> Result<Vec<DatasetRow>, StateStoreError> {
        let rows = sqlx::query(&rows_to_resolve_sql(Table::Datasets))
            .bind(ResolutionStatus::Pending.as_str())
            .bind(now)
            .fetch_all(&self.read_pool)
            .await?;
        rows.iter()
            .map(DatasetRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn next_robot_attempt_at(
        &self,
        now: NaiveDateTime,
    ) -> Result<Option<NaiveDateTime>, StateStoreError> {
        self.next_attempt_at(Table::Robots, now).await
    }

    async fn next_dataset_attempt_at(
        &self,
        now: NaiveDateTime,
    ) -> Result<Option<NaiveDateTime>, StateStoreError> {
        self.next_attempt_at(Table::Datasets, now).await
    }

    async fn resolve_robot(
        &self,
        robot_index: i64,
        cloud_robot_id: &str,
        package: Option<&str>,
    ) -> Result<bool, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let done = sqlx::query(
            "UPDATE robots \
                SET cloud_robot_id = ?2, status = ?3, reason = NULL, next_attempt_at = NULL, \
                    package_path = NULL \
              WHERE robot_index = ?1 AND status = ?4 AND package_path IS ?5",
        )
        .bind(robot_index)
        .bind(cloud_robot_id)
        .bind(ResolutionStatus::Done.as_str())
        .bind(ResolutionStatus::Pending.as_str())
        .bind(package)
        .execute(&mut *tx)
        .await?
        .rows_affected()
            > 0;
        if !done {
            // A new package was saved meanwhile: keep the id, send it next.
            sqlx::query(
                "UPDATE robots SET cloud_robot_id = ?2, next_attempt_at = NULL \
                  WHERE robot_index = ?1 AND status = ?3",
            )
            .bind(robot_index)
            .bind(cloud_robot_id)
            .bind(ResolutionStatus::Pending.as_str())
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(done)
    }

    async fn resolve_dataset(
        &self,
        dataset_index: i64,
        cloud_dataset_id: &str,
    ) -> Result<(), StateStoreError> {
        sqlx::query(
            "UPDATE datasets \
                SET cloud_dataset_id = ?2, status = ?3, reason = NULL, next_attempt_at = NULL \
              WHERE dataset_index = ?1 AND status = ?4",
        )
        .bind(dataset_index)
        .bind(cloud_dataset_id)
        .bind(ResolutionStatus::Done.as_str())
        .bind(ResolutionStatus::Pending.as_str())
        .execute(&self.write_pool)
        .await?;
        Ok(())
    }

    async fn hold_robot(
        &self,
        robot_index: i64,
        reason: Option<ResolutionReason>,
        until: NaiveDateTime,
    ) -> Result<(), StateStoreError> {
        self.hold(Table::Robots, robot_index, reason, until).await
    }

    async fn hold_dataset(
        &self,
        dataset_index: i64,
        reason: Option<ResolutionReason>,
        until: NaiveDateTime,
    ) -> Result<(), StateStoreError> {
        self.hold(Table::Datasets, dataset_index, reason, until)
            .await
    }

    async fn fail_robot(
        &self,
        robot_index: i64,
        reason: ResolutionReason,
    ) -> Result<(), StateStoreError> {
        self.fail(Table::Robots, robot_index, reason).await
    }

    async fn recording_org_id(
        &self,
        recording_index: i64,
    ) -> Result<Option<String>, StateStoreError> {
        let org: Option<(Option<String>, bool)> = sqlx::query_as(
            "SELECT CASE WHEN rec.import_session_id IS NULL \
                         THEN r.org_id ELSE rec.import_org_id END, \
                    rec.import_session_id IS NOT NULL \
               FROM recordings rec \
          LEFT JOIN robots r ON r.robot_index = rec.robot_index \
              WHERE rec.recording_index = ?1",
        )
        .bind(recording_index)
        .fetch_optional(&self.read_pool)
        .await?;
        match org {
            Some((None, true)) => Err(StateStoreError::ImportWithoutOrg { recording_index }),
            Some((org_id, _)) => Ok(org_id),
            None => Ok(None),
        }
    }

    async fn robot_index_for_cloud_id(
        &self,
        org_id: &str,
        cloud_robot_id: &str,
        instance: i64,
    ) -> Result<Option<i64>, StateStoreError> {
        let index = sqlx::query_scalar(
            "SELECT robot_index FROM robots \
              WHERE cloud_robot_id = ?2 AND instance = ?3 \
                AND (org_id = ?1 OR org_id IS NULL) \
           ORDER BY org_id IS NULL, robot_index DESC \
              LIMIT 1",
        )
        .bind(org_id)
        .bind(cloud_robot_id)
        .bind(instance)
        .fetch_optional(&self.read_pool)
        .await?;
        Ok(index)
    }

    async fn dataset_index_for_cloud_id(
        &self,
        org_id: &str,
        cloud_dataset_id: &str,
    ) -> Result<i64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let existing: Option<i64> = sqlx::query_scalar(
            "SELECT dataset_index FROM datasets \
              WHERE cloud_dataset_id = ?2 AND (org_id = ?1 OR org_id IS NULL) \
           ORDER BY org_id IS NULL, dataset_index DESC \
              LIMIT 1",
        )
        .bind(org_id)
        .bind(cloud_dataset_id)
        .fetch_optional(&mut *tx)
        .await?;
        let dataset_index = match existing {
            Some(dataset_index) => dataset_index,
            None => {
                let now = Utc::now().naive_utc();
                sqlx::query(
                    "INSERT INTO datasets ( \
                         org_id, cloud_dataset_id, status, last_used_at, created_at \
                     ) VALUES (?1, ?2, ?3, ?4, ?4)",
                )
                .bind(org_id)
                .bind(cloud_dataset_id)
                .bind(ResolutionStatus::Done.as_str())
                .bind(now)
                .execute(&mut *tx)
                .await?
                .last_insert_rowid()
            }
        };
        tx.commit().await?;
        Ok(dataset_index)
    }

    async fn status_counts(
        &self,
        failed_retention: Option<std::time::Duration>,
    ) -> Result<StatusCounts, StateStoreError> {
        // Bytes left per recording: a trace's size is only final once it is
        // written, so the bytes written so far stand in until then.
        const BYTES_LEFT: &str = "SELECT recording_index, \
                    SUM(MAX(MAX(total_bytes, bytes_written) - bytes_uploaded, 0)) AS bytes \
               FROM traces \
              WHERE upload_status <> 'uploaded' \
              GROUP BY recording_index";
        let can_upload = format!("r.cancelled_at IS NULL AND NOT {NEVER_UPLOADS}");

        let waiting: (i64, i64) = sqlx::query_as(&format!(
            "SELECT COUNT(*), COALESCE(SUM(unsent.bytes), 0) FROM recordings r \
               LEFT JOIN ({BYTES_LEFT}) AS unsent USING (recording_index) \
              WHERE r.recording_id IS NULL AND {can_upload}"
        ))
        .fetch_one(&self.read_pool)
        .await?;
        let uploading: (i64, i64) = sqlx::query_as(&format!(
            "SELECT COUNT(*), COALESCE(SUM(unsent.bytes), 0) FROM recordings r \
               JOIN ({BYTES_LEFT}) AS unsent USING (recording_index) \
              WHERE r.recording_id IS NOT NULL AND {can_upload}"
        ))
        .fetch_one(&self.read_pool)
        .await?;
        // Every robot and dataset row held back with a reason, with the
        // recordings not yet registered that wait on it: none, for a row
        // connected or selected but not recorded with yet. A reason about the
        // account (?1, ?2) is the same for every robot and dataset, so it is
        // not split by name; not being able to record in the org (?2) is split
        // by the org the robot or dataset is in, so the user knows which.
        type Blocked = (String, Option<String>, Option<String>, Option<String>, i64);
        let blocked: Vec<Blocked> = sqlx::query_as(&format!(
            "SELECT reason, kind, name, org, COUNT(DISTINCT recording_index) FROM ( \
                 SELECT rb.reason AS reason, \
                        CASE WHEN rb.reason IN (?1, ?2) THEN NULL ELSE 'robot' END AS kind, \
                        CASE WHEN rb.reason IN (?1, ?2) THEN NULL ELSE rb.name END AS name, \
                        CASE WHEN rb.reason = ?2 THEN rb.org_id END AS org, \
                        r.recording_index \
                   FROM robots rb \
                   LEFT JOIN recordings r ON r.robot_index = rb.robot_index \
                        AND r.recording_id IS NULL AND {can_upload} \
                  WHERE rb.status = 'pending' AND rb.reason IS NOT NULL \
                 UNION ALL \
                 SELECT ds.reason, \
                        CASE WHEN ds.reason IN (?1, ?2) THEN NULL ELSE 'dataset' END, \
                        CASE WHEN ds.reason IN (?1, ?2) THEN NULL ELSE ds.name END, \
                        CASE WHEN ds.reason = ?2 THEN ds.org_id END, \
                        r.recording_index \
                   FROM datasets ds \
                   LEFT JOIN recordings r ON r.dataset_index = ds.dataset_index \
                        AND r.recording_id IS NULL AND {can_upload} \
                  WHERE ds.status = 'pending' AND ds.reason IS NOT NULL \
             ) GROUP BY reason, kind, name, org ORDER BY reason, kind, name, org"
        ))
        .bind(resolution_detail::CREDENTIALS)
        .bind(resolution_detail::NOT_IN_ORG)
        .fetch_all(&self.read_pool)
        .await?;
        // One reason per recording that will never upload, in the order the
        // daemon finds them: its robot, its dataset, then the server or the
        // upload. A robot or dataset row the server refused that no recording
        // uses is reported too, with none.
        // A recording not stamped yet by the reaper counts as failing now. The
        // latest stamp bounds when all of a reason's recordings are deleted.
        let now = Utc::now().naive_utc();
        type Failed = (String, Option<String>, Option<String>, i64, NaiveDateTime);
        let failed: Vec<Failed> = sqlx::query_as(&format!(
            "SELECT reason, kind, name, SUM(counted), MAX(failed_at) FROM ( \
                 SELECT CASE \
                          WHEN r.recording_id IS NULL AND rb.status = 'failed' THEN rb.reason \
                          WHEN r.recording_id IS NULL AND ds.status = 'failed' THEN ds.reason \
                          WHEN r.backend_not_found_at IS NOT NULL THEN ?1 \
                          ELSE ?2 \
                        END AS reason, \
                        CASE \
                          WHEN r.recording_id IS NULL AND rb.status = 'failed' THEN 'robot' \
                          WHEN r.recording_id IS NULL AND ds.status = 'failed' THEN 'dataset' \
                        END AS kind, \
                        CASE \
                          WHEN r.recording_id IS NULL AND rb.status = 'failed' THEN rb.name \
                          WHEN r.recording_id IS NULL AND ds.status = 'failed' THEN ds.name \
                        END AS name, \
                        1 AS counted, COALESCE(r.failed_at, ?3) AS failed_at \
                   FROM recordings r \
                   LEFT JOIN robots rb ON rb.robot_index = r.robot_index \
                   LEFT JOIN datasets ds ON ds.dataset_index = r.dataset_index \
                  WHERE r.cancelled_at IS NULL AND {NEVER_UPLOADS} \
                 UNION ALL \
                 SELECT rb.reason, 'robot', rb.name, 0, ?3 FROM robots rb \
                  WHERE rb.status = 'failed' AND rb.reason IS NOT NULL \
                    AND NOT EXISTS (SELECT 1 FROM recordings r \
                                     WHERE r.robot_index = rb.robot_index \
                                       AND r.cancelled_at IS NULL) \
                 UNION ALL \
                 SELECT ds.reason, 'dataset', ds.name, 0, ?3 FROM datasets ds \
                  WHERE ds.status = 'failed' AND ds.reason IS NOT NULL \
                    AND NOT EXISTS (SELECT 1 FROM recordings r \
                                     WHERE r.dataset_index = ds.dataset_index \
                                       AND r.cancelled_at IS NULL) \
             ) GROUP BY reason, kind, name ORDER BY reason, kind, name"
        ))
        .bind(resolution_detail::NOT_ON_SERVER)
        .bind(resolution_detail::UPLOAD_FAILED)
        .bind(now)
        .fetch_all(&self.read_pool)
        .await?;

        let count = |(recordings, bytes): (i64, i64)| RecordingCount {
            recordings: u64::try_from(recordings).unwrap_or(0),
            bytes: u64::try_from(bytes).unwrap_or(0),
        };
        let reason = |reason: String,
                      kind: Option<String>,
                      name: Option<String>,
                      org_id: Option<String>,
                      recordings: i64,
                      deleted_within_seconds: Option<u64>| ReasonCount {
            reason,
            recordings: u64::try_from(recordings).unwrap_or(0),
            deleted_within_seconds,
            subject: kind
                .as_deref()
                .and_then(SubjectKind::parse)
                .zip(name)
                .map(|(kind, name)| Subject::new(kind, &name)),
            org_id,
            // Looked up when a status query is answered, never stored.
            org_name: None,
        };
        let deleted_within_seconds = |failed_at: NaiveDateTime| {
            let retention = chrono::Duration::from_std(failed_retention?).ok()?;
            let seconds = (failed_at + retention - now).num_seconds();
            Some(u64::try_from(seconds).unwrap_or(0))
        };
        Ok(StatusCounts {
            waiting: count(waiting),
            uploading: count(uploading),
            blocked: limit_reasons(
                blocked
                    .into_iter()
                    .map(|(code, kind, name, org_id, recordings)| {
                        reason(code, kind, name, org_id, recordings, None)
                    })
                    .collect(),
            ),
            failed: limit_reasons(
                failed
                    .into_iter()
                    .map(|(code, kind, name, recordings, failed_at)| {
                        // Only recordings are deleted; a refused row on its
                        // own has nothing to say when.
                        let deleted = if recordings > 0 {
                            deleted_within_seconds(failed_at)
                        } else {
                            None
                        };
                        reason(code, kind, name, None, recordings, deleted)
                    })
                    .collect(),
            ),
        })
    }

    async fn stamp_failed_recordings(&self) -> Result<u64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        sqlx::query(&format!(
            "UPDATE recordings SET failed_at = NULL \
              WHERE recording_index IN ( \
                    SELECT r.recording_index FROM recordings r \
                     WHERE r.failed_at IS NOT NULL AND NOT {NEVER_UPLOADS})"
        ))
        .execute(&mut *tx)
        .await?;
        let result = sqlx::query(&format!(
            "UPDATE recordings SET failed_at = ?1 \
              WHERE recording_index IN ( \
                    SELECT r.recording_index FROM recordings r \
                     WHERE r.failed_at IS NULL AND r.cancelled_at IS NULL \
                       AND {NEVER_UPLOADS})"
        ))
        .bind(Utc::now().naive_utc())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(result.rows_affected())
    }

    async fn recordings_failed_before(
        &self,
        cutoff: NaiveDateTime,
    ) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(&format!(
            "SELECT r.* FROM recordings r \
              WHERE r.failed_at <= ?1 AND r.cancelled_at IS NULL AND {NEVER_UPLOADS} \
           ORDER BY r.failed_at ASC, r.recording_index ASC"
        ))
        .bind(cutoff)
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn mark_robot_used(&self, robot_index: i64) -> Result<(), StateStoreError> {
        sqlx::query("UPDATE robots SET last_used_at = ?2 WHERE robot_index = ?1")
            .bind(robot_index)
            .bind(Utc::now().naive_utc())
            .execute(&self.write_pool)
            .await?;
        Ok(())
    }

    async fn delete_unused_rows(
        &self,
        cutoff: NaiveDateTime,
    ) -> Result<UnusedRows, StateStoreError> {
        const UNUSED_ROBOT: &str = "status IN ('done', 'failed') AND last_used_at <= ?1 \
             AND NOT EXISTS (SELECT 1 FROM recordings r \
                              WHERE r.robot_index = robots.robot_index)";
        let mut tx = self.write_pool.begin().await?;
        let packages: Vec<String> = sqlx::query_scalar(&format!(
            "SELECT package_path FROM robots WHERE package_path IS NOT NULL AND {UNUSED_ROBOT}"
        ))
        .bind(cutoff)
        .fetch_all(&mut *tx)
        .await?;
        let robots = sqlx::query(&format!("DELETE FROM robots WHERE {UNUSED_ROBOT}"))
            .bind(cutoff)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        let datasets = sqlx::query(
            "DELETE FROM datasets WHERE status IN ('done', 'failed') AND last_used_at <= ?1 \
               AND NOT EXISTS (SELECT 1 FROM recordings r \
                                WHERE r.dataset_index = datasets.dataset_index)",
        )
        .bind(cutoff)
        .execute(&mut *tx)
        .await?
        .rows_affected();
        tx.commit().await?;
        Ok(UnusedRows {
            robots,
            datasets,
            packages,
        })
    }

    async fn robot_package_paths(&self) -> Result<Vec<String>, StateStoreError> {
        let paths =
            sqlx::query_scalar("SELECT package_path FROM robots WHERE package_path IS NOT NULL")
                .fetch_all(&self.read_pool)
                .await?;
        Ok(paths)
    }

    async fn recordings_for_start_resweep(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT r.* FROM recordings r \
              WHERE r.recording_id IS NULL AND r.backend_start_notified_at IS NULL \
                AND (r.cancelled_at IS NOT NULL \
                     OR (r.start_sent_at IS NULL \
                         AND (r.import_session_id IS NOT NULL \
                              OR ((r.robot_index IS NULL \
                                   OR EXISTS (SELECT 1 FROM robots rb \
                                               WHERE rb.robot_index = r.robot_index \
                                                 AND rb.status = 'done')) \
                                  AND (r.dataset_index IS NULL \
                                       OR EXISTS (SELECT 1 FROM datasets d \
                                                   WHERE d.dataset_index = r.dataset_index \
                                                     AND d.status = 'done')))))) \
           ORDER BY r.recording_index ASC",
        )
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn mark_start_sent(&self, recording_index: i64) -> Result<(), StateStoreError> {
        sqlx::query(
            "UPDATE recordings SET start_sent_at = ?2 \
              WHERE recording_index = ?1 AND start_sent_at IS NULL",
        )
        .bind(recording_index)
        .bind(Utc::now().naive_utc())
        .execute(&self.write_pool)
        .await?;
        Ok(())
    }

    async fn fail_dataset(
        &self,
        dataset_index: i64,
        reason: ResolutionReason,
    ) -> Result<(), StateStoreError> {
        self.fail(Table::Datasets, dataset_index, reason).await
    }

    async fn recordings_for_source(
        &self,
        robot_index: i64,
        robot_instance: i64,
    ) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM recordings \
              WHERE robot_index = ?1 AND robot_instance = ?2 \
           ORDER BY recording_index ASC",
        )
        .bind(robot_index)
        .bind(robot_instance)
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn mark_recording_start_notified(
        &self,
        recording_index: i64,
        recording_id: &str,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET recording_id = COALESCE(recording_id, ?1), \
                    backend_start_notified_at = COALESCE(backend_start_notified_at, ?2), \
                    last_updated = ?2 \
              WHERE recording_index = ?3",
        )
        .bind(recording_id)
        .bind(now)
        .bind(recording_index)
        .execute(&mut *tx)
        .await?;
        let row = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(row)
    }

    async fn recording_index_for_cloud_id(
        &self,
        recording_id: &str,
    ) -> Result<Option<i64>, StateStoreError> {
        let recording_index = sqlx::query_scalar::<_, i64>(
            "SELECT recording_index FROM recordings WHERE recording_id = ?1 LIMIT 1",
        )
        .bind(recording_id)
        .fetch_optional(&self.read_pool)
        .await?;
        Ok(recording_index)
    }

    async fn recording_index_for_known_recording(
        &self,
        recording_id: &str,
        robot_index: i64,
        robot_instance: i64,
        start_timestamp_us: i64,
        tolerance_us: u64,
    ) -> Result<Option<i64>, StateStoreError> {
        let recording_index = sqlx::query_scalar::<_, i64>(
            "SELECT recording_index FROM recordings \
              WHERE recording_id = ?1 \
                 OR (recording_id IS NULL \
                     AND robot_index = ?2 AND robot_instance = ?3 \
                     AND ABS(start_timestamp_us - ?4) <= ?5) \
              LIMIT 1",
        )
        .bind(recording_id)
        .bind(robot_index)
        .bind(robot_instance)
        .bind(start_timestamp_us)
        .bind(i64::try_from(tolerance_us).unwrap_or(i64::MAX))
        .fetch_optional(&self.read_pool)
        .await?;
        Ok(recording_index)
    }

    async fn recordings_pending_start_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM recordings \
              WHERE recording_id IS NULL \
                AND backend_start_notified_at IS NULL \
           ORDER BY recording_index ASC",
        )
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn create_trace(
        &self,
        recording_index: i64,
        trace_id: &str,
        data_type: Option<&str>,
        data_type_name: Option<&str>,
    ) -> Result<TraceRecord, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;

        let now = Utc::now().naive_utc();
        sqlx::query(
            "INSERT INTO traces (trace_id, recording_index, write_status, data_type, \
                                 data_type_name, created_at, last_updated) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6) \
             ON CONFLICT(trace_id) DO NOTHING",
        )
        .bind(trace_id)
        .bind(recording_index)
        .bind(TraceWriteStatus::Initializing.as_str())
        .bind(data_type)
        .bind(data_type_name)
        .bind(now)
        .execute(&mut *tx)
        .await?;

        let row = sqlx::query("SELECT * FROM traces WHERE trace_id = ?1")
            .bind(trace_id)
            .fetch_one(&mut *tx)
            .await?;
        let record = TraceRecord::from_row(&row)?;

        tx.commit().await?;
        Ok(record)
    }

    async fn update_trace(
        &self,
        trace_id: &str,
        update: TraceUpdate,
    ) -> Result<(), StateStoreError> {
        if update.is_empty() {
            return Ok(());
        }

        let mut tx = self.write_pool.begin().await?;

        // Build the UPDATE dynamically so we only touch fields the caller set.
        // Always bump `last_updated` so the registration coordinator's
        // age-based claim policy sees fresh timestamps.
        let now = Utc::now().naive_utc();
        let mut assignments: Vec<&'static str> = Vec::new();
        if update.write_status.is_some() {
            assignments.push("write_status = ?");
        }
        if update.registration_status.is_some() {
            assignments.push("registration_status = ?");
        }
        if update.upload_status.is_some() {
            assignments.push("upload_status = ?");
        }
        if update.path.is_some() {
            assignments.push("path = ?");
        }
        if update.bytes_written.is_some() {
            assignments.push("bytes_written = ?");
        }
        if update.total_bytes.is_some() {
            assignments.push("total_bytes = ?");
        }
        if update.bytes_uploaded.is_some() {
            assignments.push("bytes_uploaded = ?");
        }
        if update.upload_session_uris.is_some() {
            assignments.push("upload_session_uris = ?");
        }
        if update.error_code.is_some() {
            assignments.push("error_code = ?");
        }
        if update.error_message.is_some() {
            assignments.push("error_message = ?");
        }
        assignments.push("last_updated = ?");

        let sql = format!(
            "UPDATE traces SET {} WHERE trace_id = ?",
            assignments.join(", ")
        );
        let mut query = sqlx::query(&sql);
        if let Some(status) = update.write_status {
            query = query.bind(status.as_str());
        }
        if let Some(status) = update.registration_status {
            query = query.bind(status.as_str());
        }
        if let Some(status) = update.upload_status {
            query = query.bind(status.as_str());
        }
        if let Some(path) = update.path {
            query = query.bind(path);
        }
        if let Some(bytes) = update.bytes_written {
            query = query.bind(bytes);
        }
        if let Some(bytes) = update.total_bytes {
            query = query.bind(bytes);
        }
        if let Some(bytes) = update.bytes_uploaded {
            query = query.bind(bytes);
        }
        if let Some(uris) = update.upload_session_uris {
            query = query.bind(uris);
        }
        if let Some(code) = update.error_code {
            query = query.bind(code.map(|value| value.as_str().to_string()));
        }
        if let Some(message) = update.error_message {
            query = query.bind(message);
        }
        query = query.bind(now).bind(trace_id);

        // No read-back: a non-matching `trace_id` is a harmless no-op UPDATE
        // (0 rows affected) and no caller distinguishes it from a hit.
        query.execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(())
    }

    async fn get_trace(&self, trace_id: &str) -> Result<Option<TraceRecord>, StateStoreError> {
        let row = sqlx::query("SELECT * FROM traces WHERE trace_id = ?1")
            .bind(trace_id)
            .fetch_optional(&self.read_pool)
            .await?;
        Ok(match row {
            Some(row) => Some(TraceRecord::from_row(&row)?),
            None => None,
        })
    }

    async fn mark_trace_registered(
        &self,
        trace_id: &str,
        uploads: &MultipartUploads,
    ) -> Result<(), StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        delete_trace_uploads(&mut tx, trace_id).await?;
        for (filepath, upload) in uploads {
            let part_size_bytes = i64::try_from(upload.part_size_bytes)
                .map_err(|error| sqlx::Error::Encode(Box::new(error)))?;
            sqlx::query(
                "INSERT INTO trace_uploads \
                     (trace_id, filepath, upload_id, part_size_bytes, active_part_url, \
                      complete_url, completed) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )
            .bind(trace_id)
            .bind(filepath)
            .bind(&upload.upload_id)
            .bind(part_size_bytes)
            .bind(upload.active_part_url.as_deref())
            .bind(&upload.complete_url)
            .bind(upload.completed)
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query(
            "UPDATE traces SET registration_status = ?1, last_updated = ?2 WHERE trace_id = ?3",
        )
        .bind(TraceRegistrationStatus::Registered.as_str())
        .bind(Utc::now().naive_utc())
        .bind(trace_id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn get_trace_uploads(&self, trace_id: &str) -> Result<MultipartUploads, StateStoreError> {
        let rows = sqlx::query("SELECT * FROM trace_uploads WHERE trace_id = ?1")
            .bind(trace_id)
            .fetch_all(&self.read_pool)
            .await?;
        rows.iter()
            .map(MultipartUpload::from_row)
            .collect::<Result<_, _>>()
            .map_err(Into::into)
    }

    async fn get_uploaded_parts(
        &self,
        trace_id: &str,
        filepath: &str,
    ) -> Result<UploadedParts, StateStoreError> {
        let rows = sqlx::query_as::<_, (u32, String)>(
            "SELECT part_number, etag FROM trace_upload_parts \
              WHERE trace_id = ?1 AND filepath = ?2",
        )
        .bind(trace_id)
        .bind(filepath)
        .fetch_all(&self.read_pool)
        .await?;
        Ok(rows.into_iter().collect())
    }

    async fn save_uploaded_part(
        &self,
        trace_id: &str,
        filepath: &str,
        part_number: u32,
        etag: &str,
        next_part_url: Option<&str>,
    ) -> Result<(), StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        sqlx::query(
            "INSERT OR REPLACE INTO trace_upload_parts (trace_id, filepath, part_number, etag) \
             VALUES (?1, ?2, ?3, ?4)",
        )
        .bind(trace_id)
        .bind(filepath)
        .bind(part_number)
        .bind(etag)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "UPDATE trace_uploads SET active_part_url = ?1 WHERE trace_id = ?2 AND filepath = ?3",
        )
        .bind(next_part_url)
        .bind(trace_id)
        .bind(filepath)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn mark_trace_upload_completed(
        &self,
        trace_id: &str,
        filepath: &str,
    ) -> Result<(), StateStoreError> {
        sqlx::query(
            "UPDATE trace_uploads SET completed = 1, active_part_url = NULL \
              WHERE trace_id = ?1 AND filepath = ?2",
        )
        .bind(trace_id)
        .bind(filepath)
        .execute(&self.write_pool)
        .await?;
        Ok(())
    }

    async fn list_traces_for_recording(
        &self,
        recording_index: i64,
    ) -> Result<Vec<TraceRecord>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM traces WHERE recording_index = ?1 ORDER BY created_at ASC, trace_id ASC",
        )
        .bind(recording_index)
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(TraceRecord::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn claim_traces_for_registration(
        &self,
        limit: usize,
        max_wait_secs: f64,
    ) -> Result<Vec<TraceRecord>, StateStoreError> {
        let limit_i64 = limit as i64;
        if limit_i64 <= 0 {
            return Ok(Vec::new());
        }
        let mut tx = self.write_pool.begin().await?;

        // Count ready traces first so the size-vs-age policy stays explicit.
        // SQLite's transactional snapshot means this count is stable across the
        // subsequent claim. A trace is eligible for registration as soon as its
        // row exists (any write_status except `failed`) — registration only
        // needs the trace's identity, not its bytes, so it can run while the
        // recording is still writing (see the module docs on pre-registration).
        let ready_count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM traces \
              WHERE write_status != ?1 AND registration_status = ?2",
        )
        .bind(TraceWriteStatus::Failed.as_str())
        .bind(TraceRegistrationStatus::Pending.as_str())
        .fetch_one(&mut *tx)
        .await?;

        // Select the eligible trace_ids (oldest first, capped at `limit`) and
        // flip them to `registering` in a single `UPDATE … RETURNING`, so two
        // coordinators can't double-claim and there's neither a separate SELECT
        // round-trip nor a per-row UPDATE loop. The `IN (subquery)` form is used
        // because SQLite's stock build doesn't support `LIMIT` directly on
        // `UPDATE`; the subquery materialises before the UPDATE runs, so the
        // claim sees a stable candidate set.
        let now = Utc::now().naive_utc();
        let rows = if ready_count >= limit_i64 {
            // Size trigger: enough are ready — claim the oldest `limit`
            // regardless of age.
            sqlx::query(
                "UPDATE traces SET registration_status = ?1, last_updated = ?2 \
                  WHERE trace_id IN ( \
                      SELECT trace_id FROM traces \
                       WHERE write_status != ?3 AND registration_status = ?4 \
                    ORDER BY last_updated ASC LIMIT ?5 \
                  ) \
                RETURNING *",
            )
            .bind(TraceRegistrationStatus::Registering.as_str())
            .bind(now)
            .bind(TraceWriteStatus::Failed.as_str())
            .bind(TraceRegistrationStatus::Pending.as_str())
            .bind(limit_i64)
            .fetch_all(&mut *tx)
            .await?
        } else {
            // Age trigger: claim only those whose `last_updated` is older than
            // the debounce cutoff.
            let cutoff = now - chrono::Duration::milliseconds((max_wait_secs * 1000.0) as i64);
            sqlx::query(
                "UPDATE traces SET registration_status = ?1, last_updated = ?2 \
                  WHERE trace_id IN ( \
                      SELECT trace_id FROM traces \
                       WHERE write_status != ?3 AND registration_status = ?4 \
                         AND last_updated <= ?5 \
                    ORDER BY last_updated ASC LIMIT ?6 \
                  ) \
                RETURNING *",
            )
            .bind(TraceRegistrationStatus::Registering.as_str())
            .bind(now)
            .bind(TraceWriteStatus::Failed.as_str())
            .bind(TraceRegistrationStatus::Pending.as_str())
            .bind(cutoff)
            .bind(limit_i64)
            .fetch_all(&mut *tx)
            .await?
        };

        tx.commit().await?;
        rows.iter()
            .map(TraceRecord::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn mark_recording_stopped(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
        tags: &[String],
    ) -> Result<RecordingRow, StateStoreError> {
        let tags_json = stop_tags_json(tags)?;
        let mut tx = self.write_pool.begin().await?;

        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET stopped_at = COALESCE(stopped_at, ?2), \
                    stop_timestamp_us = COALESCE(stop_timestamp_us, ?3, start_timestamp_us + (?4 - start_publish_timestamp_ns) / ?5), \
                    stop_publish_timestamp_ns = COALESCE(stop_publish_timestamp_ns, ?4), \
                    stop_tags = COALESCE(?6, stop_tags), \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .bind(stop.timestamp_us)
        .bind(stop.publish_timestamp_ns)
        .bind(NANOSECONDS_PER_MICROSECOND)
        .bind(tags_json.as_deref())
        .execute(&mut *tx)
        .await?;

        let record = Self::fetch_recording_locked(&mut tx, recording_index)
            .await?
            .ok_or(sqlx::Error::RowNotFound)?;

        tx.commit().await?;
        Ok(record)
    }

    async fn refine_recording_stop(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
        tags: &[String],
    ) -> Result<RecordingRow, StateStoreError> {
        let tags_json = stop_tags_json(tags)?;
        let mut tx = self.write_pool.begin().await?;

        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET stop_timestamp_us = COALESCE(?3, start_timestamp_us + (?4 - start_publish_timestamp_ns) / ?5), \
                    stop_publish_timestamp_ns = ?4, \
                    stopped_at = COALESCE(stopped_at, ?2), \
                    stop_tags = COALESCE(?6, stop_tags), \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .bind(stop.timestamp_us)
        .bind(stop.publish_timestamp_ns)
        .bind(NANOSECONDS_PER_MICROSECOND)
        .bind(tags_json.as_deref())
        .execute(&mut *tx)
        .await?;

        let record = Self::fetch_recording_locked(&mut tx, recording_index)
            .await?
            .ok_or(sqlx::Error::RowNotFound)?;

        tx.commit().await?;
        Ok(record)
    }

    async fn list_recordings(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query("SELECT * FROM recordings ORDER BY created_at ASC")
            .fetch_all(&self.read_pool)
            .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn traces_ready_for_upload(&self) -> Result<Vec<String>, StateStoreError> {
        let ids = sqlx::query_scalar::<_, String>(
            // A cancel or a 404 fails every row it can see, but a create still
            // in the write-behind batcher can land after it.
            "SELECT t.trace_id FROM traces t \
               JOIN recordings r ON r.recording_index = t.recording_index \
              WHERE t.upload_status IN ('queued', 'retrying') \
                AND r.cancelled_at IS NULL \
                AND r.backend_not_found_at IS NULL",
        )
        .fetch_all(&self.read_pool)
        .await?;
        Ok(ids)
    }

    async fn promote_ready_traces_to_queued(&self) -> Result<Vec<(String, i64)>, StateStoreError> {
        // The `upload_status NOT IN (...)` guard makes each promotion fire at
        // most once. This is the ONLY path that lets a trace reach the uploader,
        // so it must require BOTH a registered upload target and finalised bytes
        // (written) — `traces_ready_for_upload` only checks `upload_status`.
        let now = Utc::now().naive_utc();
        let rows = sqlx::query_as::<_, (String, i64)>(
            // `failed` is not excluded above, so without the recording check
            // this would re-queue the uploads a cancel or a 404 just failed.
            "UPDATE traces SET upload_status = ?1, last_updated = ?2 \
              WHERE registration_status = ?3 \
                AND write_status = ?4 \
                AND upload_status NOT IN ('queued', 'uploading', 'uploaded') \
                AND recording_index NOT IN ( \
                    SELECT recording_index FROM recordings \
                     WHERE cancelled_at IS NOT NULL OR backend_not_found_at IS NOT NULL) \
            RETURNING trace_id, recording_index",
        )
        .bind(TraceUploadStatus::Queued.as_str())
        .bind(now)
        .bind(TraceRegistrationStatus::Registered.as_str())
        .bind(TraceWriteStatus::Written.as_str())
        .fetch_all(&self.write_pool)
        .await?;
        Ok(rows)
    }

    async fn recordings_pending_progress(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM recordings \
              WHERE stopped_at IS NOT NULL \
                AND cancelled_at IS NULL \
                AND backend_not_found_at IS NULL \
                AND recording_id IS NOT NULL \
                AND (progress_reported != 'reported' OR expected_trace_count_reported = 0) \
           ORDER BY created_at ASC",
        )
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn recordings_pending_reclaim(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT r.* FROM recordings r \
              WHERE (r.cancelled_at IS NOT NULL AND r.backend_cancel_notified_at IS NOT NULL) \
                 OR ( \
                     r.cancelled_at IS NULL \
                     AND r.stopped_at IS NOT NULL \
                     AND r.backend_stop_notified_at IS NOT NULL \
                     AND r.progress_reported = 'reported' \
                     AND r.expected_trace_count IS NOT NULL \
                     AND r.expected_trace_count = \
                         (SELECT COUNT(*) FROM traces t WHERE t.recording_index = r.recording_index) \
                     AND EXISTS \
                         (SELECT 1 FROM traces t WHERE t.recording_index = r.recording_index) \
                     AND NOT EXISTS \
                         (SELECT 1 FROM traces t \
                           WHERE t.recording_index = r.recording_index \
                             AND t.upload_status != 'uploaded') \
                     AND NOT EXISTS \
                         (SELECT 1 FROM traces t \
                           WHERE t.recording_index = r.recording_index \
                             AND t.completion_reported_at IS NULL \
                             AND t.completion_report_attempts < ?1) \
                 ) \
           ORDER BY r.created_at ASC",
        )
        .bind(MAX_COMPLETION_REPORT_ATTEMPTS)
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn mark_traces_completion_reported(
        &self,
        trace_ids: &[String],
    ) -> Result<(), StateStoreError> {
        if trace_ids.is_empty() {
            return Ok(());
        }
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        for trace_id in trace_ids {
            sqlx::query(
                "UPDATE traces \
                    SET completion_reported_at = COALESCE(completion_reported_at, ?2), \
                        last_updated = ?2 \
                  WHERE trace_id = ?1",
            )
            .bind(trace_id)
            .bind(now)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn claim_unreported_completions(
        &self,
        older_than_secs: i64,
        limit: i64,
    ) -> Result<Vec<TraceRecord>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        let cutoff = now - chrono::Duration::seconds(older_than_secs);
        let rows = sqlx::query(
            "SELECT * FROM traces \
              WHERE upload_status = 'uploaded' \
                AND completion_reported_at IS NULL \
                AND completion_report_attempts < ?1 \
                AND last_updated <= ?2 \
              ORDER BY last_updated ASC \
              LIMIT ?3",
        )
        .bind(MAX_COMPLETION_REPORT_ATTEMPTS)
        .bind(cutoff)
        .bind(limit)
        .fetch_all(&mut *tx)
        .await?;
        let mut claimed = rows
            .iter()
            .map(TraceRecord::from_row)
            .collect::<Result<Vec<_>, _>>()?;
        for trace in &mut claimed {
            sqlx::query(
                "UPDATE traces \
                    SET completion_report_attempts = completion_report_attempts + 1, \
                        last_updated = ?2 \
                  WHERE trace_id = ?1",
            )
            .bind(&trace.trace_id)
            .bind(now)
            .execute(&mut *tx)
            .await?;
            trace.completion_report_attempts += 1;
            trace.last_updated = now;
        }
        tx.commit().await?;
        Ok(claimed)
    }

    async fn mark_recording_stop_notified(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET backend_stop_notified_at = COALESCE(backend_stop_notified_at, ?2), \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .execute(&mut *tx)
        .await?;

        let record = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(record)
    }

    async fn mark_recording_cancel_notified(
        &self,
        recording_index: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET backend_cancel_notified_at = COALESCE(backend_cancel_notified_at, ?2), \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        let record = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(record)
    }

    async fn recordings_pending_cancel_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM recordings \
              WHERE cancelled_at IS NOT NULL \
                AND recording_id IS NOT NULL \
                AND backend_cancel_notified_at IS NULL \
           ORDER BY cancelled_at ASC",
        )
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn recordings_pending_stop_notify(&self) -> Result<Vec<RecordingRow>, StateStoreError> {
        let rows = sqlx::query(
            "SELECT * FROM recordings \
              WHERE stopped_at IS NOT NULL \
                AND recording_id IS NOT NULL \
                AND backend_stop_notified_at IS NULL \
                AND cancelled_at IS NULL \
           ORDER BY stopped_at ASC",
        )
        .fetch_all(&self.read_pool)
        .await?;
        rows.iter()
            .map(RecordingRow::from_row)
            .collect::<Result<Vec<_>, _>>()
            .map_err(Into::into)
    }

    async fn set_progress_report_status(
        &self,
        recording_index: i64,
        expected: ProgressReportStatus,
        next: ProgressReportStatus,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET progress_reported = ?1, last_updated = ?2 \
              WHERE recording_index = ?3 AND progress_reported = ?4",
        )
        .bind(next.as_str())
        .bind(now)
        .bind(recording_index)
        .bind(expected.as_str())
        .execute(&mut *tx)
        .await?;

        let record = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(record)
    }

    async fn set_expected_trace_count(
        &self,
        recording_index: i64,
        expected_trace_count: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET expected_trace_count = COALESCE(expected_trace_count, ?1), \
                    last_updated = ?2 \
              WHERE recording_index = ?3",
        )
        .bind(expected_trace_count)
        .bind(now)
        .bind(recording_index)
        .execute(&mut *tx)
        .await?;
        let record = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(record)
    }

    async fn mark_expected_trace_count_reported(
        &self,
        recording_index: i64,
        count: i64,
    ) -> Result<Option<RecordingRow>, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET expected_trace_count_reported = ?1, \
                    last_updated = ?2 \
              WHERE recording_index = ?3",
        )
        .bind(count)
        .bind(now)
        .bind(recording_index)
        .execute(&mut *tx)
        .await?;
        let record = Self::fetch_recording_locked(&mut tx, recording_index).await?;
        tx.commit().await?;
        Ok(record)
    }

    async fn reset_stale_pipeline_states(&self) -> Result<u64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        // `registering` → `pending` so the registration coordinator's claim
        // query sees the row again on the next tick.
        let reg_result = sqlx::query(
            "UPDATE traces \
                SET registration_status = ?1, last_updated = ?2 \
              WHERE registration_status = ?3",
        )
        .bind(TraceRegistrationStatus::Pending.as_str())
        .bind(now)
        .bind(TraceRegistrationStatus::Registering.as_str())
        .execute(&mut *tx)
        .await?;
        // `uploading` → `retrying` so the uploader's drain (which filters on
        // `Queued | Retrying`) re-picks it up. Stays inside the registered
        // half of the pipeline because the session URI or multipart uploads
        // stay valid (`registration_status` is preserved by definition).
        let upload_result = sqlx::query(
            "UPDATE traces \
                SET upload_status = ?1, last_updated = ?2 \
              WHERE upload_status = ?3",
        )
        .bind(TraceUploadStatus::Retrying.as_str())
        .bind(now)
        .bind(TraceUploadStatus::Uploading.as_str())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(reg_result.rows_affected() + upload_result.rows_affected())
    }

    async fn mark_stale_writing_traces_failed(
        &self,
        stale_threshold_secs: i64,
    ) -> Result<u64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        let cutoff = now - chrono::Duration::seconds(stale_threshold_secs);
        let result = sqlx::query(
            "UPDATE traces \
                SET write_status = ?1, \
                    error_code = COALESCE(error_code, ?2), \
                    error_message = COALESCE(error_message, ?3), \
                    last_updated = ?4 \
              WHERE write_status IN (?5, ?6, ?7) \
                AND last_updated <= ?8",
        )
        .bind(TraceWriteStatus::Failed.as_str())
        .bind(TraceErrorCode::WriteFailed.as_str())
        .bind("daemon exited before encoding finished")
        .bind(now)
        .bind(TraceWriteStatus::Writing.as_str())
        .bind(TraceWriteStatus::Initializing.as_str())
        .bind(TraceWriteStatus::PendingMetadata.as_str())
        .bind(cutoff)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(result.rows_affected())
    }

    async fn cancel_recording(
        &self,
        recording_index: i64,
        stop: RecordingTimestamp,
    ) -> Result<(RecordingRow, u64), StateStoreError> {
        let mut tx = self.write_pool.begin().await?;

        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET cancelled_at = COALESCE(cancelled_at, ?2), \
                    stop_timestamp_us = COALESCE(stop_timestamp_us, ?4, start_timestamp_us + (?5 - start_publish_timestamp_ns) / ?6), \
                    stop_publish_timestamp_ns = COALESCE(stop_publish_timestamp_ns, ?5), \
                    progress_reported = ?3, \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .bind(ProgressReportStatus::Reported.as_str())
        .bind(stop.timestamp_us)
        .bind(stop.publish_timestamp_ns)
        .bind(NANOSECONDS_PER_MICROSECOND)
        .execute(&mut *tx)
        .await?;

        // Burn every non-terminal trace so the registration / upload /
        // progress coordinators ignore them. `failed` is the existing
        // terminal label for all three pipelines; tagging with the
        // recording-cancelled error code lets operators distinguish a
        // user-cancel from an actual write or upload failure.
        let write_result = sqlx::query(
            "UPDATE traces \
                SET write_status = ?1, \
                    error_code = ?2, \
                    error_message = COALESCE(error_message, ?3), \
                    last_updated = ?4 \
              WHERE recording_index = ?5 \
                AND write_status NOT IN (?6, ?1)",
        )
        .bind(TraceWriteStatus::Failed.as_str())
        .bind(TraceErrorCode::RecordingCancelled.as_str())
        .bind("recording cancelled by producer")
        .bind(now)
        .bind(recording_index)
        .bind(TraceWriteStatus::Written.as_str())
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "UPDATE traces \
                SET upload_status = ?1, last_updated = ?2 \
              WHERE recording_index = ?3 \
                AND upload_status NOT IN (?1, ?4)",
        )
        .bind(TraceUploadStatus::Failed.as_str())
        .bind(now)
        .bind(recording_index)
        .bind(TraceUploadStatus::Uploaded.as_str())
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "UPDATE traces \
                SET registration_status = ?1, last_updated = ?2 \
              WHERE recording_index = ?3 \
                AND registration_status NOT IN (?1, ?4)",
        )
        .bind(TraceRegistrationStatus::Failed.as_str())
        .bind(now)
        .bind(recording_index)
        .bind(TraceRegistrationStatus::Registered.as_str())
        .execute(&mut *tx)
        .await?;

        let record = Self::fetch_recording_locked(&mut tx, recording_index)
            .await?
            .ok_or(sqlx::Error::RowNotFound)?;

        tx.commit().await?;
        Ok((record, write_result.rows_affected()))
    }

    async fn mark_recording_not_found(&self, recording_index: i64) -> Result<u64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let now = Utc::now().naive_utc();
        sqlx::query(
            "UPDATE recordings \
                SET backend_not_found_at = COALESCE(backend_not_found_at, ?2), \
                    last_updated = ?2 \
              WHERE recording_index = ?1",
        )
        .bind(recording_index)
        .bind(now)
        .execute(&mut *tx)
        .await?;
        let failed = sqlx::query(
            "UPDATE traces \
                SET upload_status = ?1, \
                    error_code = ?2, \
                    error_message = COALESCE(error_message, ?3), \
                    last_updated = ?4 \
              WHERE recording_index = ?5 \
                AND upload_status NOT IN (?1, ?6)",
        )
        .bind(TraceUploadStatus::Failed.as_str())
        .bind(TraceErrorCode::RecordingNotPending.as_str())
        .bind("recording not found on the backend")
        .bind(now)
        .bind(recording_index)
        .bind(TraceUploadStatus::Uploaded.as_str())
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(failed.rows_affected())
    }

    async fn restart_trace_uploads(&self, trace_id: &str) -> Result<bool, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        let result = sqlx::query(
            "UPDATE traces \
                SET registration_status = ?1, \
                    upload_status = ?2, \
                    bytes_uploaded = 0, \
                    upload_restarts = upload_restarts + 1, \
                    last_updated = ?3 \
              WHERE trace_id = ?4 AND upload_status = ?5",
        )
        .bind(TraceRegistrationStatus::Pending.as_str())
        .bind(TraceUploadStatus::Pending.as_str())
        .bind(Utc::now().naive_utc())
        .bind(trace_id)
        .bind(TraceUploadStatus::Uploading.as_str())
        .execute(&mut *tx)
        .await?;
        let restarted = result.rows_affected() > 0;
        if restarted {
            delete_trace_uploads(&mut tx, trace_id).await?;
        }
        tx.commit().await?;
        Ok(restarted)
    }

    async fn delete_recording_cascade(&self, recording_index: i64) -> Result<u64, StateStoreError> {
        let mut tx = self.write_pool.begin().await?;
        for table in TRACE_UPLOAD_TABLES {
            sqlx::query(&format!(
                "DELETE FROM {table} WHERE trace_id IN \
                     (SELECT trace_id FROM traces WHERE recording_index = ?1)"
            ))
            .bind(recording_index)
            .execute(&mut *tx)
            .await?;
        }
        let traces_deleted = sqlx::query("DELETE FROM traces WHERE recording_index = ?1")
            .bind(recording_index)
            .execute(&mut *tx)
            .await?
            .rows_affected();
        sqlx::query("DELETE FROM recordings WHERE recording_index = ?1")
            .bind(recording_index)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(traces_deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn open_store() -> (SqliteStateStore, TempDir) {
        let tempdir = TempDir::new().expect("tempdir");
        let path = tempdir.path().join("state.db");
        let store = SqliteStateStore::open(&path).await.expect("open store");
        (store, tempdir)
    }

    #[tokio::test]
    async fn upgrade_splits_nanosecond_rows_into_microseconds_and_publish_times() {
        // A recording still pending a backend notify survives a daemon
        // upgrade: its nanosecond start and stop become the publish times, and
        // the caller's value becomes microseconds.
        let tempdir = TempDir::new().expect("tempdir");
        let path = tempdir.path().join("state.db");
        let earlier_migrations = tempdir.path().join("migrations");
        std::fs::create_dir(&earlier_migrations).unwrap();
        for name in [
            "0001_initial.sql",
            "0002_trace_completion_reported.sql",
            "0003_recording_backend_not_found.sql",
        ] {
            let source = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("migrations")
                .join(name);
            std::fs::copy(source, earlier_migrations.join(name)).unwrap();
        }
        let options = SqliteConnectOptions::new()
            .filename(&path)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .connect_with(options)
            .await
            .unwrap();
        sqlx::migrate::Migrator::new(earlier_migrations.as_path())
            .await
            .unwrap()
            .run(&pool)
            .await
            .unwrap();
        let now = Utc::now().naive_utc();
        sqlx::query(
            "INSERT INTO recordings (start_timestamp_ns, stop_timestamp_ns, created_at, last_updated) \
             VALUES (1700000000123456789, 1700000005123456789, ?1, ?1)",
        )
        .bind(now)
        .execute(&pool)
        .await
        .unwrap();
        pool.close().await;

        let store = SqliteStateStore::open(&path).await.expect("open store");
        let row = store.list_recordings().await.unwrap().remove(0);
        assert_eq!(
            (row.start_timestamp_us, row.start_publish_timestamp_ns),
            (Some(1_700_000_000_123_456), Some(1_700_000_000_123_456_789))
        );
        assert_eq!(
            (row.stop_timestamp_us, row.stop_publish_timestamp_ns),
            (Some(1_700_000_005_123_456), Some(1_700_000_005_123_456_789))
        );
    }

    const JSON_FILEPATH: &str = "JOINT_POSITIONS/arm/trace.json";

    fn json_uploads(upload_id: &str) -> MultipartUploads {
        MultipartUploads::from([(
            JSON_FILEPATH.to_string(),
            MultipartUpload {
                upload_id: upload_id.to_string(),
                part_size_bytes: 16 * 1024 * 1024,
                active_part_url: Some("https://storage.example/part-1".to_string()),
                complete_url: "https://storage.example/complete".to_string(),
                completed: false,
            },
        )])
    }

    async fn upload_part_rows(store: &SqliteStateStore) -> i64 {
        sqlx::query_scalar("SELECT COUNT(*) FROM trace_upload_parts")
            .fetch_one(store.pool())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn registration_stores_one_upload_per_file_in_place_of_the_old_ones() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .create_trace(index, "trace-1", Some("RGB_IMAGES"), None)
            .await
            .unwrap();
        assert!(store.get_trace_uploads("trace-1").await.unwrap().is_empty());

        store
            .mark_trace_registered("trace-1", &json_uploads("upload-old"))
            .await
            .unwrap();
        store
            .save_uploaded_part("trace-1", JSON_FILEPATH, 1, "\"etag-1\"", None)
            .await
            .unwrap();
        let mut uploads = json_uploads("upload-json");
        uploads.insert(
            "RGB_IMAGES/cam0/lossy.mp4".to_string(),
            MultipartUpload {
                upload_id: "upload-lossy".to_string(),
                part_size_bytes: 32 * 1024 * 1024,
                active_part_url: None,
                complete_url: "https://storage.example/complete-lossy".to_string(),
                completed: false,
            },
        );
        store
            .mark_trace_registered("trace-1", &uploads)
            .await
            .unwrap();

        assert_eq!(store.get_trace_uploads("trace-1").await.unwrap(), uploads);
        assert!(
            store
                .get_uploaded_parts("trace-1", JSON_FILEPATH)
                .await
                .unwrap()
                .is_empty(),
            "the parts of the old upload are dropped"
        );
        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Registered
        );
    }

    #[tokio::test]
    async fn a_saved_part_moves_the_active_part_url_of_its_file_only() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        for trace_id in ["trace-1", "trace-2"] {
            store
                .create_trace(index, trace_id, Some("JOINT_POSITIONS"), None)
                .await
                .unwrap();
            store
                .mark_trace_registered(trace_id, &json_uploads("upload-1"))
                .await
                .unwrap();
        }

        store
            .save_uploaded_part(
                "trace-1",
                JSON_FILEPATH,
                1,
                "\"etag-1\"",
                Some("https://storage.example/part-2"),
            )
            .await
            .unwrap();
        store
            .save_uploaded_part("trace-1", JSON_FILEPATH, 2, "\"etag-2\"", None)
            .await
            .unwrap();

        assert_eq!(
            store
                .get_uploaded_parts("trace-1", JSON_FILEPATH)
                .await
                .unwrap(),
            UploadedParts::from([(1, "\"etag-1\"".to_string()), (2, "\"etag-2\"".to_string())])
        );
        let upload = &store.get_trace_uploads("trace-1").await.unwrap()[JSON_FILEPATH];
        assert_eq!(upload.active_part_url, None);
        assert!(!upload.completed);
        assert_eq!(
            store.get_trace_uploads("trace-2").await.unwrap(),
            json_uploads("upload-1"),
            "the other trace keeps its upload"
        );
        assert!(store
            .get_uploaded_parts("trace-2", JSON_FILEPATH)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_completed_upload_drops_its_part_url_and_keeps_its_parts() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .create_trace(index, "trace-1", Some("JOINT_POSITIONS"), None)
            .await
            .unwrap();
        store
            .mark_trace_registered("trace-1", &json_uploads("upload-1"))
            .await
            .unwrap();
        store
            .save_uploaded_part(
                "trace-1",
                JSON_FILEPATH,
                1,
                "\"etag-1\"",
                Some("https://storage.example/part-2"),
            )
            .await
            .unwrap();

        store
            .mark_trace_upload_completed("trace-1", JSON_FILEPATH)
            .await
            .unwrap();

        let upload = &store.get_trace_uploads("trace-1").await.unwrap()[JSON_FILEPATH];
        assert!(upload.completed);
        assert_eq!(upload.active_part_url, None);
        assert_eq!(upload_part_rows(&store).await, 1);
    }

    #[tokio::test]
    async fn restarting_a_trace_clears_its_uploads_only_from_the_expected_status() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .create_trace(index, "trace-1", Some("JOINT_POSITIONS"), None)
            .await
            .unwrap();
        store
            .mark_trace_registered("trace-1", &json_uploads("upload-1"))
            .await
            .unwrap();
        store
            .save_uploaded_part("trace-1", JSON_FILEPATH, 1, "\"etag-1\"", None)
            .await
            .unwrap();
        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    upload_status: Some(TraceUploadStatus::Uploading),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();

        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    upload_status: Some(TraceUploadStatus::Uploaded),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        let restarted = store.restart_trace_uploads("trace-1").await.unwrap();
        assert!(!restarted);
        assert_eq!(store.get_trace_uploads("trace-1").await.unwrap().len(), 1);
        assert_eq!(upload_part_rows(&store).await, 1);
        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.upload_restarts, 0);

        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    upload_status: Some(TraceUploadStatus::Uploading),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        let restarted = store.restart_trace_uploads("trace-1").await.unwrap();
        assert!(restarted);
        assert!(store.get_trace_uploads("trace-1").await.unwrap().is_empty());
        assert_eq!(upload_part_rows(&store).await, 0);
        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
        assert_eq!(trace.upload_status, TraceUploadStatus::Pending);
        assert_eq!(trace.upload_restarts, 1);
    }

    #[tokio::test]
    async fn upgrade_gives_earlier_recordings_confirmed_rows_in_no_organization() {
        // Recordings from before the robots and datasets tables hold the
        // server's ids; they get rows already confirmed, one per robot
        // instance and per dataset, and keep using the selected organization.
        let tempdir = TempDir::new().expect("tempdir");
        let path = tempdir.path().join("state.db");
        let earlier_migrations = tempdir.path().join("migrations");
        std::fs::create_dir(&earlier_migrations).unwrap();
        for entry in
            std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("migrations")).unwrap()
        {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().unwrap();
            if name.as_str() < "0008" {
                std::fs::copy(entry.path(), earlier_migrations.join(name)).unwrap();
            }
        }
        let options = SqliteConnectOptions::new()
            .filename(&path)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .connect_with(options)
            .await
            .unwrap();
        sqlx::migrate::Migrator::new(earlier_migrations.as_path())
            .await
            .unwrap()
            .run(&pool)
            .await
            .unwrap();
        let now = Utc::now().naive_utc();
        for (robot_id, instance, dataset_id) in [
            ("cloud-robot-1", 0, "cloud-dataset-1"),
            ("cloud-robot-1", 0, "cloud-dataset-1"),
            ("cloud-robot-1", 1, "cloud-dataset-2"),
        ] {
            sqlx::query(
                "INSERT INTO recordings (robot_id, robot_instance, dataset_id, created_at, last_updated) \
                 VALUES (?1, ?2, ?3, ?4, ?4)",
            )
            .bind(robot_id)
            .bind(instance)
            .bind(dataset_id)
            .bind(now)
            .execute(&pool)
            .await
            .unwrap();
        }
        pool.close().await;

        let store = SqliteStateStore::open(&path).await.expect("open store");
        let rows = store.list_recordings().await.unwrap();
        let robots: Vec<RobotRow> = robots_of(&store, &rows).await;
        assert_eq!(rows[0].robot_index, rows[1].robot_index);
        assert_ne!(rows[0].robot_index, rows[2].robot_index);
        assert_eq!(rows[0].dataset_index, rows[1].dataset_index);
        assert_ne!(rows[0].dataset_index, rows[2].dataset_index);
        for robot in &robots {
            assert_eq!(robot.status, ResolutionStatus::Done);
            assert_eq!(robot.org_id, None);
            assert_eq!(robot.cloud_robot_id.as_deref(), Some("cloud-robot-1"));
        }
        assert_eq!(robots[2].instance, 1);
        let dataset = store
            .get_dataset(rows[2].dataset_index.unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (dataset.status, dataset.cloud_dataset_id.as_deref()),
            (ResolutionStatus::Done, Some("cloud-dataset-2"))
        );
    }

    async fn robots_of(store: &SqliteStateStore, rows: &[RecordingRow]) -> Vec<RobotRow> {
        let mut robots = Vec::new();
        for row in rows {
            robots.push(
                store
                    .get_robot(row.robot_index.expect("a robot row"))
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        robots
    }

    #[tokio::test]
    async fn reconnecting_marks_a_confirmed_row_for_the_server_to_check_again() {
        let (store, _tempdir) = open_store().await;
        let spec = RobotSpec {
            org_id: "org-1".into(),
            name: "arm".into(),
            shared: false,
            instance: 0,
            overwrite_urdf: false,
            package_path: Some("/saved/package.zip".into()),
        };
        let robot_index = store.connect_robot(&spec).await.unwrap().robot_index;
        sqlx::query(
            "UPDATE robots SET status = 'done', cloud_robot_id = 'cloud-robot-1', \
                    next_attempt_at = ?2 WHERE robot_index = ?1",
        )
        .bind(robot_index)
        .bind(Utc::now().naive_utc() + chrono::Duration::minutes(5))
        .execute(store.write_pool())
        .await
        .unwrap();

        sqlx::query("UPDATE robots SET overwrite_urdf = 1 WHERE robot_index = ?1")
            .bind(robot_index)
            .execute(store.write_pool())
            .await
            .unwrap();

        // Connected again with no package: the saved one, and the request to
        // overwrite with it, stay.
        let again = store
            .connect_robot(&RobotSpec {
                package_path: None,
                ..spec
            })
            .await
            .unwrap();

        assert_eq!(again.robot_index, robot_index);
        assert_eq!(again.replaced_package, None);
        let robot = store.get_robot(robot_index).await.unwrap().unwrap();
        assert_eq!(robot.status, ResolutionStatus::Pending);
        assert_eq!((robot.reason, robot.next_attempt_at), (None, None));
        assert_eq!(robot.cloud_robot_id.as_deref(), Some("cloud-robot-1"));
        assert_eq!(robot.package_path.as_deref(), Some("/saved/package.zip"));
        assert!(robot.overwrite_urdf);
    }

    #[tokio::test]
    async fn selecting_a_dataset_without_details_keeps_the_ones_given() {
        let (store, _tempdir) = open_store().await;
        let created = DatasetSpec {
            org_id: "org-1".into(),
            name: "warehouse".into(),
            shared: false,
            description: Some("pick and place".into()),
            tags: vec!["shelf-a".into()],
        };
        let dataset_index = store.select_dataset(&created).await.unwrap();

        // Another process selects it by name only.
        store
            .select_dataset(&DatasetSpec {
                description: None,
                tags: Vec::new(),
                ..created
            })
            .await
            .unwrap();

        let dataset = store.get_dataset(dataset_index).await.unwrap().unwrap();
        assert_eq!(dataset.description.as_deref(), Some("pick and place"));
        assert_eq!(dataset.tags, vec!["shelf-a".to_string()]);
    }

    fn robot_spec(instance: i64, package_path: Option<&str>) -> RobotSpec {
        RobotSpec {
            org_id: "org-1".into(),
            name: "arm".into(),
            shared: false,
            instance,
            overwrite_urdf: false,
            package_path: package_path.map(str::to_string),
        }
    }

    fn dataset_spec(name: &str) -> DatasetSpec {
        DatasetSpec {
            org_id: "org-1".into(),
            name: name.into(),
            shared: false,
            description: None,
            tags: Vec::new(),
        }
    }

    #[tokio::test]
    async fn only_pending_rows_whose_wait_ran_out_are_due() {
        let (store, _tempdir) = open_store().await;
        let now = Utc::now().naive_utc();
        let later = now + chrono::Duration::minutes(5);
        let due = store.connect_robot(&robot_spec(0, None)).await.unwrap();
        let held = store.connect_robot(&robot_spec(1, None)).await.unwrap();
        let done = store.connect_robot(&robot_spec(2, None)).await.unwrap();
        store
            .hold_robot(
                held.robot_index,
                Some(ResolutionReason::RobotArchived),
                later,
            )
            .await
            .unwrap();
        assert!(store
            .resolve_robot(done.robot_index, "cloud-robot-2", None)
            .await
            .unwrap());

        let indexes =
            |rows: Vec<RobotRow>| rows.iter().map(|row| row.robot_index).collect::<Vec<_>>();
        assert_eq!(
            indexes(store.robots_to_resolve(now).await.unwrap()),
            vec![due.robot_index]
        );
        assert_eq!(
            indexes(store.robots_to_resolve(later).await.unwrap()),
            vec![due.robot_index, held.robot_index]
        );
        assert_eq!(store.next_robot_attempt_at(now).await.unwrap(), Some(now));

        store
            .hold_robot(due.robot_index, None, later)
            .await
            .unwrap();
        assert_eq!(store.next_robot_attempt_at(now).await.unwrap(), Some(later));
        store
            .fail_robot(due.robot_index, ResolutionReason::Rejected)
            .await
            .unwrap();
        assert!(store
            .resolve_robot(held.robot_index, "cloud-robot-1", None)
            .await
            .unwrap());
        assert_eq!(store.next_robot_attempt_at(now).await.unwrap(), None);
    }

    #[tokio::test]
    async fn a_hold_without_a_reason_keeps_the_earlier_one() {
        let (store, _tempdir) = open_store().await;
        let later = Utc::now().naive_utc() + chrono::Duration::minutes(5);
        let dataset_index = store
            .select_dataset(&dataset_spec("warehouse"))
            .await
            .unwrap();
        store
            .hold_dataset(dataset_index, Some(ResolutionReason::NotInOrg), later)
            .await
            .unwrap();

        // An outage after it does not show the user fixed it.
        store
            .hold_dataset(dataset_index, None, later)
            .await
            .unwrap();

        let dataset = store.get_dataset(dataset_index).await.unwrap().unwrap();
        assert_eq!(dataset.reason, Some(ResolutionReason::NotInOrg));
        assert_eq!(dataset.status, ResolutionStatus::Pending);

        store
            .resolve_dataset(dataset_index, "cloud-dataset-1")
            .await
            .unwrap();
        let dataset = store.get_dataset(dataset_index).await.unwrap().unwrap();
        assert_eq!(
            (dataset.status, dataset.reason, dataset.next_attempt_at),
            (ResolutionStatus::Done, None, None)
        );
        assert_eq!(dataset.cloud_dataset_id.as_deref(), Some("cloud-dataset-1"));
    }

    #[tokio::test]
    async fn a_package_saved_while_the_server_confirms_the_robot_is_sent_too() {
        let (store, _tempdir) = open_store().await;
        let robot_index = store
            .connect_robot(&robot_spec(0, Some("/saved/first.zip")))
            .await
            .unwrap()
            .robot_index;
        // Connected again, with a new package, while the first is being sent.
        store
            .connect_robot(&robot_spec(0, Some("/saved/second.zip")))
            .await
            .unwrap();

        let done = store
            .resolve_robot(robot_index, "cloud-robot-1", Some("/saved/first.zip"))
            .await
            .unwrap();

        assert!(!done);
        let robot = store.get_robot(robot_index).await.unwrap().unwrap();
        assert_eq!(robot.status, ResolutionStatus::Pending);
        assert_eq!(robot.cloud_robot_id.as_deref(), Some("cloud-robot-1"));
        assert_eq!(robot.package_path.as_deref(), Some("/saved/second.zip"));

        assert!(store
            .resolve_robot(robot_index, "cloud-robot-1", Some("/saved/second.zip"))
            .await
            .unwrap());
        let robot = store.get_robot(robot_index).await.unwrap().unwrap();
        assert_eq!(robot.status, ResolutionStatus::Done);
        assert_eq!(robot.package_path, None);
    }

    #[tokio::test]
    async fn a_failed_row_connected_again_is_asked_about_again() {
        let (store, _tempdir) = open_store().await;
        let dataset_index = store
            .select_dataset(&dataset_spec("warehouse"))
            .await
            .unwrap();
        store
            .fail_dataset(dataset_index, ResolutionReason::SharedNotAllowed)
            .await
            .unwrap();

        store
            .select_dataset(&dataset_spec("warehouse"))
            .await
            .unwrap();

        let due = store
            .datasets_to_resolve(Utc::now().naive_utc())
            .await
            .unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].status, ResolutionStatus::Pending);
    }

    #[tokio::test]
    async fn status_reports_held_rows_whether_or_not_recordings_wait_on_them() {
        let (store, _tempdir) = open_store().await;
        let later = Utc::now().naive_utc() + chrono::Duration::minutes(5);
        let idle = store
            .connect_robot(&robot_spec(0, None))
            .await
            .unwrap()
            .robot_index;
        let dataset_index = store
            .select_dataset(&dataset_spec("warehouse"))
            .await
            .unwrap();
        store
            .hold_robot(idle, Some(ResolutionReason::RobotArchived), later)
            .await
            .unwrap();
        store
            .hold_dataset(dataset_index, Some(ResolutionReason::NameTaken), later)
            .await
            .unwrap();
        for _ in 0..2 {
            store
                .create_recording(NewRecording {
                    dataset_index: Some(dataset_index),
                    ..NewRecording::default()
                })
                .await
                .unwrap();
        }

        let status = store.status_counts(None).await.unwrap();

        let held: Vec<(String, u64)> = status
            .blocked
            .iter()
            .map(|reason| (reason.reason.clone(), reason.recordings))
            .collect();
        assert_eq!(
            held,
            vec![
                ("name_taken".to_string(), 2),
                ("robot_archived".to_string(), 0)
            ]
        );
        assert_eq!(status.waiting.recordings, 2);
        assert!(status.failed.is_empty());
    }

    #[tokio::test]
    async fn a_refused_row_fails_the_recordings_not_registered_with_it() {
        let (store, _tempdir) = open_store().await;
        let robot_index = store
            .connect_robot(&robot_spec(0, None))
            .await
            .unwrap()
            .robot_index;
        let unused = store
            .connect_robot(&robot_spec(1, None))
            .await
            .unwrap()
            .robot_index;
        let waiting = store
            .create_recording(NewRecording {
                robot_index: Some(robot_index),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;
        let registered = store
            .create_recording(NewRecording {
                robot_index: Some(robot_index),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;
        store
            .mark_recording_start_notified(registered, "rec-1")
            .await
            .unwrap();
        store
            .fail_robot(robot_index, ResolutionReason::Rejected)
            .await
            .unwrap();
        store
            .fail_robot(unused, ResolutionReason::Rejected)
            .await
            .unwrap();

        let status = store.status_counts(None).await.unwrap();

        // The registered recording keeps uploading; only the waiting one fails,
        // and the robot row no recording uses is reported with none.
        let failed: Vec<(String, u64)> = status
            .failed
            .iter()
            .map(|reason| (reason.reason.clone(), reason.recordings))
            .collect();
        assert_eq!(failed, vec![("rejected".to_string(), 1)]);
        assert_eq!(status.waiting.recordings, 0);
        let _ = waiting;
    }

    #[tokio::test]
    async fn an_observed_stop_keeps_the_caller_clock_of_the_start() {
        // A start on a zero-based caller clock, stopped by the daemon itself 2 s
        // of publish time later: the stop continues the caller's clock.
        let (store, _tempdir) = open_store().await;
        let recording_index = store
            .create_recording(NewRecording {
                robot_id: Some("robot-1"),
                start: RecordingTimestamp {
                    publish_timestamp_ns: 1_700_000_000_000_000_000,
                    timestamp_us: Some(5),
                },
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;

        let row = store
            .mark_recording_stopped(
                recording_index,
                RecordingTimestamp::observed_at(1_700_000_002_000_000_000),
                &[],
            )
            .await
            .unwrap();

        assert_eq!(
            (row.stop_timestamp_us, row.stop_publish_timestamp_ns),
            (Some(2_000_005), Some(1_700_000_002_000_000_000))
        );
    }

    /// Insert a recording for `(robot-1, instance)` and return its index.
    async fn seed_recording(store: &SqliteStateStore, instance: i64) -> i64 {
        // The robot it records: row 1 in a fresh store.
        let robot_index = store
            .connect_robot(&RobotSpec {
                org_id: "org-1".into(),
                name: "robot-1".into(),
                shared: false,
                instance: 0,
                overwrite_urdf: false,
                package_path: None,
            })
            .await
            .expect("connect robot")
            .robot_index;
        store
            .create_recording(NewRecording {
                robot_index: Some(robot_index),
                dataset_index: None,
                robot_id: Some("robot-1"),
                robot_instance: Some(instance),
                dataset_id: Some("ds-1"),
                start: RecordingTimestamp::observed_at(1_700_000_000_000_000_000),
                ..NewRecording::default()
            })
            .await
            .expect("create_recording")
            .recording_index
    }

    #[tokio::test]
    async fn promote_ready_traces_to_queued_gates_on_registered_and_written() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        store
            .create_trace(recording_index, "t1", None, None)
            .await
            .expect("create_trace");

        // Freshly created (initializing, unregistered) -> nothing promoted.
        assert!(store
            .promote_ready_traces_to_queued()
            .await
            .expect("sweep")
            .is_empty());

        // Pre-registered while the bytes are still being written -> still not
        // promoted, and crucially NOT queued (the uploader would otherwise PUT
        // an unwritten file).
        store
            .update_trace(
                "t1",
                TraceUpdate {
                    registration_status: Some(TraceRegistrationStatus::Registered),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update_trace");
        assert!(store
            .promote_ready_traces_to_queued()
            .await
            .expect("sweep")
            .is_empty());
        let trace = store.get_trace("t1").await.expect("get").expect("exists");
        assert_ne!(trace.upload_status, TraceUploadStatus::Queued);

        // Bytes commit -> promoted exactly once, carrying its recording_index.
        store
            .update_trace(
                "t1",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update_trace");
        let promoted = store.promote_ready_traces_to_queued().await.expect("sweep");
        assert_eq!(promoted, vec![("t1".to_string(), recording_index)]);
        let trace = store.get_trace("t1").await.expect("get").expect("exists");
        assert_eq!(trace.upload_status, TraceUploadStatus::Queued);

        // Idempotent: a subsequent sweep promotes nothing.
        assert!(store
            .promote_ready_traces_to_queued()
            .await
            .expect("sweep")
            .is_empty());
    }

    #[tokio::test]
    async fn create_recording_allocates_increasing_indices() {
        let (store, _tempdir) = open_store().await;
        let first = seed_recording(&store, 0).await;
        let second = seed_recording(&store, 1).await;
        assert!(
            second > first,
            "recording_index must increase: {first} {second}"
        );

        let row = store.get_recording(first).await.unwrap().unwrap();
        assert_eq!(row.recording_index, first);
        assert_eq!(row.recording_id, None, "cloud id starts NULL");
        assert_eq!(row.robot_id.as_deref(), Some("robot-1"));
        assert_eq!(row.robot_instance, Some(0));
    }

    #[tokio::test]
    async fn the_daemon_id_is_a_uuid_with_a_reset_suffix() {
        let (store, _tempdir) = open_store().await;
        let (uuid, suffix) = store.daemon_id().rsplit_once('-').unwrap();
        assert_eq!(suffix, "0");
        let uuid = uuid::Uuid::parse_str(uuid).unwrap();
        assert_eq!(uuid.get_version_num(), 4);
        assert_eq!(uuid.get_variant(), uuid::Variant::RFC4122);
        assert_eq!(uuid.to_string(), store.daemon_id().trim_end_matches("-0"));
    }

    #[tokio::test]
    async fn the_daemon_id_survives_reopening_the_store() {
        let tempdir = TempDir::new().expect("tempdir");
        let path = tempdir.path().join("state.db");
        let first = SqliteStateStore::open(&path).await.unwrap();
        let daemon_id = first.daemon_id().to_string();
        drop(first);

        let reopened = SqliteStateStore::open(&path).await.unwrap();
        assert_eq!(reopened.daemon_id(), daemon_id);
    }

    #[tokio::test]
    async fn every_store_gets_its_own_daemon_id() {
        let (first, _first_dir) = open_store().await;
        let (second, _second_dir) = open_store().await;
        assert_ne!(first.daemon_id(), second.daemon_id());
    }

    #[tokio::test]
    async fn recordings_for_source_orders_by_index() {
        let (store, _tempdir) = open_store().await;
        let first = seed_recording(&store, 0).await;
        let second = seed_recording(&store, 0).await;
        // A different instance must not be returned.
        seed_recording(&store, 9).await;

        let rows = store.recordings_for_source(1, 0).await.unwrap();
        let indices: Vec<i64> = rows.iter().map(|row| row.recording_index).collect();
        assert_eq!(indices, vec![first, second]);
    }

    async fn import_recordings(
        store: &SqliteStateStore,
        session: &str,
        item_key: &str,
    ) -> Vec<RecordingRow> {
        let item = crate::state::ImportItem {
            import_session_id: session.into(),
            item_key: item_key.into(),
        };
        store
            .list_recordings()
            .await
            .unwrap()
            .into_iter()
            .filter(|row| row.import_item.as_ref() == Some(&item))
            .collect()
    }

    async fn create_import(store: &SqliteStateStore, session: &str, item_key: &str) -> i64 {
        store
            .create_recording(NewRecording {
                import_session_id: Some(session),
                item_key: Some(item_key),
                import_org_id: Some("org-1"),
                start: RecordingTimestamp::observed_at(1_700_000_000_000_000_000),
                ..NewRecording::default()
            })
            .await
            .expect("create_recording")
            .recording_index
    }

    #[tokio::test]
    async fn an_import_item_keeps_its_source_across_a_reopen() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("state.db");
        let store = SqliteStateStore::open(&db_path).await.expect("open store");
        let item_index = create_import(&store, "session-1", "episode-0").await;
        let robot_index = seed_recording(&store, 0).await;
        store.close().await;

        let reopened = SqliteStateStore::open(&db_path).await.expect("reopen");
        let pending = reopened.recordings_pending_start_notify().await.unwrap();
        let pending_item = pending
            .iter()
            .find(|row| row.recording_index == item_index)
            .expect("the import is still pending its start notify");
        assert_eq!(
            (pending_item.robot_index, pending_item.robot_instance),
            (None, None)
        );
        assert_eq!(
            pending_item.import_item,
            Some(crate::state::ImportItem {
                import_session_id: "session-1".into(),
                item_key: "episode-0".into(),
            })
        );
        let pending_robot = pending
            .iter()
            .find(|row| row.recording_index == robot_index)
            .expect("the robot recording is still pending its start notify");
        assert_eq!(pending_robot.robot_instance, Some(0));
        assert_eq!(pending_robot.import_item, None);

        let found: Vec<i64> = import_recordings(&reopened, "session-1", "episode-0")
            .await
            .iter()
            .map(|row| row.recording_index)
            .collect();
        assert_eq!(found, vec![item_index]);
    }

    #[tokio::test]
    async fn import_items_and_robot_instances_are_separate_sources() {
        let (store, _tempdir) = open_store().await;
        let items = [
            ("session-1", "episode-0"),
            ("session-1", "episode-1"),
            ("session-2", "episode-0"),
        ];
        let mut indices = Vec::new();
        for (session, key) in items {
            indices.push(create_import(&store, session, key).await);
        }
        let robot = seed_recording(&store, 0).await;

        for ((session, key), index) in items.into_iter().zip(indices) {
            let rows = import_recordings(&store, session, key).await;
            let found: Vec<i64> = rows.iter().map(|row| row.recording_index).collect();
            assert_eq!(found, vec![index], "{session}/{key}");
            assert_eq!(rows[0].robot_index, None);
        }
        let robot_rows = store.recordings_for_source(1, 0).await.unwrap();
        let found: Vec<i64> = robot_rows.iter().map(|row| row.recording_index).collect();
        assert_eq!(found, vec![robot]);
        assert_eq!(robot_rows[0].import_item, None);
    }

    #[tokio::test]
    async fn upgrade_keeps_recordings_made_before_import_items_as_they_were() {
        let tempdir = TempDir::new().expect("tempdir");
        let path = tempdir.path().join("state.db");
        let earlier_migrations = tempdir.path().join("migrations");
        std::fs::create_dir(&earlier_migrations).unwrap();
        for entry in
            std::fs::read_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("migrations")).unwrap()
        {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().unwrap();
            if name.as_str() < "0010" {
                std::fs::copy(entry.path(), earlier_migrations.join(name)).unwrap();
            }
        }
        let options = SqliteConnectOptions::new()
            .filename(&path)
            .create_if_missing(true);
        let pool = SqlitePoolOptions::new()
            .connect_with(options)
            .await
            .unwrap();
        sqlx::migrate::Migrator::new(earlier_migrations.as_path())
            .await
            .unwrap()
            .run(&pool)
            .await
            .unwrap();
        let now = Utc::now().naive_utc();
        sqlx::query(
            "INSERT INTO robots (org_id, name, shared, instance, status, last_used_at, created_at) \
             VALUES ('org-1', 'arm', 0, 0, 'done', ?1, ?1)",
        )
        .bind(now)
        .execute(&pool)
        .await
        .unwrap();
        for robot_index in [Some(1), None] {
            sqlx::query(
                "INSERT INTO recordings (robot_index, robot_instance, created_at, last_updated) \
                 VALUES (?1, 0, ?2, ?2)",
            )
            .bind(robot_index)
            .bind(now)
            .execute(&pool)
            .await
            .unwrap();
        }
        pool.close().await;

        let store = SqliteStateStore::open(&path).await.expect("open store");
        let rows = store.list_recordings().await.unwrap();
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| row.import_item.is_none()));
        assert_eq!(
            store
                .recording_org_id(rows[0].recording_index)
                .await
                .unwrap()
                .as_deref(),
            Some("org-1")
        );
        assert_eq!(
            store
                .recording_org_id(rows[1].recording_index)
                .await
                .unwrap(),
            None
        );

        let import = create_import(&store, "session-1", "episode-0").await;
        assert_eq!(
            store.recording_org_id(import).await.unwrap().as_deref(),
            Some("org-1")
        );
    }

    #[tokio::test]
    async fn recording_for_start_matches_cloud_id_or_source_start_time_without_id() {
        const START_US: i64 = 1_700_000_000_000_000;
        const TOLERANCE_US: u64 = 1_000;
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        let lookup = |recording_id: &'static str, instance: i64, start_us: i64| {
            let store = store.clone();
            async move {
                store
                    .recording_index_for_known_recording(
                        recording_id,
                        1,
                        instance,
                        start_us,
                        TOLERANCE_US,
                    )
                    .await
                    .unwrap()
            }
        };

        assert_eq!(lookup("rec-a", 0, START_US + 1_000).await, Some(index));
        assert_eq!(lookup("rec-a", 0, START_US + 1_001).await, None);
        assert_eq!(lookup("rec-a", 9, START_US).await, None);

        // A cancelled recording still awaits the id of a POST in flight.
        store
            .cancel_recording(index, RecordingTimestamp::observed_at(START_US * 1_000 + 1))
            .await
            .unwrap();
        assert_eq!(lookup("rec-a", 0, START_US).await, Some(index));

        // Once stamped, only its own cloud id matches, whatever the start time.
        store
            .mark_recording_start_notified(index, "rec-a")
            .await
            .unwrap();
        assert_eq!(lookup("rec-b", 0, START_US).await, None);
        assert_eq!(lookup("rec-a", 9, START_US + 1_000_000).await, Some(index));
    }

    #[tokio::test]
    async fn cloud_id_and_start_notify_lifecycle() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;

        // Pending until notified/failed.
        let pending = store.recordings_pending_start_notify().await.unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].recording_index, index);

        // Start notify stamps both the cloud id and the notified timestamp,
        // and is idempotent: a second call cannot clobber the persisted id.
        let row = store
            .mark_recording_start_notified(index, "cloud-rec-1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.recording_id.as_deref(), Some("cloud-rec-1"));
        assert!(row.backend_start_notified_at.is_some());
        assert!(store
            .recordings_pending_start_notify()
            .await
            .unwrap()
            .is_empty());

        let row = store
            .mark_recording_start_notified(index, "other-id")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(row.recording_id.as_deref(), Some("cloud-rec-1"));
    }

    #[tokio::test]
    async fn stop_tags_survive_a_reopen_and_an_empty_later_stop() {
        let dir = TempDir::new().expect("tempdir");
        let db_path = dir.path().join("state.db");
        let store = SqliteStateStore::open(&db_path).await.expect("open store");
        let index = seed_recording(&store, 0).await;
        store
            .mark_recording_stopped(
                index,
                RecordingTimestamp::observed_at(1),
                &["kept".to_string()],
            )
            .await
            .unwrap();
        store
            .mark_recording_stopped(index, RecordingTimestamp::observed_at(2), &[])
            .await
            .unwrap();
        store.close().await;

        let reopened = SqliteStateStore::open(&db_path).await.expect("reopen");
        let row = reopened.get_recording(index).await.unwrap().unwrap();

        assert_eq!(row.stop_tags, vec!["kept".to_string()]);
    }

    #[tokio::test]
    async fn refine_recording_stop_stores_its_tags() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .mark_recording_stopped(index, RecordingTimestamp::observed_at(5), &[])
            .await
            .unwrap();

        let row = store
            .refine_recording_stop(
                index,
                RecordingTimestamp::observed_at(3),
                &["late".to_string()],
            )
            .await
            .unwrap();

        assert_eq!(row.stop_tags, vec!["late".to_string()]);
    }

    #[tokio::test]
    async fn stop_notify_sweep_requires_a_cloud_id() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .mark_recording_stopped(index, RecordingTimestamp::observed_at(2), &[])
            .await
            .unwrap();
        // Stopped but no cloud id yet → not eligible for the stop sweep.
        assert!(store
            .recordings_pending_stop_notify()
            .await
            .unwrap()
            .is_empty());

        store
            .mark_recording_start_notified(index, "cloud-rec-1")
            .await
            .unwrap();
        let pending = store.recordings_pending_stop_notify().await.unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].recording_index, index);
    }

    #[tokio::test]
    async fn open_creates_schema_and_applies_wal() {
        let (store, _tempdir) = open_store().await;

        let journal_mode: String = sqlx::query_scalar("PRAGMA journal_mode")
            .fetch_one(store.pool())
            .await
            .expect("journal_mode");
        assert_eq!(journal_mode.to_lowercase(), "wal");

        // `synchronous=NORMAL` is the numeric `1` from SQLite's PRAGMA result.
        let synchronous: i64 = sqlx::query_scalar("PRAGMA synchronous")
            .fetch_one(store.pool())
            .await
            .expect("synchronous");
        assert_eq!(synchronous, 1);

        let tables: Vec<String> =
            sqlx::query_scalar("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
                .fetch_all(store.pool())
                .await
                .expect("tables");
        assert!(tables.contains(&"recordings".to_string()));
        assert!(tables.contains(&"traces".to_string()));
    }

    #[tokio::test]
    async fn create_trace_inserts_trace_rows() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;

        let trace = store
            .create_trace(index, "trace-1", Some("video"), None)
            .await
            .expect("create_trace");
        assert_eq!(trace.trace_id, "trace-1");
        assert_eq!(trace.recording_index, index);
        assert_eq!(trace.write_status, TraceWriteStatus::Initializing);
        assert_eq!(trace.data_type.as_deref(), Some("video"));

        // Creating the same trace twice is a no-op (write_status preserved).
        let again = store
            .create_trace(index, "trace-1", Some("video"), None)
            .await
            .expect("idempotent create_trace");
        assert_eq!(again.trace_id, "trace-1");
        let traces = store
            .list_traces_for_recording(index)
            .await
            .expect("list_traces");
        assert_eq!(traces.len(), 1);
    }

    #[tokio::test]
    async fn update_trace_overwrites_only_set_fields() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .create_trace(index, "trace-1", None, None)
            .await
            .expect("create_trace");

        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Writing),
                    bytes_written: Some(2048),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update_trace");
        let updated = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(updated.write_status, TraceWriteStatus::Writing);
        assert_eq!(updated.bytes_written, 2048);
        // Unset fields keep their prior values.
        assert_eq!(updated.bytes_uploaded, 0);
        assert_eq!(updated.upload_status, TraceUploadStatus::Pending);

        // Updating an unknown trace is a harmless no-op (no row created).
        store
            .update_trace(
                "unknown-trace",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Failed),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update_trace");
        assert!(store.get_trace("unknown-trace").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn claim_for_registration_respects_size_trigger() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        for index in 0..5 {
            let trace_id = format!("trace-{index}");
            store
                .create_trace(recording_index, &trace_id, None, None)
                .await
                .expect("create_trace");
            store
                .update_trace(
                    &trace_id,
                    TraceUpdate {
                        write_status: Some(TraceWriteStatus::Written),
                        ..TraceUpdate::default()
                    },
                )
                .await
                .expect("update_trace");
        }

        // Size trigger: 5 ready ≥ limit of 3, so the oldest 3 are claimed even
        // though last_updated is fresh.
        let claimed = store
            .claim_traces_for_registration(3, 60.0)
            .await
            .expect("claim_traces");
        assert_eq!(claimed.len(), 3);
        for trace in &claimed {
            assert_eq!(
                trace.registration_status,
                TraceRegistrationStatus::Registering
            );
        }

        // The remaining two are too fresh for the age trigger so are not
        // claimed on a second call with a smaller limit.
        let second = store
            .claim_traces_for_registration(50, 60.0)
            .await
            .expect("claim_traces");
        assert!(
            second.is_empty(),
            "expected no age-eligible traces, got {second:?}"
        );
    }

    #[tokio::test]
    async fn reset_stale_pipeline_states_rearms_registering_and_uploading() {
        let (store, _tempdir) = open_store().await;
        // Three recordings to make sure the sweep doesn't leak across rows.
        for (instance, trace_id, reg, upload) in [
            (
                0,
                "trace-reg",
                TraceRegistrationStatus::Registering,
                TraceUploadStatus::Pending,
            ),
            (
                1,
                "trace-up",
                TraceRegistrationStatus::Registered,
                TraceUploadStatus::Uploading,
            ),
            (
                2,
                "trace-clean",
                TraceRegistrationStatus::Registered,
                TraceUploadStatus::Queued,
            ),
        ] {
            let recording_index = seed_recording(&store, instance).await;
            store
                .create_trace(
                    recording_index,
                    trace_id,
                    Some("JOINT_POSITIONS"),
                    Some("arm"),
                )
                .await
                .unwrap();
            store
                .update_trace(
                    trace_id,
                    TraceUpdate {
                        write_status: Some(TraceWriteStatus::Written),
                        registration_status: Some(reg),
                        upload_status: Some(upload),
                        ..TraceUpdate::default()
                    },
                )
                .await
                .unwrap();
        }

        let touched = store.reset_stale_pipeline_states().await.unwrap();
        assert_eq!(
            touched, 2,
            "registering + uploading rows should be re-armed"
        );

        let reg = store.get_trace("trace-reg").await.unwrap().unwrap();
        assert_eq!(reg.registration_status, TraceRegistrationStatus::Pending);
        let up = store.get_trace("trace-up").await.unwrap().unwrap();
        assert_eq!(up.upload_status, TraceUploadStatus::Retrying);
        let clean = store.get_trace("trace-clean").await.unwrap().unwrap();
        // Untouched rows keep their state — the sweep is targeted.
        assert_eq!(
            clean.registration_status,
            TraceRegistrationStatus::Registered
        );
        assert_eq!(clean.upload_status, TraceUploadStatus::Queued);
    }

    #[tokio::test]
    async fn mark_stale_writing_traces_failed_burns_old_rows_only() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        for (trace_id, write_status) in [
            ("fresh-writing", TraceWriteStatus::Writing),
            ("stale-writing", TraceWriteStatus::Writing),
            ("stale-initializing", TraceWriteStatus::Initializing),
            ("stale-pending-meta", TraceWriteStatus::PendingMetadata),
            ("done", TraceWriteStatus::Written),
            ("failed", TraceWriteStatus::Failed),
        ] {
            store
                .create_trace(
                    recording_index,
                    trace_id,
                    Some("JOINT_POSITIONS"),
                    Some("arm"),
                )
                .await
                .unwrap();
            store
                .update_trace(
                    trace_id,
                    TraceUpdate {
                        write_status: Some(write_status),
                        ..TraceUpdate::default()
                    },
                )
                .await
                .unwrap();
        }
        // Backdate the three "stale-*" rows to ~5 minutes ago by stamping
        // last_updated directly. SQLite stores `DATETIME` as ISO8601 text,
        // which `NaiveDateTime` serialises automatically.
        let stale_at = Utc::now().naive_utc() - chrono::Duration::seconds(300);
        for trace_id in ["stale-writing", "stale-initializing", "stale-pending-meta"] {
            sqlx::query("UPDATE traces SET last_updated = ?1 WHERE trace_id = ?2")
                .bind(stale_at)
                .bind(trace_id)
                .execute(store.write_pool())
                .await
                .unwrap();
        }

        let touched = store.mark_stale_writing_traces_failed(30).await.unwrap();
        assert_eq!(touched, 3, "only stale writing-side rows should be touched");

        for trace_id in ["stale-writing", "stale-initializing", "stale-pending-meta"] {
            let row = store.get_trace(trace_id).await.unwrap().unwrap();
            assert_eq!(row.write_status, TraceWriteStatus::Failed);
            assert_eq!(row.error_code, Some(TraceErrorCode::WriteFailed));
        }
        // Fresh + already-terminal rows are not touched.
        let fresh = store.get_trace("fresh-writing").await.unwrap().unwrap();
        assert_eq!(fresh.write_status, TraceWriteStatus::Writing);
        let done = store.get_trace("done").await.unwrap().unwrap();
        assert_eq!(done.write_status, TraceWriteStatus::Written);
        let failed = store.get_trace("failed").await.unwrap().unwrap();
        assert_eq!(failed.error_code, None, "pre-existing rows untouched");
    }

    /// A trace that is registered and written, i.e. promotable, with its upload
    /// at `upload_status`.
    async fn seed_promotable_trace(
        store: &SqliteStateStore,
        recording_index: i64,
        trace_id: &str,
        upload_status: TraceUploadStatus,
    ) {
        store
            .create_trace(recording_index, trace_id, Some("JOINT_POSITIONS"), None)
            .await
            .expect("create trace");
        store
            .update_trace(
                trace_id,
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    registration_status: Some(TraceRegistrationStatus::Registered),
                    upload_status: Some(upload_status),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update trace");
    }

    #[tokio::test]
    async fn mark_recording_not_found_fails_unfinished_uploads_only() {
        let (store, _dir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        seed_promotable_trace(&store, recording_index, "queued", TraceUploadStatus::Queued).await;
        seed_promotable_trace(
            &store,
            recording_index,
            "uploaded",
            TraceUploadStatus::Uploaded,
        )
        .await;

        let failed = store
            .mark_recording_not_found(recording_index)
            .await
            .expect("mark not found");
        assert_eq!(failed, 1, "only the unfinished upload is failed");

        let queued = store.get_trace("queued").await.unwrap().unwrap();
        assert_eq!(queued.upload_status, TraceUploadStatus::Failed);
        assert_eq!(queued.error_code, Some(TraceErrorCode::RecordingNotPending));
        let uploaded = store.get_trace("uploaded").await.unwrap().unwrap();
        assert_eq!(uploaded.upload_status, TraceUploadStatus::Uploaded);
        assert_eq!(uploaded.error_code, None);

        let row = store.get_recording(recording_index).await.unwrap().unwrap();
        let first_stamp = row.backend_not_found_at.expect("stamped");
        assert!(row.cancelled_at.is_none());

        // Idempotent: a second 404 keeps the first stamp.
        assert_eq!(
            store
                .mark_recording_not_found(recording_index)
                .await
                .unwrap(),
            0
        );
        let row = store.get_recording(recording_index).await.unwrap().unwrap();
        assert_eq!(row.backend_not_found_at, Some(first_stamp));
    }

    /// Registration's 500 ms promotion re-queues `failed` uploads, so it must
    /// skip a recording that is cancelled or not found, or the uploads those
    /// failed would be retried forever.
    #[tokio::test]
    async fn promotion_skips_cancelled_and_not_found_recordings() {
        let (store, _dir) = open_store().await;
        let live = seed_recording(&store, 0).await;
        let cancelled = seed_recording(&store, 1).await;
        let not_found = seed_recording(&store, 2).await;
        for (recording_index, trace_id) in [
            (live, "live"),
            (cancelled, "cancelled"),
            (not_found, "not-found"),
        ] {
            seed_promotable_trace(
                &store,
                recording_index,
                trace_id,
                TraceUploadStatus::Pending,
            )
            .await;
        }
        store
            .cancel_recording(cancelled, RecordingTimestamp::observed_at(0))
            .await
            .expect("cancel");
        store
            .mark_recording_not_found(not_found)
            .await
            .expect("mark not found");

        let promoted = store
            .promote_ready_traces_to_queued()
            .await
            .expect("promote");
        assert_eq!(promoted, vec![("live".to_string(), live)]);
        assert_eq!(
            store.traces_ready_for_upload().await.unwrap(),
            vec!["live".to_string()]
        );
    }

    #[tokio::test]
    async fn a_not_found_recording_leaves_the_progress_sweep() {
        let (store, _dir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        store
            .mark_recording_start_notified(recording_index, "rec-1")
            .await
            .unwrap();
        store
            .mark_recording_stopped(recording_index, RecordingTimestamp::observed_at(0), &[])
            .await
            .unwrap();
        assert_eq!(store.recordings_pending_progress().await.unwrap().len(), 1);

        store
            .mark_recording_not_found(recording_index)
            .await
            .unwrap();
        assert!(store
            .recordings_pending_progress()
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn a_cancelled_recordings_traces_are_never_offered_for_upload() {
        // A create still in the write-behind batcher can commit *after* the
        // cancel burned every row it could see, landing a fresh `queued` row
        // for a recording that is gone. The query itself must exclude it.
        let (store, _dir) = open_store().await;
        let row = store
            .create_recording(NewRecording::default())
            .await
            .expect("create recording");
        let recording_index = row.recording_index;
        store
            .cancel_recording(recording_index, RecordingTimestamp::observed_at(0))
            .await
            .expect("cancel");

        // A late create, after the burn.
        store
            .create_trace(recording_index, "late-trace", Some("JOINT_POSITIONS"), None)
            .await
            .expect("create trace");
        store
            .update_trace(
                "late-trace",
                TraceUpdate {
                    upload_status: Some(TraceUploadStatus::Queued),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("queue it");

        assert!(
            store
                .traces_ready_for_upload()
                .await
                .expect("query")
                .is_empty(),
            "a cancelled recording's traces must never be offered for upload"
        );
    }

    #[tokio::test]
    async fn cancel_recording_burns_traces_and_stamps_cancelled_at() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        for (trace_id, write, upload, reg) in [
            (
                "in-flight",
                TraceWriteStatus::Writing,
                TraceUploadStatus::Pending,
                TraceRegistrationStatus::Pending,
            ),
            (
                "registered-queued",
                TraceWriteStatus::Written,
                TraceUploadStatus::Queued,
                TraceRegistrationStatus::Registered,
            ),
            (
                "already-uploaded",
                TraceWriteStatus::Written,
                TraceUploadStatus::Uploaded,
                TraceRegistrationStatus::Registered,
            ),
        ] {
            store
                .create_trace(recording_index, trace_id, Some("JOINT_POSITIONS"), None)
                .await
                .unwrap();
            store
                .update_trace(
                    trace_id,
                    TraceUpdate {
                        write_status: Some(write),
                        upload_status: Some(upload),
                        registration_status: Some(reg),
                        ..TraceUpdate::default()
                    },
                )
                .await
                .unwrap();
        }
        // A trace belonging to another recording must not be touched.
        let other_index = seed_recording(&store, 9).await;
        store
            .create_trace(other_index, "untouched", Some("JOINT_POSITIONS"), None)
            .await
            .unwrap();

        let cancel = RecordingTimestamp {
            publish_timestamp_ns: 5_000_000_000,
            timestamp_us: Some(42),
        };
        let (row, touched) = store
            .cancel_recording(recording_index, cancel)
            .await
            .unwrap();
        assert!(row.cancelled_at.is_some(), "cancelled_at must be stamped");
        assert_eq!(
            (row.stop_publish_timestamp_ns, row.stop_timestamp_us),
            (Some(5_000_000_000), Some(42)),
            "a cancel sets the stop timestamp like a stop"
        );
        assert_eq!(row.progress_reported, ProgressReportStatus::Reported);
        assert_eq!(touched, 1, "only the non-Written trace's write was touched");

        let in_flight = store.get_trace("in-flight").await.unwrap().unwrap();
        assert_eq!(in_flight.write_status, TraceWriteStatus::Failed);
        assert_eq!(
            in_flight.error_code,
            Some(TraceErrorCode::RecordingCancelled)
        );
        assert_eq!(in_flight.upload_status, TraceUploadStatus::Failed);

        let queued = store.get_trace("registered-queued").await.unwrap().unwrap();
        assert_eq!(queued.upload_status, TraceUploadStatus::Failed);
        assert_eq!(queued.write_status, TraceWriteStatus::Written);

        let uploaded = store.get_trace("already-uploaded").await.unwrap().unwrap();
        assert_eq!(uploaded.upload_status, TraceUploadStatus::Uploaded);
        assert_eq!(
            uploaded.registration_status,
            TraceRegistrationStatus::Registered
        );

        let other = store.get_trace("untouched").await.unwrap().unwrap();
        assert_eq!(other.write_status, TraceWriteStatus::Initializing);
        assert_eq!(other.upload_status, TraceUploadStatus::Pending);
    }

    #[tokio::test]
    async fn cancel_recording_is_idempotent() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        store
            .create_trace(recording_index, "trace-1", Some("JOINT_POSITIONS"), None)
            .await
            .unwrap();

        let (first, _) = store
            .cancel_recording(
                recording_index,
                RecordingTimestamp::observed_at(5_000_000_000),
            )
            .await
            .unwrap();
        let first_at = first.cancelled_at.expect("cancelled_at set");
        // Sleep across a clock tick to make a date change observable.
        std::thread::sleep(std::time::Duration::from_millis(10));
        let (second, _) = store
            .cancel_recording(
                recording_index,
                RecordingTimestamp::observed_at(9_000_000_000),
            )
            .await
            .unwrap();
        assert_eq!(
            (second.stop_publish_timestamp_ns, second.stop_timestamp_us),
            (Some(5_000_000_000), Some(5_000_000)),
            "subsequent cancels must not slide the stop forward"
        );
        assert_eq!(
            second.cancelled_at,
            Some(first_at),
            "subsequent cancels must not slide cancelled_at forward"
        );
    }

    #[tokio::test]
    async fn claim_for_registration_respects_age_trigger() {
        let (store, _tempdir) = open_store().await;
        let recording_index = seed_recording(&store, 0).await;
        store
            .create_trace(recording_index, "trace-1", None, None)
            .await
            .expect("create_trace");
        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    ..TraceUpdate::default()
                },
            )
            .await
            .expect("update_trace");

        // Age trigger: max_wait_secs = 0 ⇒ any row at or before "now" is
        // eligible. We pass a generous limit so the size trigger doesn't fire.
        let claimed = store
            .claim_traces_for_registration(50, 0.0)
            .await
            .expect("claim_traces");
        assert_eq!(claimed.len(), 1);
        assert_eq!(claimed[0].trace_id, "trace-1");
        assert_eq!(
            claimed[0].registration_status,
            TraceRegistrationStatus::Registering
        );
    }

    #[tokio::test]
    async fn apply_trace_writes_records_upload_progress_until_settled() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        store
            .create_trace(index, "trace-up", Some("RGB"), None)
            .await
            .unwrap();
        // Write phase done, upload phase begins.
        store
            .update_trace(
                "trace-up",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    upload_status: Some(TraceUploadStatus::Uploading),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();

        // A rolling checkpoint applies while the upload is live — and it does so
        // even though the row is already `written`, which the write-phase guard
        // forbids (so it must travel on its own statement).
        store
            .apply_trace_writes(&[CoalescedTraceWrite {
                trace_id: "trace-up".to_string(),
                bytes_uploaded: Some(4_000_000),
                ..Default::default()
            }])
            .await
            .unwrap();
        assert_eq!(
            store
                .get_trace("trace-up")
                .await
                .unwrap()
                .unwrap()
                .bytes_uploaded,
            4_000_000
        );

        // Once the upload settles, a late/duplicate coalesced checkpoint must
        // not touch the terminal row (it would otherwise rewind the final
        // byte count the synchronous finalise wrote).
        store
            .update_trace(
                "trace-up",
                TraceUpdate {
                    upload_status: Some(TraceUploadStatus::Uploaded),
                    bytes_uploaded: Some(8_000_000),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        store
            .apply_trace_writes(&[CoalescedTraceWrite {
                trace_id: "trace-up".to_string(),
                bytes_uploaded: Some(1),
                ..Default::default()
            }])
            .await
            .unwrap();
        assert_eq!(
            store
                .get_trace("trace-up")
                .await
                .unwrap()
                .unwrap()
                .bytes_uploaded,
            8_000_000,
            "a late checkpoint must not touch a settled upload"
        );
    }

    // Helper: drive a stopped recording with one trace at `upload` status
    // through the full notify/progress gates.
    async fn stopped_with_trace(
        store: &SqliteStateStore,
        instance: i64,
        trace_id: &str,
        upload: TraceUploadStatus,
    ) -> i64 {
        let index = seed_recording(store, instance).await;
        store
            .mark_recording_start_notified(index, &format!("cloud-{instance}"))
            .await
            .unwrap();
        store
            .create_trace(index, trace_id, Some("J"), None)
            .await
            .unwrap();
        store
            .update_trace(
                trace_id,
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    upload_status: Some(upload),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        store
            .mark_recording_stopped(index, RecordingTimestamp::observed_at(1), &[])
            .await
            .unwrap();
        store.mark_recording_stop_notified(index).await.unwrap();
        store.set_expected_trace_count(index, 1).await.unwrap();
        store
            .set_progress_report_status(
                index,
                ProgressReportStatus::Pending,
                ProgressReportStatus::Reported,
            )
            .await
            .unwrap();
        index
    }

    #[tokio::test]
    async fn recordings_pending_reclaim_only_returns_settled_recordings() {
        let (store, _tempdir) = open_store().await;

        // A: stopped + fully uploaded + completion acked → reclaimable.
        let uploaded = stopped_with_trace(&store, 0, "a1", TraceUploadStatus::Uploaded).await;
        store
            .mark_traces_completion_reported(&["a1".to_string()])
            .await
            .unwrap();
        // B: stopped, settled at the recording level, but one trace failed to
        // upload → must NOT be reclaimable (and must not be re-scanned forever).
        let failed = stopped_with_trace(&store, 1, "b1", TraceUploadStatus::Failed).await;
        // E: fully uploaded locally but the completion PUT has not been acked
        // → must NOT be reclaimable (the reaper would destroy the queued
        // completion before the status coordinator flushes it).
        let unreported = stopped_with_trace(&store, 4, "e1", TraceUploadStatus::Uploaded).await;
        // C: cancelled + backend notified → reclaimable with no trace scan.
        let cancelled = seed_recording(&store, 2).await;
        store
            .mark_recording_start_notified(cancelled, "cloud-c")
            .await
            .unwrap();
        store
            .cancel_recording(cancelled, RecordingTimestamp::observed_at(1))
            .await
            .unwrap();
        store
            .mark_recording_cancel_notified(cancelled)
            .await
            .unwrap();
        // D: live (never stopped) → not reclaimable.
        let live = seed_recording(&store, 3).await;

        let reclaimable: Vec<i64> = store
            .recordings_pending_reclaim()
            .await
            .unwrap()
            .iter()
            .map(|row| row.recording_index)
            .collect();
        assert!(
            reclaimable.contains(&uploaded),
            "fully-uploaded stopped recording reclaims"
        );
        assert!(
            reclaimable.contains(&cancelled),
            "cancelled+notified recording reclaims"
        );
        assert!(
            !reclaimable.contains(&failed),
            "a permanently-failed trace blocks reclaim (M10: no perpetual re-scan)"
        );
        assert!(
            !reclaimable.contains(&live),
            "a live recording never reclaims"
        );
        assert!(
            !reclaimable.contains(&unreported),
            "an unacknowledged completion blocks reclaim until the status PUT lands"
        );
    }

    #[tokio::test]
    async fn claim_unreported_completions_bounds_attempts_and_unblocks_reclaim() {
        let (store, _tempdir) = open_store().await;
        let index = stopped_with_trace(&store, 0, "t1", TraceUploadStatus::Uploaded).await;

        // A fresh row is inside the grace window: nothing to claim yet.
        assert!(store
            .claim_unreported_completions(3600, 10)
            .await
            .unwrap()
            .is_empty());

        // Each pass past the grace window claims the trace once and
        // increments its attempt counter.
        for expected_attempts in 1..=MAX_COMPLETION_REPORT_ATTEMPTS {
            let claimed = store.claim_unreported_completions(0, 10).await.unwrap();
            assert_eq!(claimed.len(), 1);
            assert_eq!(claimed[0].trace_id, "t1");
            assert_eq!(claimed[0].completion_report_attempts, expected_attempts);
        }

        // Attempts exhausted: never claimed again, and the reclaim gate opens
        // so the recording cannot be retained forever.
        assert!(store
            .claim_unreported_completions(0, 10)
            .await
            .unwrap()
            .is_empty());
        let reclaimable: Vec<i64> = store
            .recordings_pending_reclaim()
            .await
            .unwrap()
            .iter()
            .map(|row| row.recording_index)
            .collect();
        assert!(
            reclaimable.contains(&index),
            "exhausted completion-report attempts unblock reclaim"
        );
    }

    #[tokio::test]
    async fn delete_recording_cascade_removes_recording_and_its_traces_only() {
        let (store, _tempdir) = open_store().await;
        let index = seed_recording(&store, 0).await;
        for trace_id in ["t-1", "t-2"] {
            store
                .create_trace(index, trace_id, Some("JOINT_POSITIONS"), None)
                .await
                .unwrap();
            store
                .mark_trace_registered(trace_id, &json_uploads(trace_id))
                .await
                .unwrap();
            store
                .save_uploaded_part(trace_id, JSON_FILEPATH, 1, "\"etag-1\"", None)
                .await
                .unwrap();
        }
        // A sibling recording + trace must survive the cascade.
        let other = seed_recording(&store, 9).await;
        store
            .create_trace(other, "keep", Some("JOINT_POSITIONS"), None)
            .await
            .unwrap();
        store
            .mark_trace_registered("keep", &json_uploads("keep"))
            .await
            .unwrap();
        store
            .save_uploaded_part("keep", JSON_FILEPATH, 1, "\"etag-1\"", None)
            .await
            .unwrap();

        let deleted = store.delete_recording_cascade(index).await.unwrap();
        assert_eq!(deleted, 2, "both traces of the recording are deleted");

        assert!(store.get_recording(index).await.unwrap().is_none());
        assert!(store.get_trace("t-1").await.unwrap().is_none());
        assert!(store.get_trace("t-2").await.unwrap().is_none());
        let upload_rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM trace_uploads")
            .fetch_one(store.pool())
            .await
            .unwrap();
        assert_eq!(upload_rows, 1, "only the sibling's upload is left");
        assert_eq!(
            upload_part_rows(&store).await,
            1,
            "only the sibling's part is left"
        );

        // Sibling untouched.
        assert!(store.get_recording(other).await.unwrap().is_some());
        assert!(store.get_trace("keep").await.unwrap().is_some());
        assert_eq!(store.get_trace_uploads("keep").await.unwrap().len(), 1);
    }
}
