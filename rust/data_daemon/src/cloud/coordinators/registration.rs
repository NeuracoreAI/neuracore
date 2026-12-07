//! Batch registration coordinator.
//!
//! Claims traces whose row exists (any write_status except `failed`) — not just
//! fully-written ones — buffers up to `BATCH_SIZE` (or `MAX_WAIT`) and POSTs
//! them to `/org/{org}/recording/traces/batch-register`. With
//! [`upload_v2_enabled`] it POSTs to `/v2/org/{org}/recording/traces/batch-register`
//! instead, which starts a multipart upload for each file. Registration only
//! needs the trace's *identity* (recording id, trace id, data type, cloud
//! files), all known at `/recording/start`, so it runs **while the recording is
//! still writing** — overlapping the round trip with the recording instead of
//! adding it to the post-stop tail ("pre-registration").
//!
//! Because registration and the on-disk write can finish in either order,
//! `ReadyForUpload` is gated on BOTH states; [`publish_ready_traces`] owns that
//! promotion (and its write-behind-lag safety-net role). Registration failures
//! roll the status back to `Pending` so the next tick re-claims them.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::broadcast;
use tokio::task::JoinHandle;
use tokio::time::{interval, MissedTickBehavior};

use crate::api::models::{CloudFile, FileUpload, RegisterTraceRequest};
use crate::api::ApiClient;
use crate::cloud::cloud_files::{cloud_file_list, is_video_family};
use crate::cloud::{upload_v2_enabled, ConfigRx, OrgIdRx};
use crate::encoding::video_encoder::LossyVideoCodec;
use crate::lifecycle::shutdown::ShutdownSignal;
use crate::state::store::TraceUpdate;
use crate::state::{
    DaemonEvent, EventBus, MultipartUpload, MultipartUploads, SqliteStateStore, StateStore,
    TraceRecord, TraceRegistrationStatus,
};

/// Maximum traces to register in a single call. Matches the
/// `claim_traces_for_registration` size trigger.
pub const BATCH_SIZE: usize = 50;
/// Maximum age before flushing a partial batch.
pub const MAX_WAIT: Duration = Duration::from_millis(200);
/// How many times a trace the backend explicitly rejects (returns in
/// `failed_traces`) is rolled back to `pending` and retried before being marked
/// terminally `failed`. Backend registration errors are frequently transient
/// (e.g. a staging "Unexpected error during registration" under a large
/// registration burst); terminally failing on the first one permanently wedges
/// the whole recording (its traces never upload, so it never reaches "all
/// uploaded" and is never reaped). A small bounded retry rides out the hiccup
/// while still terminating a genuinely-permanent failure.
const MAX_REGISTRATION_ATTEMPTS: u32 = 5;

/// Handle returned by [`spawn_registration`].
pub struct RegistrationHandle {
    join: JoinHandle<()>,
}

impl RegistrationHandle {
    /// Wait for the coordinator task to exit.
    pub async fn join(self) {
        if let Err(error) = self.join.await {
            tracing::warn!(?error, "registration coordinator join failed");
        }
    }
}

/// Spawn the registration coordinator on the current Tokio runtime.
pub fn spawn_registration(
    store: SqliteStateStore,
    bus: EventBus,
    client: Arc<ApiClient>,
    org_rx: OrgIdRx,
    config_rx: ConfigRx,
    mut shutdown_rx: broadcast::Receiver<ShutdownSignal>,
) -> RegistrationHandle {
    let mut subscriber = bus.subscribe();
    let store = Arc::new(store);
    let join = tokio::spawn(async move {
        let mut ticker = interval(crate::intervals::REGISTRATION_POLL);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

        // Per-trace count of backend-rejected registration attempts, kept for
        // the coordinator's lifetime so the retry budget spans drains. Entries
        // are removed once a trace registers or is terminally failed, so the map
        // only ever holds currently-retrying traces.
        let mut registration_attempts: HashMap<String, u32> = HashMap::new();

        loop {
            tokio::select! {
                biased;
                signal = shutdown_rx.recv() => {
                    tracing::debug!(?signal, "registration coordinator shutting down");
                    break;
                }
                event = subscriber.recv() => {
                    match event {
                        Ok(DaemonEvent::TraceWritten { .. }) => {
                            drain_once(&store, &bus, &client, &org_rx, &config_rx, MAX_WAIT, &mut registration_attempts).await;
                        }
                        Ok(_) => {}
                        Err(broadcast::error::RecvError::Lagged(skipped)) => {
                            tracing::warn!(
                                skipped,
                                "registration coordinator missed bus events; \
                                falling back to a drain"
                            );
                            drain_once(&store, &bus, &client, &org_rx, &config_rx, MAX_WAIT, &mut registration_attempts).await;
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                _ = ticker.tick() => {
                    drain_once(&store, &bus, &client, &org_rx, &config_rx, MAX_WAIT, &mut registration_attempts).await;
                }
            }
        }
    });
    RegistrationHandle { join }
}

async fn drain_once(
    store: &Arc<SqliteStateStore>,
    bus: &EventBus,
    client: &Arc<ApiClient>,
    org_rx: &OrgIdRx,
    config_rx: &ConfigRx,
    max_wait: Duration,
    registration_attempts: &mut HashMap<String, u32>,
) {
    // Safety net: promote any traces that became (registered + written) since
    // the last drain. This runs even when there is nothing new to register, so
    // the periodic tick eventually promotes a pre-registered trace once its
    // write-behind `write_status = written` commit lands.
    publish_ready_traces(store, bus).await;

    let claimed = match store
        .claim_traces_for_registration(BATCH_SIZE, max_wait.as_secs_f64())
        .await
    {
        Ok(rows) => rows,
        Err(error) => {
            tracing::warn!(%error, "claim_traces_for_registration failed");
            return;
        }
    };
    if claimed.is_empty() {
        return;
    }
    tracing::debug!(count = claimed.len(), "claimed traces for registration");
    submit_batch(
        store,
        bus,
        client,
        org_rx,
        config_rx,
        claimed,
        registration_attempts,
    )
    .await;
    publish_ready_traces(store, bus).await;
}

/// Register `traces` through v2 when [`upload_v2_enabled`], otherwise through v1.
async fn submit_batch(
    store: &Arc<SqliteStateStore>,
    bus: &EventBus,
    client: &Arc<ApiClient>,
    org_rx: &OrgIdRx,
    config_rx: &ConfigRx,
    traces: Vec<TraceRecord>,
    registration_attempts: &mut HashMap<String, u32>,
) {
    // Group by recording so we can look up the recording row once per
    // recording rather than once per trace; in practice every claim ships
    // traces from a single recording but the protocol does not require that.
    let mut by_recording: HashMap<i64, Vec<TraceRecord>> = HashMap::new();
    for trace in traces {
        by_recording
            .entry(trace.recording_index)
            .or_default()
            .push(trace);
    }

    for (recording_index, traces) in by_recording {
        let row = match store.get_recording(recording_index).await {
            Ok(Some(row)) => row,
            Ok(None) => {
                tracing::warn!(
                    recording_index,
                    "recording row missing; rolling traces back to pending"
                );
                rollback_to_pending(store, &traces).await;
                continue;
            }
            Err(error) => {
                tracing::warn!(%error, recording_index, "failed to read recording row");
                rollback_to_pending(store, &traces).await;
                continue;
            }
        };

        let org_id = match crate::cloud::recording_org_id(store, recording_index, org_rx).await {
            Ok(org_id) => org_id,
            Err(error) => {
                tracing::warn!(%error, recording_index, "failed to read the recording's organisation");
                rollback_to_pending(store, &traces).await;
                continue;
            }
        };
        let Some(org_id) = org_id else {
            tracing::warn!(
                recording_index,
                "no current org_id configured yet; rolling traces back to pending"
            );
            rollback_to_pending(store, &traces).await;
            continue;
        };

        // The backend recording_id always comes from `/recording/start`. An
        // offline recording (or one whose `/recording/start` POST has not yet
        // landed) carries no cloud id, so there is nothing to register against
        // yet — roll the traces back to pending and retry once the start
        // notifier has populated the id.
        let Some(cloud_id) = row.recording_id.clone() else {
            rollback_to_pending(store, &traces).await;
            continue;
        };

        // Read the global video codec from the in-memory config the watcher
        // keeps current. Registration runs while the recording is still writing,
        // so we can't probe the (not-yet-written) files on disk; instead derive
        // the lossy-only decision from the same codec source and predicate the
        // encoder uses (`LossyVideoCodec::for_trace`). The codec is fixed for a
        // recording (set before start), so this matches what the encoder writes.
        let codec_value = config_rx.borrow().video_codec.clone();
        let payload: Vec<RegisterTraceRequest> = traces
            .iter()
            .map(|trace| {
                let data_type = trace.data_type.as_deref().unwrap_or("");
                let codec = LossyVideoCodec::for_trace(data_type, codec_value.as_deref());
                RegisterTraceRequest {
                    recording_id: cloud_id.clone(),
                    data_type: trace.data_type.clone().unwrap_or_default(),
                    trace_id: trace.trace_id.clone(),
                    cloud_files: cloud_file_list(
                        data_type,
                        trace.data_type_name.as_deref(),
                        codec.is_lossy_only(),
                    ),
                    // Report the codec only where there is video to encode. A
                    // scalar trace resolves to the default via `for_trace`'s
                    // fallthrough, which is a placeholder rather than a claim
                    // about how it was stored, so it is left unreported.
                    codec: is_video_family(data_type).then_some(codec),
                    daemon_id: store.daemon_id().to_string(),
                }
            })
            .collect();

        let request_started = Instant::now();
        crate::perf_events::emit(
            "trace_registration",
            "started",
            Some(recording_index),
            None,
            None,
            serde_json::json!({"trace_count": payload.len()}),
        );
        let upload_v2 = upload_v2_enabled();
        let response = if upload_v2 {
            client.batch_register_multipart(&org_id, &payload).await
        } else {
            client.batch_register(&org_id, &payload).await
        };
        match response {
            Ok(response) => {
                crate::perf_events::emit(
                    "trace_registration",
                    "completed",
                    Some(recording_index),
                    None,
                    Some(request_started.elapsed()),
                    serde_json::json!({
                        "trace_count": payload.len(),
                        "registered_count": response.registered_traces.len(),
                        "failed_count": response.failed_traces.len(),
                        "outcome": "ok",
                    }),
                );
                let mut registered_ids: HashMap<String, _> = response
                    .registered_traces
                    .into_iter()
                    .map(|entry| (entry.trace_id.clone(), entry))
                    .collect();
                let failed_ids: HashMap<String, Option<String>> = response
                    .failed_traces
                    .into_iter()
                    .map(|entry| (entry.trace_id, entry.error))
                    .collect();

                for (trace, request) in traces.iter().zip(&payload) {
                    if let Some(entry) = registered_ids.remove(&trace.trace_id) {
                        if upload_v2 {
                            if save_uploads(store, registration_attempts, request, entry.uploads)
                                .await
                            {
                                registration_attempts.remove(&trace.trace_id);
                                bus.publish(DaemonEvent::TraceRegistered {
                                    trace_id: trace.trace_id.clone(),
                                    recording_index,
                                });
                            }
                            continue;
                        }
                        let mut uris = entry.upload_session_uris;
                        // The uploader fails a trace with an empty URI map.
                        if uris.is_empty() {
                            handle_registration_setback(
                                store,
                                registration_attempts,
                                &trace.trace_id,
                                Some("backend returned no upload session URIs".to_string()),
                                "backend registered trace without upload URIs",
                            )
                            .await;
                            continue;
                        }
                        if let Err(error) = fetch_missing_upload_links(
                            client,
                            &org_id,
                            &cloud_id,
                            &request.cloud_files,
                            &mut uris,
                        )
                        .await
                        {
                            handle_registration_setback(
                                store,
                                registration_attempts,
                                &trace.trace_id,
                                Some(error),
                                "failed to fetch a missing upload link",
                            )
                            .await;
                            continue;
                        }
                        // A serialise failure must NOT mark the trace registered
                        // with a "{}" placeholder — that records an empty URI map,
                        // which the uploader then fails. Roll back to pending so
                        // the next tick re-registers it instead.
                        let serialised = match serde_json::to_string(&uris) {
                            Ok(serialised) => serialised,
                            Err(error) => {
                                tracing::warn!(%error, trace_id = trace.trace_id, "failed to serialise session URIs; rolling back to pending");
                                rollback_single_to_pending(store, &trace.trace_id).await;
                                continue;
                            }
                        };
                        let update = TraceUpdate {
                            registration_status: Some(TraceRegistrationStatus::Registered),
                            upload_session_uris: Some(serialised),
                            ..TraceUpdate::default()
                        };
                        if let Err(error) = store.update_trace(&trace.trace_id, update).await {
                            // The backend registered the trace but we couldn't
                            // persist it; leaving it in `registering` would wedge
                            // it for the session (no coordinator re-claims that
                            // state mid-session). Roll back to `pending` so the
                            // next tick re-claims and re-registers it.
                            tracing::warn!(%error, trace_id = trace.trace_id, "failed to persist registration outcome; rolling back to pending");
                            rollback_single_to_pending(store, &trace.trace_id).await;
                            continue;
                        }
                        // Registered — clear any accumulated retry budget.
                        registration_attempts.remove(&trace.trace_id);
                        bus.publish(DaemonEvent::TraceRegistered {
                            trace_id: trace.trace_id.clone(),
                            recording_index,
                        });
                    } else if let Some(error) = failed_ids.get(&trace.trace_id) {
                        // Backend rejections are usually transient (e.g. a
                        // staging burst error); retry under the shared budget.
                        handle_registration_setback(
                            store,
                            registration_attempts,
                            &trace.trace_id,
                            error.clone(),
                            error.as_deref().unwrap_or("backend rejected trace"),
                        )
                        .await;
                    } else {
                        // Backend returned neither a registered nor a failed
                        // entry for this trace; retry under the same bounded
                        // budget so a persistently-omitted trace can't loop
                        // forever.
                        handle_registration_setback(
                            store,
                            registration_attempts,
                            &trace.trace_id,
                            Some("backend returned no registration outcome".to_string()),
                            "backend silently dropped trace",
                        )
                        .await;
                    }
                }
            }
            Err(error) => {
                tracing::warn!(%error, recording_index, "batch register request failed");
                crate::perf_events::emit(
                    "trace_registration",
                    "failed",
                    Some(recording_index),
                    None,
                    Some(request_started.elapsed()),
                    serde_json::json!({
                        "trace_count": payload.len(),
                        "outcome": "error",
                        "error_kind": error.to_string(),
                    }),
                );
                rollback_to_pending(store, &traces).await;
            }
        }
    }
}

/// Save the trace's multipart uploads as registered. Returns `false` after a
/// setback or a rollback to `pending`.
async fn save_uploads(
    store: &Arc<SqliteStateStore>,
    registration_attempts: &mut HashMap<String, u32>,
    request: &RegisterTraceRequest,
    uploads: Vec<FileUpload>,
) -> bool {
    let uploads: MultipartUploads = uploads
        .into_iter()
        .map(|mut upload| {
            (
                upload.filepath,
                MultipartUpload {
                    upload_id: upload.upload_id,
                    part_size_bytes: upload.part_size_bytes,
                    active_part_url: upload.part_urls.remove(&1),
                    complete_url: upload.complete_url,
                    completed: false,
                },
            )
        })
        .collect();
    if let Some(file) = request
        .cloud_files
        .iter()
        .find(|file| !uploads.contains_key(&file.filepath))
    {
        handle_registration_setback(
            store,
            registration_attempts,
            &request.trace_id,
            Some(format!("backend returned no upload for {}", file.filepath)),
            "backend registered trace without every upload",
        )
        .await;
        return false;
    }
    if let Err(error) = store
        .mark_trace_registered(&request.trace_id, &uploads)
        .await
    {
        tracing::warn!(%error, trace_id = request.trace_id, "failed to persist registration outcome; rolling back to pending");
        rollback_single_to_pending(store, &request.trace_id).await;
        return false;
    }
    true
}

/// Fetch an upload link for each requested file the backend returned none for.
async fn fetch_missing_upload_links(
    client: &ApiClient,
    org_id: &str,
    cloud_id: &str,
    cloud_files: &[CloudFile],
    uris: &mut BTreeMap<String, String>,
) -> Result<(), String> {
    for file in cloud_files {
        if uris.contains_key(&file.filepath) {
            continue;
        }
        tracing::warn!(
            recording_id = cloud_id,
            filepath = file.filepath,
            "backend returned no upload link; fetching one"
        );
        let uri = client
            .fetch_resumable_upload_url(org_id, cloud_id, &file.filepath, &file.content_type)
            .await
            .map_err(|error| {
                format!("failed to fetch upload link for {}: {error}", file.filepath)
            })?;
        uris.insert(file.filepath.clone(), uri);
    }
    Ok(())
}

/// Promote any traces that are now both registered and written to `queued` and
/// emit `ReadyForUpload` for each.
///
/// Run on every drain (including the periodic tick) so it doubles as the safety
/// net for the lag between the `TraceWritten` event and the write-behind commit
/// of `write_status`: a pre-registered trace is promoted on whichever drain
/// first sees both states committed, rather than depending on a single event.
async fn publish_ready_traces(store: &Arc<SqliteStateStore>, bus: &EventBus) {
    match store.promote_ready_traces_to_queued().await {
        Ok(ready) => {
            for (trace_id, recording_index) in ready {
                bus.publish(DaemonEvent::ReadyForUpload {
                    trace_id,
                    recording_index,
                });
            }
        }
        Err(error) => {
            tracing::warn!(%error, "failed to promote ready traces for upload");
        }
    }
}

async fn rollback_to_pending(store: &Arc<SqliteStateStore>, traces: &[TraceRecord]) {
    for trace in traces {
        rollback_single_to_pending(store, &trace.trace_id).await;
    }
}

/// Apply bounded-retry accounting to a trace the backend did not register —
/// either an explicit rejection or a silent omission. Rolls the trace back to
/// `pending` for another attempt, or terminally marks it `failed` once
/// [`MAX_REGISTRATION_ATTEMPTS`] is reached, so a persistently-unregisterable
/// trace can't re-claim and re-POST forever. `error_message` is the reason
/// persisted on terminal failure; `reason` is the human-readable log context.
async fn handle_registration_setback(
    store: &Arc<SqliteStateStore>,
    registration_attempts: &mut HashMap<String, u32>,
    trace_id: &str,
    error_message: Option<String>,
    reason: &str,
) {
    let attempts = registration_attempts
        .entry(trace_id.to_string())
        .or_insert(0);
    *attempts += 1;
    if *attempts < MAX_REGISTRATION_ATTEMPTS {
        tracing::warn!(
            trace_id,
            reason,
            attempt = *attempts,
            "trace registration setback; rolling back to pending for retry"
        );
        crate::perf_events::emit(
            "retry_backoff",
            "scheduled",
            None,
            Some(trace_id),
            None,
            serde_json::json!({
                "retry_domain": "trace_registration",
                "attempt": *attempts,
                "next_poll_ms": crate::intervals::REGISTRATION_POLL.as_secs_f64() * 1_000.0,
                "backoff_ms": crate::intervals::REGISTRATION_POLL.as_secs_f64() * 1_000.0,
                "reason": reason,
            }),
        );
        rollback_single_to_pending(store, trace_id).await;
        return;
    }
    tracing::warn!(
        trace_id,
        reason,
        attempts = *attempts,
        "trace registration setback after retry budget exhausted; marking failed"
    );
    registration_attempts.remove(trace_id);
    let update = TraceUpdate {
        registration_status: Some(TraceRegistrationStatus::Failed),
        error_message: Some(error_message),
        ..TraceUpdate::default()
    };
    // If persisting the `failed` status itself fails, the trace would otherwise
    // sit in `registering` forever (no coordinator re-claims that state
    // mid-session), so roll it back to `pending` for the next tick.
    if let Err(persist_error) = store.update_trace(trace_id, update).await {
        tracing::warn!(%persist_error, trace_id, "failed to persist registration failure; rolling back to pending");
        rollback_single_to_pending(store, trace_id).await;
    }
}

async fn rollback_single_to_pending(store: &Arc<SqliteStateStore>, trace_id: &str) {
    let update = TraceUpdate {
        registration_status: Some(TraceRegistrationStatus::Pending),
        ..TraceUpdate::default()
    };
    if let Err(error) = store.update_trace(trace_id, update).await {
        tracing::warn!(%error, trace_id, "failed to roll registration status back");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::auth::StaticAuthProvider;
    use crate::api::client::ApiClientOptions;
    use crate::config::DaemonConfig;
    use crate::state::store::TraceUpdate;
    use crate::state::RecordingTimestamp;
    use crate::state::{NewRecording, TraceUploadStatus, TraceWriteStatus};
    use std::time::Duration;
    use tempfile::TempDir;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    static UPLOAD_V2: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    /// Sets `NEURACORE_UPLOAD_V2` while the guard is held. The variable is
    /// process-wide, so every test that registers holds this guard.
    async fn set_upload_v2(enabled: bool) -> tokio::sync::MutexGuard<'static, ()> {
        let guard = UPLOAD_V2.lock().await;
        std::env::set_var(
            "NEURACORE_UPLOAD_V2",
            if enabled { "true" } else { "false" },
        );
        guard
    }

    async fn open_store() -> (SqliteStateStore, TempDir) {
        let dir = TempDir::new().unwrap();
        let store = SqliteStateStore::open(&dir.path().join("state.db"))
            .await
            .unwrap();
        (store, dir)
    }

    /// A live-org receiver fixed at `org` for the duration of a test. The
    /// sender is leaked so the channel stays open and `borrow()` keeps
    /// returning the seeded value.
    fn org_rx(org: Option<&str>) -> OrgIdRx {
        let (org_tx, org_rx) = tokio::sync::watch::channel(org.map(str::to_string));
        Box::leak(Box::new(org_tx));
        org_rx
    }

    /// A seeded [`ConfigRx`] carrying the given codec. Leaks the sender so the
    /// channel stays open and `borrow()` keeps returning the seeded value,
    /// mirroring [`org_rx`].
    fn config_rx(video_codec: Option<&str>) -> ConfigRx {
        let (config_tx, config_rx) = tokio::sync::watch::channel(DaemonConfig {
            video_codec: video_codec.map(str::to_string),
            ..DaemonConfig::default()
        });
        Box::leak(Box::new(config_tx));
        config_rx
    }

    /// Seed a recording plus a single written trace under it, returning the
    /// local `recording_index`. When `cloud_id` is `Some`, the recording's
    /// cloud `recording_id` is persisted (as the start notifier would) so
    /// registration finds one; when `None`, the recording has no cloud id yet
    /// and registration must defer.
    async fn seed_written_trace(
        store: &SqliteStateStore,
        trace_id: &str,
        cloud_id: Option<&str>,
    ) -> i64 {
        let recording_index = store
            .create_recording(NewRecording {
                robot_index: None,
                dataset_index: None,
                robot_id: Some("robot-1"),
                robot_instance: Some(0),
                dataset_id: Some("ds-1"),
                start: RecordingTimestamp::observed_at(1_700_000_000_000_000_000),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;
        if let Some(cloud_id) = cloud_id {
            store
                .mark_recording_start_notified(recording_index, cloud_id)
                .await
                .unwrap();
        }
        store
            .create_trace(
                recording_index,
                trace_id,
                Some("JOINT_POSITIONS"),
                Some("arm0"),
            )
            .await
            .unwrap();
        store
            .update_trace(
                trace_id,
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        recording_index
    }

    fn client(server: &MockServer) -> Arc<ApiClient> {
        let auth = Arc::new(StaticAuthProvider::new("test-token"));
        let mut options = ApiClientOptions::new(server.uri());
        options.max_backoff = Duration::from_millis(10);
        Arc::new(ApiClient::new(options, auth).unwrap())
    }

    #[tokio::test]
    async fn empty_session_uris_are_not_persisted_as_registered() {
        // Persisting "{}" would settle the trace as uploaded with no bytes.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {}
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let api = client(&server);

        let store_arc = Arc::new(store.clone());
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &store_arc,
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_ne!(
            trace.registration_status,
            TraceRegistrationStatus::Registered,
            "a trace with no upload URIs must not be recorded as registered"
        );
        assert!(
            trace
                .upload_session_uris
                .as_deref()
                .is_none_or(|uris| uris != "{}"),
            "an empty URI map must never be persisted"
        );
    }

    /// Register a written RGB trace (`lossy.mp4` + `trace.json`) against a
    /// backend whose response only has the `lossy.mp4` link.
    async fn register_rgb_trace_without_trace_json_link(
        server: &MockServer,
        upload_v2: bool,
    ) -> (SqliteStateStore, TempDir) {
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {"RGB_IMAGES/cam0/lossy.mp4": "https://upload/lossy"}
                }],
                "failed_traces": []
            })))
            .mount(server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v2/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "uploads": [{
                        "filepath": "RGB_IMAGES/cam0/lossy.mp4",
                        "upload_id": "upload-1",
                        "part_size_bytes": 16_777_216,
                        "complete_url": "https://storage.test/complete"
                    }]
                }],
                "failed_traces": []
            })))
            .mount(server)
            .await;
        let (store, dir) = open_store().await;
        let recording_index = store
            .create_recording(NewRecording::default())
            .await
            .unwrap()
            .recording_index;
        store
            .mark_recording_start_notified(recording_index, "cloud-rec-1")
            .await
            .unwrap();
        store
            .create_trace(recording_index, "trace-1", Some("RGB_IMAGES"), Some("cam0"))
            .await
            .unwrap();
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(upload_v2).await;
        submit_batch(
            &Arc::new(store.clone()),
            &EventBus::new(),
            &client(server),
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;
        (store, dir)
    }

    #[tokio::test]
    async fn missing_upload_link_is_fetched_before_registering() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(
                "/org/org-1/recording/cloud-rec-1/resumable_upload_url",
            ))
            .and(query_param("filepath", "RGB_IMAGES/cam0/trace.json"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"url": "https://upload/trace-json"})),
            )
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = register_rgb_trace_without_trace_json_link(&server, false).await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Registered
        );
        let uris: HashMap<String, String> =
            serde_json::from_str(trace.upload_session_uris.as_deref().unwrap()).unwrap();
        assert_eq!(
            uris,
            HashMap::from([
                (
                    "RGB_IMAGES/cam0/lossy.mp4".to_string(),
                    "https://upload/lossy".to_string()
                ),
                (
                    "RGB_IMAGES/cam0/trace.json".to_string(),
                    "https://upload/trace-json".to_string()
                ),
            ])
        );
    }

    #[tokio::test]
    async fn failed_upload_link_fetch_is_a_setback() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path(
                "/org/org-1/recording/cloud-rec-1/resumable_upload_url",
            ))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;

        let (store, _dir) = register_rgb_trace_without_trace_json_link(&server, false).await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
        assert_eq!(trace.upload_session_uris, None, "no partial map persisted");
    }

    #[tokio::test]
    async fn a_trace_missing_a_multipart_upload_is_a_setback() {
        let server = MockServer::start().await;

        let (store, _dir) = register_rgb_trace_without_trace_json_link(&server, true).await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
        assert!(
            store.get_trace_uploads("trace-1").await.unwrap().is_empty(),
            "no partial set persisted"
        );
    }

    #[tokio::test]
    async fn registration_names_the_daemon() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {"JOINT_POSITIONS/arm0/trace.json": "https://upload/abc"}
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &Arc::new(store.clone()),
            &EventBus::new(),
            &client(&server),
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let requests = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            body["traces"][0]["daemon_id"].as_str(),
            Some(store.daemon_id())
        );
    }

    #[tokio::test]
    async fn successful_registration_persists_session_uri_and_emits_event() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {"JOINT_POSITIONS/arm0/trace.json": "https://upload/abc"}
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        let recording_index = seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let mut subscriber = bus.subscribe();
        let api = client(&server);

        // Drive a single drain directly so the test does not depend on the
        // ticker firing: register the batch, then run the promotion sweep that
        // emits ReadyForUpload once a trace is both registered and written.
        let store_arc = Arc::new(store.clone());
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &store_arc,
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;
        publish_ready_traces(&store_arc, &bus).await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Registered
        );
        assert_eq!(trace.upload_status, TraceUploadStatus::Queued);
        assert!(trace
            .upload_session_uris
            .as_ref()
            .unwrap()
            .contains("https://upload/abc"));

        // First two events on the bus are TraceRegistered + ReadyForUpload.
        let mut saw_registered = false;
        let mut saw_ready = false;
        for _ in 0..2 {
            match subscriber.recv().await.unwrap() {
                DaemonEvent::TraceRegistered {
                    trace_id,
                    recording_index: event_index,
                } => {
                    assert_eq!(trace_id, "trace-1");
                    assert_eq!(event_index, recording_index);
                    saw_registered = true;
                }
                DaemonEvent::ReadyForUpload {
                    trace_id,
                    recording_index: event_index,
                } => {
                    assert_eq!(trace_id, "trace-1");
                    assert_eq!(event_index, recording_index);
                    saw_ready = true;
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert!(saw_registered);
        assert!(saw_ready);
    }

    #[tokio::test]
    async fn the_flag_registers_through_v2_and_persists_the_uploads() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v2/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "uploads": [{
                        "filepath": "JOINT_POSITIONS/arm0/trace.json",
                        "upload_id": "upload-1",
                        "part_size_bytes": 16_777_216,
                        "part_urls": {"1": "https://storage.test/part-1"},
                        "complete_url": "https://storage.test/complete"
                    }]
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        let recording_index = seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let mut subscriber = bus.subscribe();
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(true).await;
        submit_batch(
            &Arc::new(store.clone()),
            &bus,
            &client(&server),
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Registered
        );
        assert_eq!(trace.upload_session_uris, None);
        assert_eq!(
            store.get_trace_uploads("trace-1").await.unwrap(),
            MultipartUploads::from([(
                "JOINT_POSITIONS/arm0/trace.json".to_string(),
                MultipartUpload {
                    upload_id: "upload-1".to_string(),
                    part_size_bytes: 16_777_216,
                    active_part_url: Some("https://storage.test/part-1".to_string()),
                    complete_url: "https://storage.test/complete".to_string(),
                    completed: false,
                },
            )])
        );
        assert!(matches!(
            subscriber.recv().await.unwrap(),
            DaemonEvent::TraceRegistered { trace_id, recording_index: index }
                if trace_id == "trace-1" && index == recording_index
        ));
    }

    #[tokio::test]
    async fn failed_request_rolls_back_to_pending() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let api = client(&server);

        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
    }

    #[tokio::test]
    async fn missing_org_id_rolls_back_to_pending() {
        let server = MockServer::start().await;
        let (store, _dir) = open_store().await;
        let recording_index = store
            .create_recording(NewRecording {
                robot_index: None,
                dataset_index: None,
                robot_id: Some("robot-1"),
                robot_instance: Some(0),
                dataset_id: Some("ds-1"),
                start: RecordingTimestamp::observed_at(1_700_000_000_000_000_000),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;
        store
            .create_trace(
                recording_index,
                "trace-1",
                Some("JOINT_POSITIONS"),
                Some("arm"),
            )
            .await
            .unwrap();
        store
            .update_trace(
                "trace-1",
                TraceUpdate {
                    write_status: Some(TraceWriteStatus::Written),
                    ..TraceUpdate::default()
                },
            )
            .await
            .unwrap();
        let bus = EventBus::new();
        let api = client(&server);

        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(None),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
    }

    #[tokio::test]
    async fn defers_registration_when_recording_has_no_cloud_id() {
        let server = MockServer::start().await;
        // The recording has no cloud id yet, so registration must not POST.
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        // No cloud id seeded: the start notifier hasn't populated one yet.
        let recording_index = seed_written_trace(&store, "trace-1", None).await;
        assert_eq!(
            store
                .get_recording(recording_index)
                .await
                .unwrap()
                .unwrap()
                .recording_id,
            None,
            "recording starts with no cloud id"
        );
        let bus = EventBus::new();
        let api = client(&server);

        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        // The recording still has no cloud id — none is minted locally.
        let row = store.get_recording(recording_index).await.unwrap().unwrap();
        assert_eq!(
            row.recording_id, None,
            "registration must not mint a cloud id"
        );
        // The trace is rolled back to pending for a later retry.
        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(trace.registration_status, TraceRegistrationStatus::Pending);
    }

    #[tokio::test]
    async fn backend_rejection_retries_then_fails_after_budget() {
        // A backend that rejects a trace (returns it in `failed_traces`) is
        // treated as transient: the trace is rolled back to `pending` and
        // retried up to MAX_REGISTRATION_ATTEMPTS, then marked terminally
        // `failed`. Terminally failing on the first rejection would permanently
        // wedge the recording (the regression a staging burst-error exposed).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [],
                "failed_traces": [{
                    "trace_id": "trace-1",
                    "error": "Unexpected error during registration"
                }]
            })))
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let api = client(&server);
        let store_arc = Arc::new(store.clone());
        let mut attempts = HashMap::new();

        // Each of the first MAX-1 rejections rolls the trace back to pending so
        // the next tick re-claims and retries it.
        for attempt in 1..MAX_REGISTRATION_ATTEMPTS {
            let claimed = store
                .claim_traces_for_registration(BATCH_SIZE, 0.0)
                .await
                .unwrap();
            assert_eq!(claimed.len(), 1, "the pending trace is re-claimable");
            let _upload_v2 = set_upload_v2(false).await;
            submit_batch(
                &store_arc,
                &bus,
                &api,
                &org_rx(Some("org-1")),
                &config_rx(None),
                claimed,
                &mut attempts,
            )
            .await;
            let trace = store.get_trace("trace-1").await.unwrap().unwrap();
            assert_eq!(
                trace.registration_status,
                TraceRegistrationStatus::Pending,
                "attempt {attempt} (< budget) must retry, not terminate"
            );
        }

        // The final rejection exhausts the budget → terminal failure.
        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &store_arc,
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut attempts,
        )
        .await;
        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Failed,
            "an exhausted retry budget terminates the trace"
        );
        assert_eq!(
            trace.error_message.as_deref(),
            Some("Unexpected error during registration")
        );
    }

    #[tokio::test]
    async fn silent_omission_retries_under_budget() {
        // The backend returns neither a registered nor a failed entry for the
        // trace. It must be retried (rolled back to pending) under the bounded
        // budget, never silently dropped.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [],
                "failed_traces": []
            })))
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let api = client(&server);

        let claimed = store
            .claim_traces_for_registration(BATCH_SIZE, 0.0)
            .await
            .unwrap();
        let _upload_v2 = set_upload_v2(false).await;
        submit_batch(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            claimed,
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Pending,
            "a silently-omitted trace is retried, not lost"
        );
    }

    #[tokio::test]
    async fn drain_once_registers_and_emits_ready() {
        // End-to-end through the coordinator's own drain: claim → register →
        // promotion sweep. Exercises drain_once (which the per-call tests above
        // bypass by calling submit_batch directly).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "registered_traces": [{
                    "trace_id": "trace-1",
                    "upload_session_uris": {"JOINT_POSITIONS/arm0/trace.json": "https://upload/abc"}
                }],
                "failed_traces": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        seed_written_trace(&store, "trace-1", Some("cloud-rec-1")).await;
        let bus = EventBus::new();
        let mut subscriber = bus.subscribe();
        let api = client(&server);

        // `Duration::ZERO` max_wait claims the freshly-seeded trace immediately.
        let _upload_v2 = set_upload_v2(false).await;
        drain_once(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            Duration::from_secs(0),
            &mut HashMap::new(),
        )
        .await;

        let trace = store.get_trace("trace-1").await.unwrap().unwrap();
        assert_eq!(
            trace.registration_status,
            TraceRegistrationStatus::Registered
        );
        assert_eq!(trace.upload_status, TraceUploadStatus::Queued);
        let mut saw_ready = false;
        while let Ok(event) = subscriber.try_recv() {
            if matches!(event, DaemonEvent::ReadyForUpload { .. }) {
                saw_ready = true;
            }
        }
        assert!(
            saw_ready,
            "drain_once promotes the registered+written trace to ReadyForUpload"
        );
    }

    #[tokio::test]
    async fn drain_once_with_no_claimable_traces_is_a_noop() {
        // Nothing claimable → no register POST, no panic (the empty-claim early
        // return).
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/org/org-1/recording/traces/batch-register"))
            .respond_with(ResponseTemplate::new(200))
            .expect(0)
            .mount(&server)
            .await;

        let (store, _dir) = open_store().await;
        let bus = EventBus::new();
        let api = client(&server);

        let _upload_v2 = set_upload_v2(false).await;
        drain_once(
            &Arc::new(store.clone()),
            &bus,
            &api,
            &org_rx(Some("org-1")),
            &config_rx(None),
            Duration::from_secs(0),
            &mut HashMap::new(),
        )
        .await;
    }
}
