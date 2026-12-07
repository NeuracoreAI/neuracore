//! Cloud-side coordinators: batch registration, resumable or multipart uploads,
//! debounced status updates, and the periodic progress reporter.
//!
//! Every coordinator is spawned by the daemon launch routine and subscribes
//! to the broadcast event bus. The flow is:
//!
//! 1. Per-trace actor finishes writing → emits `TraceWritten`.
//! 2. Registration coordinator claims up to `registration::BATCH_SIZE` traces
//!    (or whatever is ready after `registration::MAX_WAIT`), batch-registers,
//!    persists the resumable session URIs (or, with [`upload_v2_enabled`], the
//!    multipart uploads), emits `ReadyForUpload`.
//! 3. Upload coordinator opens each on-disk artefact and PUTs it with the
//!    protocol the trace registered with, emitting `UploadProgress` and
//!    `UploadComplete` events as it goes.
//! 4. Status updater debounces `UploadProgress` / `UploadComplete` into
//!    batched backend updates.
//! 5. Progress reporter ticks every `intervals::PROGRESS_TICK` and posts a
//!    per-recording total_bytes (upload-denominator) snapshot until every trace
//!    lands in `progress_reported`.
//!
//! Each sub-module exposes a single `spawn_*` entry point so the launch
//! routine can drive ordered shutdown by dropping the handle.

pub mod cloud_files;
pub mod coordinators;
pub mod notifiers;
pub mod robot_packages;
pub mod watchers;

#[allow(unused_imports)]
pub use cloud_files::{cloud_file_list, content_type_for_filename};
pub use coordinators::dataset_resolver::spawn_dataset_resolver;
pub use coordinators::progress::{spawn_progress_reporter, ProgressReporterHandle};
pub use coordinators::registration::{spawn_registration, RegistrationHandle};
pub use coordinators::resolution::ResolverHandle;
pub use coordinators::robot_resolver::spawn_robot_resolver;
pub use coordinators::status::{spawn_status_updater, StatusUpdate, StatusUpdaterHandle};
pub use coordinators::uploader::{spawn_uploader, UploaderHandle};
pub use notifiers::notifier::NotifierHandle;
pub use notifiers::recording_cancel_notifier::spawn_recording_cancel_notifier;
pub use notifiers::recording_start_notifier::spawn_recording_start_notifier;
pub use notifiers::recording_stop_notifier::spawn_recording_stop_notifier;
pub use watchers::config_watcher::{spawn_config_watcher, ConfigRefreshRequest, ConfigRx};
pub use watchers::org_watcher::{spawn_org_watcher, OrgIdRx, OrgWatcherHandle};
pub use watchers::recording_notifications::{
    spawn_recording_notifications, RecordingNotificationsHandle,
};
pub use watchers::recording_reaper::{spawn_recording_reaper, FAILED_RECORDING_RETENTION};

use std::path::Path;

use serde::Deserialize;

/// Whether new traces register for S3 multipart uploads: `NEURACORE_UPLOAD_V2`
/// is `true` (any case) or `1`.
pub(crate) fn upload_v2_enabled() -> bool {
    std::env::var("NEURACORE_UPLOAD_V2")
        .is_ok_and(|value| value == "1" || value.eq_ignore_ascii_case("true"))
}

/// Read the `current_org_id` field from `~/.neuracore/config.json` (blocking).
///
/// Used for the one-shot resolutions at launch/spawn. Returns `None` when the
/// file is missing, malformed, or the field is unset. The daemon falls back to
/// `NEURACORE_ORG_ID` (via the `DaemonConfig` resolved at launch) when this
/// returns `None`.
pub fn read_org_id_from_config(path: &Path) -> Option<String> {
    match std::fs::read(path) {
        Ok(bytes) => parse_org_id(&bytes, path),
        // Absent / unreadable — fall back silently (the org simply isn't set
        // yet). A *present but corrupt* file is surfaced by `parse_org_id`.
        Err(_) => None,
    }
}

/// Async counterpart of [`read_org_id_from_config`] for the org watcher's
/// periodic poll, so the re-read + parse runs off the runtime worker rather
/// than blocking it once per second for the daemon's whole life.
pub async fn read_org_id_from_config_async(path: &Path) -> Option<String> {
    match tokio::fs::read(path).await {
        Ok(bytes) => parse_org_id(&bytes, path),
        Err(_) => None,
    }
}

/// Parse `current_org_id` out of config bytes. A parse failure on a file that
/// *exists* is logged (rather than silently mapped to `None`) so a corrupt
/// config the user expects to be live doesn't disappear without a trace.
fn parse_org_id(bytes: &[u8], path: &Path) -> Option<String> {
    #[derive(Deserialize)]
    struct ConfigShape {
        #[serde(default)]
        current_org_id: Option<String>,
    }
    match serde_json::from_slice::<ConfigShape>(bytes) {
        Ok(parsed) => parsed.current_org_id,
        Err(error) => {
            tracing::warn!(%error, path = %path.display(), "failed to parse config.json; ignoring org_id until it is valid");
            None
        }
    }
}

/// The organization a recording's server calls go to.
///
/// A recording goes to its robot row's organization, the one the robot was
/// connected in, whichever organization is selected now: its robot and
/// dataset were set up there, and the server lets the user upload there only
/// if they can record there. An import goes to the organization it was
/// started in, and is an error rather than the selected organization when
/// that is missing. Any other recording with no robot row, or one made before
/// the `robots` table, goes to the organization selected now. `None` when
/// neither is known yet.
pub async fn recording_org_id(
    store: &crate::state::SqliteStateStore,
    recording_index: i64,
    org_rx: &OrgIdRx,
) -> Result<Option<String>, crate::state::StateStoreError> {
    use crate::state::StateStore;
    if let Some(org_id) = store.recording_org_id(recording_index).await? {
        return Ok(Some(org_id));
    }
    Ok(org_rx.borrow().clone())
}

#[cfg(test)]
mod recording_org_tests {
    use super::*;
    use crate::state::{NewRecording, SqliteStateStore, StateStore};
    use data_daemon_shared::RobotSpec;
    use tempfile::TempDir;

    fn selected(org: Option<&str>) -> OrgIdRx {
        let (org_tx, org_rx) = tokio::sync::watch::channel(org.map(str::to_string));
        Box::leak(Box::new(org_tx));
        org_rx
    }

    #[tokio::test]
    async fn a_recording_goes_to_the_org_its_robot_was_connected_in() {
        let dir = TempDir::new().unwrap();
        let store = SqliteStateStore::open(&dir.path().join("state.db"))
            .await
            .unwrap();
        let robot_index = store
            .connect_robot(&RobotSpec {
                org_id: "org-1".into(),
                name: "arm".into(),
                shared: false,
                instance: 0,
                overwrite_urdf: false,
                package_path: None,
            })
            .await
            .unwrap()
            .robot_index;
        let with_row = store
            .create_recording(NewRecording {
                robot_index: Some(robot_index),
                robot_instance: Some(0),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;
        let without_row = store
            .create_recording(NewRecording {
                robot_id: Some("cloud-robot-1"),
                dataset_id: Some("cloud-dataset-1"),
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index;

        for now in [Some("org-2"), None] {
            assert_eq!(
                recording_org_id(&store, with_row, &selected(now))
                    .await
                    .unwrap()
                    .as_deref(),
                Some("org-1")
            );
        }
        assert_eq!(
            recording_org_id(&store, without_row, &selected(Some("org-2")))
                .await
                .unwrap()
                .as_deref(),
            Some("org-2")
        );
        assert_eq!(
            recording_org_id(&store, without_row, &selected(None))
                .await
                .unwrap(),
            None
        );
    }

    async fn start_import(
        store: &SqliteStateStore,
        session: &str,
        item_key: &str,
        org: Option<&str>,
    ) -> i64 {
        store
            .create_recording(NewRecording {
                import_session_id: Some(session),
                item_key: Some(item_key),
                import_org_id: org,
                ..NewRecording::default()
            })
            .await
            .unwrap()
            .recording_index
    }

    #[tokio::test]
    async fn an_import_goes_to_the_org_it_started_in_whichever_is_selected_later() {
        let dir = TempDir::new().unwrap();
        let store = SqliteStateStore::open(&dir.path().join("state.db"))
            .await
            .unwrap();
        let (org_tx, org_rx) = tokio::sync::watch::channel(Some("org-daemon".to_string()));
        let import = start_import(&store, "session-1", "episode-0", Some("org-sdk")).await;

        assert_eq!(
            recording_org_id(&store, import, &org_rx)
                .await
                .unwrap()
                .as_deref(),
            Some("org-sdk")
        );
        for now in [Some("org-other".to_string()), None] {
            org_tx.send(now).unwrap();
            assert_eq!(
                recording_org_id(&store, import, &org_rx)
                    .await
                    .unwrap()
                    .as_deref(),
                Some("org-sdk")
            );
        }
    }

    #[tokio::test]
    async fn an_import_keeps_its_org_across_a_daemon_restart() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("state.db");
        let store = SqliteStateStore::open(&path).await.unwrap();
        let import = start_import(&store, "session-1", "episode-0", Some("org-1")).await;
        drop(store);

        let reopened = SqliteStateStore::open(&path).await.unwrap();
        assert_eq!(
            recording_org_id(&reopened, import, &selected(Some("org-2")))
                .await
                .unwrap()
                .as_deref(),
            Some("org-1")
        );
    }

    #[tokio::test]
    async fn concurrent_imports_in_different_orgs_keep_their_own_org() {
        let dir = TempDir::new().unwrap();
        let store = SqliteStateStore::open(&dir.path().join("state.db"))
            .await
            .unwrap();
        let first = start_import(&store, "session-1", "episode-0", Some("org-1")).await;
        let second = start_import(&store, "session-2", "episode-0", Some("org-2")).await;

        for (import, org) in [(first, "org-1"), (second, "org-2")] {
            assert_eq!(
                recording_org_id(&store, import, &selected(Some("org-3")))
                    .await
                    .unwrap()
                    .as_deref(),
                Some(org)
            );
        }
    }

    #[tokio::test]
    async fn an_import_without_its_org_fails_rather_than_use_the_selected_one() {
        let dir = TempDir::new().unwrap();
        let store = SqliteStateStore::open(&dir.path().join("state.db"))
            .await
            .unwrap();
        let import = start_import(&store, "session-1", "episode-0", None).await;

        let result = recording_org_id(&store, import, &selected(Some("org-1"))).await;
        assert!(
            matches!(
                result,
                Err(crate::state::StateStoreError::ImportWithoutOrg { recording_index })
                    if recording_index == import
            ),
            "{result:?}"
        );
    }
}
