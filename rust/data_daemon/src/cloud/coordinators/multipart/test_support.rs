use std::sync::Arc;
use std::time::Duration;

use super::FileLabel;
use crate::api::auth::StaticAuthProvider;
use crate::api::{ApiClient, ApiClientOptions};

pub(super) fn client(base_url: String) -> ApiClient {
    let mut options = ApiClientOptions::new(base_url);
    options.max_backoff = Duration::from_millis(10);
    ApiClient::new(options, Arc::new(StaticAuthProvider::new("test-token"))).expect("client")
}

pub(super) fn file() -> FileLabel<'static> {
    FileLabel {
        recording_index: 1,
        trace_id: "trace",
        cloud_filepath: "RGB_IMAGES/cam0/lossy.mp4",
    }
}
