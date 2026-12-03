//! Request and response shapes for the Neuracore backend.
//!
//! The daemon's serde types are kept thin: only fields the daemon writes or
//! reads are modelled, so a schema change on a field the daemon ignores does
//! not break the client.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::encoding::video_encoder::LossyVideoCodec;

/// One file the backend should expect for a trace registration request.
///
/// Matches the body of `POST /org/{org}/recording/traces/batch-register`,
/// `traces[].cloud_files[]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CloudFile {
    /// Path inside the trace's cloud directory, e.g. `"video/cam_0/lossy.mp4"`.
    pub filepath: String,
    /// MIME type, e.g. `"video/mp4"`.
    pub content_type: String,
}

/// One trace inside a batch-register request body.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RegisterTraceRequest {
    /// Recording the trace belongs to.
    pub recording_id: String,
    /// Wire data-type label (e.g. `"RGB_IMAGES"`).
    pub data_type: String,
    /// Trace identifier.
    pub trace_id: String,
    /// Files to register for this trace.
    pub cloud_files: Vec<CloudFile>,
    /// Codec this trace's video was encoded with.
    ///
    /// Only video-family traces carry one; `None` for scalar/JSON traces, which
    /// have no video to encode. Omitted rather than sent as null, so the body
    /// is unchanged for traces that never had a codec. Held as the enum and
    /// rendered to its wire identifier by `Serialize`, so no codec string is
    /// constructed before the request is encoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codec: Option<LossyVideoCodec>,
    pub daemon_id: String,
}

/// Backend response payload for `POST /traces/batch-register`.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct BatchRegisterResponse {
    /// Traces the backend accepted, with a multipart upload for each file, or
    /// with the GCS resumable session URIs the daemon should PUT chunks to.
    #[serde(default)]
    pub registered_traces: Vec<RegisteredTrace>,
    /// Traces the backend rejected, with a per-trace error message.
    #[serde(default)]
    pub failed_traces: Vec<FailedTrace>,
}

/// One successful entry in the batch-register response.
#[derive(Debug, Clone, Deserialize)]
pub struct RegisteredTrace {
    /// Trace identifier accepted by the backend.
    pub trace_id: String,
    /// Map of `cloud_file.filepath → resumable session URI`. Optional because
    /// the backend may omit the field when the trace has no upload targets
    /// (e.g. a metadata-only trace).
    #[serde(default)]
    pub upload_session_uris: BTreeMap<String, String>,
    /// The multipart upload started for each of the trace's files.
    #[serde(default)]
    pub uploads: Vec<FileUpload>,
}

/// A multipart upload the backend started for one file.
#[derive(Debug, Clone, Deserialize)]
pub struct FileUpload {
    /// Path inside the trace's cloud directory, as registered.
    pub filepath: String,
    /// Backend ID of the upload.
    pub upload_id: String,
    /// Size of every part except the last.
    pub part_size_bytes: u64,
    /// Presigned PUT URL of each of the first parts, by part number.
    #[serde(default)]
    pub part_urls: HashMap<u32, String>,
    /// Presigned POST URL that completes the upload.
    pub complete_url: String,
}

/// One failed entry in the batch-register response.
#[derive(Debug, Clone, Deserialize)]
pub struct FailedTrace {
    /// Trace identifier the backend rejected.
    pub trace_id: String,
    /// Optional human-readable error message.
    #[serde(default)]
    pub error: Option<String>,
}

/// Response for `GET /recording/{rec}/resumable_upload_url`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResumableUploadUrlResponse {
    /// Fresh resumable session URI.
    pub url: String,
}

/// Parts of one upload to sign, in a `POST /v2/org/{org}/uploads/parts` body.
#[derive(Debug, Clone, Serialize)]
pub struct UploadPartsRequest {
    /// Backend ID of the upload.
    pub upload_id: String,
    /// Numbers of the parts to sign, from 1 to 10,000.
    pub part_numbers: Vec<u32>,
}

/// Response for `POST /v2/org/{org}/uploads/parts`.
#[derive(Debug, Clone, Deserialize)]
pub struct UploadPartsResponse {
    /// Uploads that can still receive parts.
    pub uploads: Vec<UploadParts>,
    /// Uploads the backend no longer holds. Their files must start again.
    pub missing_upload_ids: Vec<String>,
}

/// Part URLs of one upload.
#[derive(Debug, Clone, Deserialize)]
pub struct UploadParts {
    /// Backend ID of the upload.
    pub upload_id: String,
    /// Presigned PUT URL of each requested part, by part number.
    pub part_urls: HashMap<u32, String>,
}

/// Response for `POST /recording/start`.
#[derive(Debug, Clone, Deserialize)]
pub struct RecordingStartResponse {
    /// Backend-minted cloud `recording_id`.
    pub id: String,
}

/// Response for `POST /org/{org}/robots`, the robot upsert.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct RobotRegistrationResponse {
    /// The backend's robot id.
    pub robot_id: String,
    /// Whether the robot already has a URDF package.
    pub has_urdf: bool,
}

/// An organisation the account is a member of, as `/org-management/my-orgs`
/// lists it.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct OrgSummary {
    /// The organisation's id.
    pub id: String,
    /// Its name.
    pub name: String,
}

/// The fields of a backend dataset the daemon needs.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DatasetSummary {
    /// The backend's dataset id.
    pub id: String,
    /// Whether the dataset is shared.
    pub is_shared: bool,
}

/// Status value for the per-trace batch update API. Matches the wire enum
/// `RecordingDataTraceStatus` in `neuracore_types`.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum TraceStatusValue {
    /// Trace has been queued for upload.
    #[serde(rename = "QUEUED")]
    Queued,
    /// Upload of this trace has started.
    #[serde(rename = "UPLOAD_STARTED")]
    UploadStarted,
    /// Upload of this trace has completed.
    #[serde(rename = "UPLOAD_COMPLETE")]
    UploadComplete,
}

/// One per-trace update inside a batch-update request body.
///
/// Fields are `Option`-wrapped and skipped when null so the wire body only
/// carries fields the caller actually wants to change.
#[derive(Debug, Clone, Serialize, Default)]
pub struct TraceStatusUpdate {
    /// Lifecycle status.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<TraceStatusValue>,
    /// Bytes uploaded so far.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uploaded_bytes: Option<i64>,
    /// Total bytes once finalised.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<i64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_register_body_matches_python_layout() {
        let request = RegisterTraceRequest {
            recording_id: "rec-1".to_string(),
            data_type: "RGB_IMAGES".to_string(),
            trace_id: "trace-1".to_string(),
            cloud_files: vec![CloudFile {
                filepath: "rgb/cam_0/lossy.mp4".to_string(),
                content_type: "video/mp4".to_string(),
            }],
            codec: Some(LossyVideoCodec::H264MediumLossyOnly),
            daemon_id: "daemon-1".to_string(),
        };
        let body = serde_json::to_value(serde_json::json!({"traces": [request]})).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "traces": [{
                    "recording_id": "rec-1",
                    "data_type": "RGB_IMAGES",
                    "trace_id": "trace-1",
                    "cloud_files": [{
                        "filepath": "rgb/cam_0/lossy.mp4",
                        "content_type": "video/mp4"
                    }],
                    "codec": "h264_medium",
                    "daemon_id": "daemon-1"
                }]
            })
        );
    }

    #[test]
    fn batch_register_body_omits_absent_codec() {
        // A scalar trace has no video and so no codec. The field must vanish from
        // the body rather than serialising as null, leaving the pre-codec wire
        // shape byte-identical for traces that never had one.
        let request = RegisterTraceRequest {
            recording_id: "rec-1".to_string(),
            data_type: "JOINT_POSITIONS".to_string(),
            trace_id: "trace-2".to_string(),
            cloud_files: vec![CloudFile {
                filepath: "JOINT_POSITIONS/arm0/trace.json".to_string(),
                content_type: "application/json".to_string(),
            }],
            codec: None,
            daemon_id: "daemon-1".to_string(),
        };
        let body = serde_json::to_value(&request).unwrap();
        assert!(
            body.get("codec").is_none(),
            "codec must be omitted entirely when absent, got {body}"
        );
    }

    #[test]
    fn trace_status_update_strips_unset_fields() {
        let update = TraceStatusUpdate {
            status: Some(TraceStatusValue::UploadComplete),
            uploaded_bytes: Some(42),
            total_bytes: None,
        };
        let json = serde_json::to_value(&update).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"status": "UPLOAD_COMPLETE", "uploaded_bytes": 42})
        );
    }

    #[test]
    fn batch_register_response_round_trips() {
        let body = serde_json::json!({
            "registered_traces": [{
                "trace_id": "trace-1",
                "upload_session_uris": {"rgb/cam_0/lossy.mp4": "https://upload.example/1"}
            }],
            "failed_traces": [{
                "trace_id": "trace-2",
                "error": "bad cloud file"
            }]
        });
        let response: BatchRegisterResponse = serde_json::from_value(body).unwrap();
        assert_eq!(response.registered_traces.len(), 1);
        assert_eq!(response.registered_traces[0].trace_id, "trace-1");
        assert_eq!(
            response.registered_traces[0]
                .upload_session_uris
                .get("rgb/cam_0/lossy.mp4")
                .map(String::as_str),
            Some("https://upload.example/1")
        );
        assert_eq!(response.failed_traces[0].trace_id, "trace-2");
    }

    #[test]
    fn batch_register_response_reads_multipart_uploads() {
        let body = serde_json::json!({
            "registered_traces": [{
                "trace_id": "trace-1",
                "uploads": [{
                    "filepath": "rgb/cam_0/lossy.mp4",
                    "upload_id": "upload-1",
                    "part_size_bytes": 16_777_216,
                    "part_urls": {"1": "https://storage.test/part-1"},
                    "complete_url": "https://storage.test/complete"
                }]
            }],
            "failed_traces": [{
                "trace_id": "trace-2",
                "error": "bad cloud file"
            }],
            "expected_trace_count": 2
        });
        let response: BatchRegisterResponse = serde_json::from_value(body).unwrap();
        assert_eq!(response.registered_traces.len(), 1);
        assert_eq!(response.registered_traces[0].trace_id, "trace-1");
        let upload = &response.registered_traces[0].uploads[0];
        assert_eq!(
            (
                upload.filepath.as_str(),
                upload.upload_id.as_str(),
                upload.part_size_bytes
            ),
            ("rgb/cam_0/lossy.mp4", "upload-1", 16_777_216)
        );
        assert_eq!(
            upload.part_urls,
            HashMap::from([(1, "https://storage.test/part-1".to_string())])
        );
        assert_eq!(upload.complete_url, "https://storage.test/complete");
        assert_eq!(response.failed_traces[0].trace_id, "trace-2");
    }

    #[test]
    fn upload_parts_response_reads_numbered_part_urls() {
        let body = serde_json::json!({
            "uploads": [{
                "upload_id": "upload-1",
                "part_urls": {"3": "https://store.example/3"},
                "uploaded_parts": [1, 2]
            }],
            "missing_upload_ids": ["upload-2"]
        });
        let response: UploadPartsResponse = serde_json::from_value(body).unwrap();
        let upload = &response.uploads[0];
        assert_eq!(
            upload.part_urls.get(&3).map(String::as_str),
            Some("https://store.example/3")
        );
        assert_eq!(response.missing_upload_ids, vec!["upload-2"]);
    }
}
