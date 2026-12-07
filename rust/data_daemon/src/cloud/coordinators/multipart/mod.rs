//! Multipart upload of one file. Parts that are not saved yet are PUT in
//! order to presigned URLs, and the ETag of each part is saved. The upload is
//! then completed with the saved parts and the CRC32C of the store is compared
//! with the CRC32C of the file.

mod complete;
mod parts;
mod retry;
mod store_response;
#[cfg(test)]
mod test_support;

use std::collections::btree_map::Entry;
use std::sync::Arc;
use std::time::Instant;

use tokio::fs::File;
use tokio::io::AsyncReadExt;

use self::complete::complete_upload;
use self::parts::{FilePart, PartTracker, READ_BUFFER_BYTES};
use super::status::StatusUpdate;
use crate::api::ApiClient;
use crate::state::{
    DaemonEvent, EventBus, MultipartUpload, SqliteStateStore, StateStore, TraceRecord,
    TraceWriteHandle,
};

/// Most parts one multipart upload can have.
const MAX_PARTS: u64 = 10_000;

/// `bytes_uploaded` is saved every Nth part and when the file finishes. Resume
/// uses the saved parts, not this value.
const PROGRESS_PERSIST_EVERY_PARTS: u32 = 4;

/// Why [`upload_one_file_multipart`] gave up.
pub(crate) enum MultipartUploadError {
    /// Transient or unclassified: the caller rolls the trace back to `retrying`.
    Retry(String),
    /// The upload cannot complete with the file's bytes: the store no longer
    /// holds it, does not accept the saved parts, or completed it with another
    /// or no CRC32C. The caller restarts the trace's uploads.
    UploadMissing(String),
    /// The file needs more than [`MAX_PARTS`] parts: the caller fails the trace.
    TooManyParts(String),
}

impl From<String> for MultipartUploadError {
    fn from(message: String) -> Self {
        MultipartUploadError::Retry(message)
    }
}

/// Publishes the progress of one file's parts and saves it every
/// [`PROGRESS_PERSIST_EVERY_PARTS`] parts.
pub(crate) struct PartProgress<'a> {
    bus: &'a EventBus,
    status_tx: &'a tokio::sync::mpsc::UnboundedSender<StatusUpdate>,
    trace_writer: &'a TraceWriteHandle,
    recording_index: i64,
    trace_id: &'a str,
    total_bytes: u64,
    parts_since_persist: u32,
    last_persisted_offset: u64,
}

impl<'a> PartProgress<'a> {
    pub(crate) fn new(
        bus: &'a EventBus,
        status_tx: &'a tokio::sync::mpsc::UnboundedSender<StatusUpdate>,
        trace_writer: &'a TraceWriteHandle,
        trace: &'a TraceRecord,
    ) -> Self {
        Self {
            bus,
            status_tx,
            trace_writer,
            recording_index: trace.recording_index,
            trace_id: &trace.trace_id,
            total_bytes: 0,
            parts_since_persist: 0,
            last_persisted_offset: 0,
        }
    }

    fn part_sent(&mut self, offset: u64) {
        self.bus.publish(DaemonEvent::UploadProgress {
            trace_id: self.trace_id.to_string(),
            recording_index: self.recording_index,
            bytes_uploaded: offset as i64,
            total_bytes: Some(self.total_bytes as i64),
        });
        let _ = self.status_tx.send(StatusUpdate::in_progress(
            self.recording_index,
            self.trace_id.to_string(),
            offset as i64,
        ));
        // Persist the rolling progress on a coarse cadence (not every part):
        // the in-memory bus/status updates above are debounced downstream, and
        // only the SQLite write contends on the shared write_guard.
        self.parts_since_persist += 1;
        if self.parts_since_persist >= PROGRESS_PERSIST_EVERY_PARTS {
            self.trace_writer
                .upload_progress(self.trace_id, offset as i64);
            self.parts_since_persist = 0;
            self.last_persisted_offset = offset;
        }
    }

    /// Persist the final offset when the last saved offset is behind it.
    fn finish(&self, offset: u64) {
        if offset != self.last_persisted_offset {
            self.trace_writer
                .upload_progress(self.trace_id, offset as i64);
        }
    }
}

pub(crate) async fn upload_one_file_multipart(
    store: &Arc<SqliteStateStore>,
    client: &Arc<ApiClient>,
    mut progress: PartProgress<'_>,
    org_id: &str,
    local_path: &std::path::Path,
    cloud_filepath: &str,
    upload: &MultipartUpload,
) -> Result<(), MultipartUploadError> {
    let total_bytes = tokio::fs::metadata(local_path)
        .await
        .map_err(|error| format!("stat {} failed: {error}", local_path.display()))?
        .len();
    let part_size = upload.part_size_bytes;
    let part_count = total_bytes.div_ceil(part_size).max(1);
    if part_count > MAX_PARTS {
        return Err(MultipartUploadError::TooManyParts(format!(
            "{} is {total_bytes} bytes, which needs {part_count} parts of {part_size} bytes; \
             an upload holds at most {MAX_PARTS} parts",
            local_path.display()
        )));
    }
    progress.total_bytes = total_bytes;
    let trace_id = progress.trace_id;
    let mut saved = store
        .get_uploaded_parts(trace_id, cloud_filepath)
        .await
        .map_err(|error| format!("failed to load the uploaded parts: {error}"))?;
    let mut file = File::open(local_path)
        .await
        .map_err(|error| format!("open {} failed: {error}", local_path.display()))?;
    let next_part = saved.keys().next_back().map_or(1, |last| last + 1);
    let mut parts = PartTracker {
        client,
        org_id,
        upload_id: &upload.upload_id,
        part_count: part_count as u32,
        file: FileLabel {
            recording_index: progress.recording_index,
            trace_id,
            cloud_filepath,
        },
        urls: upload
            .active_part_url
            .iter()
            .map(|url| (next_part, url.clone()))
            .collect(),
    };

    tracing::info!(
        trace_id,
        path = %local_path.display(),
        bytes = total_bytes,
        parts = part_count,
        saved_parts = saved.len(),
        "starting file upload"
    );
    let upload_started = Instant::now();
    let mut crc: u32 = 0;
    let mut offset: u64 = 0;
    for part_number in 1..=parts.part_count {
        let part_len = part_size.min(total_bytes - offset) as usize;
        // The CRC includes the saved parts.
        crc = append_crc32c(&mut file, part_len, crc)
            .await
            .map_err(|error| format!("read {} failed: {error}", local_path.display()))?;
        if let Entry::Vacant(unsaved) = saved.entry(part_number) {
            let part = FilePart {
                path: local_path,
                offset,
                len: part_len,
            };
            let etag = parts.send(part_number, part).await?;
            let next_part_url = parts.urls.get(&(part_number + 1)).map(String::as_str);
            store
                .save_uploaded_part(trace_id, cloud_filepath, part_number, &etag, next_part_url)
                .await
                .map_err(|error| format!("failed to save part {part_number}: {error}"))?;
            unsaved.insert(etag);
        }
        offset += part_len as u64;
        progress.part_sent(offset);
    }
    progress.finish(offset);

    let server_crc = complete_upload(client, &upload.complete_url, &saved, &parts.file).await?;
    if server_crc != crc {
        return Err(MultipartUploadError::UploadMissing(format!(
            "crc32c mismatch for {}: local={crc:#010x} server={server_crc:#010x}",
            local_path.display()
        )));
    }
    tracing::info!(
        trace_id,
        path = %local_path.display(),
        bytes = total_bytes,
        elapsed_ms = upload_started.elapsed().as_millis(),
        "file upload complete"
    );
    Ok(())
}

/// Reads the next `len` bytes of `file` and appends them to `crc`.
async fn append_crc32c(file: &mut File, mut len: usize, mut crc: u32) -> std::io::Result<u32> {
    let mut buffer = vec![0u8; READ_BUFFER_BYTES.min(len)];
    while len > 0 {
        let chunk = &mut buffer[..READ_BUFFER_BYTES.min(len)];
        file.read_exact(chunk).await?;
        crc = crc32c::crc32c_append(crc, chunk);
        len -= chunk.len();
    }
    Ok(crc)
}

/// The file a part belongs to, for logs and performance events.
struct FileLabel<'a> {
    recording_index: i64,
    trace_id: &'a str,
    cloud_filepath: &'a str,
}
