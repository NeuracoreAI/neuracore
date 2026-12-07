// The crate-level docs link to the producer's private `#[pyfunction]` entry
// points and internal modules. CI builds docs with `--document-private-items`,
// so those links resolve; silence the lint that flags them as private.
#![allow(rustdoc::private_intra_doc_links)]

//! PyO3 producer client for the Neuracore data daemon — a *thin shipper*.
//!
//! This crate ships as `neuracore.data_daemon._data_bridge` inside the
//! Python wheel. It knows nothing about recordings: it publishes
//! source/sensor/timestamp-tagged data and three fire-and-forget lifecycle
//! events, and the daemon decides which recording (if any) each datum belongs
//! to. There is no trace registry, no per-frame sequence numbers, and no
//! recording identity on the wire.
//!
//! The surface the SDK's logging layer drives, all keyed by the
//! [`RecordingSource`]: a live robot instance, or one item of an import session.
//!
//! - [`start_recording`] / [`stop_recording`] / [`cancel_recording`] publish
//!   one lifecycle envelope each, carrying the lifecycle wall-clock
//!   `*_at_ns`.
//! - [`log_joints`] / [`log_json`] publish data envelopes tagged with the
//!   sensor `(data_type, sensor_name)` and capture `timestamp_us`.
//! - [`log_frame`] spools raw RGB into per-`(source, sensor)` NUT chunk files
//!   under a recording-independent inbox and announces each finished chunk
//!   with [`VideoChunkReady`](data_daemon_shared::Envelope::VideoChunkReady); the
//!   daemon buckets the chunk into a recording by its frame timestamps,
//!   relinks the NUT under that recording, and transcodes it.
//!
//! ## Module layout
//!
//! This file is a thin PyO3 façade: the `#[pyfunction]` wrappers do argument
//! validation, release the GIL, and delegate into the submodules.
//!
//! - [`paths`] — filesystem layout shared with the daemon (recordings root,
//!   spool paths, `(source, sensor)` stream keys).
//! - [`publisher`] — per-thread iceoryx2 publisher state, fork safety, the
//!   synchronous `publish`, and the background data-publisher thread.
//! - [`writer`] — the background video-writer thread, the in-progress
//!   video-chunk registry, and chunk seal/announce/flush logic.
//! - [`query`] — the producer's request-response calls to the daemon:
//!   readiness, version, and recording state.
//! - [`recording_state_cache`] — per-source recording state, cached from the daemon
//!   so the log path and the state readers work without an IPC round trip.
//! - [`nut_writer`] — minimal NUT-container muxer for raw RGB video.

pub mod nut_writer;

mod depth;
mod paths;
mod publisher;
mod query;
mod recording_state_cache;
mod writer;

use data_daemon_shared::{
    DatasetSpec, Envelope, FrameCalibration, FrameDtype, RegistryReply, RegistryRequest,
    RobotPackageSpec, RobotSpec, RowState, RowStatus, Source, NANOSECONDS_PER_MICROSECOND,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::publisher::{flush_published_data, now_ns, publish, publisher_tx, PublishMsg};
use crate::query::{
    daemon_status as daemon_status_impl, daemon_version as daemon_version_impl,
    registry as registry_impl, registry_once as registry_once_impl,
    wait_until_ready as wait_until_ready_impl,
};
use crate::writer::{note_video_activity, writer_queue, FrameJob, StreamKey, WriterMsg};

/// Who a recording and its data belong to, as the SDK hands it to every native
/// call. Built once per recording context and passed by reference, so the log
/// path never re-validates or rebuilds it.
#[pyclass(frozen, eq, hash, module = "neuracore.data_daemon._data_bridge")]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RecordingSource(Source);

#[pymethods]
impl RecordingSource {
    #[staticmethod]
    fn robot_instance(robot_index: i64, instance: i64) -> Self {
        Self(Source::robot_instance(robot_index, instance))
    }

    #[staticmethod]
    fn import_item(import_session_id: &str, item_key: &str, attempt: &str) -> PyResult<Self> {
        if import_session_id.is_empty() || item_key.is_empty() || attempt.is_empty() {
            return Err(PyValueError::new_err(
                "import_session_id, item_key and attempt must not be empty",
            ));
        }
        Ok(Self(Source::import_item(
            import_session_id,
            item_key,
            attempt,
        )))
    }

    fn __repr__(&self) -> String {
        format!("RecordingSource({})", self.0)
    }
}

/// Announce that a recording has started for a source. Fire-and-forget: the
/// daemon opens a window and owns all recording identity.
///
/// The producer stamps the window's lower bound on the publish clock
/// (`publish_timestamp_ns`, always wall-clock now) — that, never the caller's
/// timestamp, is what the daemon uses for window membership, so a synthetic
/// capture time can't shift the window or clip data. Separately, the recording's
/// *capture* timestamp (`timestamp_us` when supplied, else the publish time) is
/// what the daemon stores as the row's start and POSTs as the backend
/// `start_time`. The capture timestamp is returned because it is what tells
/// this recording apart from its predecessor before either has a cloud id.
///
/// An import-item source makes the recording an import of that session item,
/// and must carry the organization the import was started in; a robot source
/// must not, since its organization is its robot row's.
#[pyfunction]
#[pyo3(signature = (source, robot_name, dataset_index, dataset_name, timestamp_us, import_org_id = None))]
fn start_recording(
    py: Python<'_>,
    source: &RecordingSource,
    robot_name: Option<String>,
    dataset_index: Option<i64>,
    dataset_name: Option<String>,
    timestamp_us: Option<i64>,
    import_org_id: Option<String>,
) -> PyResult<i64> {
    let source = &source.0;
    check_import_org(source, import_org_id.as_deref()).map_err(PyValueError::new_err)?;
    py.detach(|| -> PyResult<i64> {
        let publish_timestamp_ns = now_ns();
        // Caller-supplied capture time, mirroring the `log_*` timestamp default
        // (publish clock when omitted). Decoupled from the window boundary.
        let capture_timestamp_us =
            timestamp_us.unwrap_or(publish_timestamp_ns / NANOSECONDS_PER_MICROSECOND);
        publish(&Envelope::StartRecording {
            source: source.clone(),
            robot_name,
            dataset_index,
            dataset_name,
            publish_timestamp_ns,
            timestamp_us: capture_timestamp_us,
            import_org_id,
        })?;
        // The daemon stores this exact value as the recording's start, so this
        // process now holds the same identity a refresh would fetch — a
        // recording bracketed here needs no query at all.
        recording_state_cache::note_local_start(source, capture_timestamp_us);
        // The writer is deliberately not told where the window opened: a chunk
        // may span the boundary, and the daemon splits it per frame.
        Ok(capture_timestamp_us)
    })
}

fn check_import_org(source: &Source, import_org_id: Option<&str>) -> Result<(), &'static str> {
    match (source.is_import(), import_org_id) {
        (true, Some(org_id)) if !org_id.is_empty() => Ok(()),
        (true, _) => Err("an import recording needs the organization it was started in"),
        (false, Some(_)) => Err("a robot recording takes its organization from its robot"),
        (false, None) => Ok(()),
    }
}

/// Log one scalar sample for each of several joints captured at the same
/// instant, packed into one `BatchedData` envelope.
///
/// **Flattened transfer:** the joint names arrive as a single `\0`-joined
/// string and the values as one flat list, so the GIL-held cost is one string
/// copy plus one `Vec<f64>` extraction. The previous `Vec<(String, f64)>`
/// signature made PyO3 extract N `(name, value)` tuples — N allocations + N
/// downcasts under the GIL — which dominated this call at high joint counts
/// (~1000 joints ≈ 2 ms). The names are split and zipped with the values on the
/// publisher thread, off this path.
#[pyfunction]
#[pyo3(signature = (source, data_type, names, values, timestamp_us))]
fn log_joints(
    py: Python<'_>,
    source: &RecordingSource,
    data_type: &str,
    names: &str,
    values: Vec<f64>,
    timestamp_us: i64,
) -> PyResult<()> {
    if data_type.is_empty() {
        return Err(PyValueError::new_err("data_type must not be empty"));
    }
    if values.is_empty() {
        return Ok(());
    }
    let source = source.0.clone();
    let data_type = data_type.to_string();
    let joined_names = names.to_string();
    py.detach(move || {
        // Stamp the window-routing clock at enqueue (inside the recording
        // window). The publisher thread splits the names, zips them with the
        // values, serialises, and publishes the `BatchedData`, keeping that work
        // — and the synchronous IPC publish, which can briefly block on a full
        // commands buffer — off this call.
        let publish_timestamp_ns = now_ns();
        let _ = publisher_tx().send(PublishMsg::Joint {
            source,
            data_type,
            joined_names,
            values,
            timestamp_us,
            publish_timestamp_ns,
        });
    });
    Ok(())
}

// A distinct type (rather than a bare `PyRuntimeError`, which `log_frame` also
// raises for an unrelated failure below) so callers can retry on this specific
// condition without inspecting the message. Subclasses `RuntimeError` so
// existing broad catches still work.
pyo3::create_exception!(
    _data_bridge,
    LoggingStalledError,
    PyRuntimeError,
    "The daemon is not draining its on-disk spool backlog fast enough to admit a frame."
);

/// Log one video frame for a camera. The frame is appended to the
/// `(source, sensor)` in-progress NUT chunk under the inbox; when the chunk
/// crosses the chunk-flush threshold a [`Envelope::VideoChunkReady`] is
/// published.
///
/// `dtype` is the Python-facing wire label (`image.dtype.name`): `"uint8"`
/// for RGB24 frames and `"uint16"` for 2D depth frames in sensor units, which
/// also take `depth_scale_m` (metres per unit). It is parsed once, here, at the native
/// boundary; every internal Rust component downstream works with the strongly
/// typed [`FrameDtype`].
#[pyfunction]
#[pyo3(signature = (source, data_type, name, width, height, dtype, payload, timestamp_us, depth_scale_m = None, intrinsics = None, extrinsics = None))]
#[allow(clippy::too_many_arguments)]
fn log_frame(
    py: Python<'_>,
    source: &RecordingSource,
    data_type: &str,
    name: &str,
    width: u32,
    height: u32,
    dtype: &str,
    payload: PyBuffer<u8>,
    timestamp_us: i64,
    depth_scale_m: Option<f64>,
    intrinsics: Option<Vec<f32>>,
    extrinsics: Option<Vec<f32>>,
) -> PyResult<()> {
    if data_type.is_empty() || name.is_empty() {
        return Err(PyValueError::new_err(
            "data_type and name must not be empty",
        ));
    }
    let frame_dtype =
        parse_frame_dtype(data_type, dtype, depth_scale_m).map_err(PyValueError::new_err)?;
    let calibration =
        parse_frame_calibration(intrinsics, extrinsics).map_err(PyValueError::new_err)?;
    let actual_bytes = payload.item_count();
    validate_frame_payload(frame_dtype, width, height, actual_bytes)
        .map_err(PyValueError::new_err)?;
    if !payload.is_c_contiguous() {
        return Err(PyValueError::new_err(
            "video frame buffer must be C-contiguous",
        ));
    }
    // Resolve the recordings root *here*, on the GIL, before copying the frame
    // or handing it to the writer thread. Video is the only path that needs the
    // root (it spools NUT chunks under it), so a host with no `$HOME` and no
    // `NEURACORE_DAEMON_RECORDINGS_ROOT` fails this call with a clear Python
    // error rather than the writer thread spooling somewhere the daemon never
    // looks (silent data loss) or panicking across the FFI boundary.
    crate::paths::recordings_root()
        .map_err(|message| PyRuntimeError::new_err(message.to_string()))?;

    // SAFETY: PyO3 holds the GIL here, the buffer is validated `u8` and
    // C-contiguous, the length comes from `PyBuffer::item_count`, and we only
    // read. The frame is owned by the caller's numpy array, which may be reused
    // the instant this call returns, so we *copy* it into the job under the GIL
    // (as the buffer protocol requires).
    let data = unsafe {
        std::slice::from_raw_parts(payload.buf_ptr() as *const u8, actual_bytes).to_vec()
    };

    let job = FrameJob {
        stream: StreamKey {
            source: source.0.clone(),
            data_type: data_type.to_string(),
            sensor_name: name.to_string(),
        },
        width,
        height,
        dtype: frame_dtype,
        // Stamped on the caller's thread while the owning recording is open,
        // not on the writer thread, which may reach the frame after the stop.
        publish_ns: now_ns(),
        timestamp_us,
        calibration,
        data,
    };

    // Hand off to the writer with the GIL released: enqueuing only blocks under
    // sustained overload (the byte caps), and blocking there while holding the
    // GIL would stall every Python thread in the process. A frame that cannot be
    // admitted before the spool-stall window elapses surfaces as an error rather
    // than being silently dropped, so the caller learns the daemon has stalled.
    py.detach(move || {
        note_video_activity(&job.stream.source, job.publish_ns);
        writer_queue().push(WriterMsg::Frame(Box::new(job)))
    })
    .map_err(|_| {
        LoggingStalledError::new_err(
            "video logging stalled: the data daemon is not draining the spool \
             backlog (frame rejected after 1s of backpressure); see \
             https://github.com/NeuracoreAI/neuracore/blob/main/docs/diagnosing_backpressure.md",
        )
    })?;
    Ok(())
}

/// Log one JSON sample for any non-joint, non-video data type, delivered
/// verbatim as a `Data` envelope.
///
/// `data_type` is an opaque wire label and `payload` is already-serialized
/// bytes, so this is the generic single-sample path: scalars, poses, gripper
/// amounts, language, point clouds and any future JSON type all flow through
/// here unchanged. The daemon classifies the label downstream
/// (see `content_type_for`); it imposes no allowlist.
#[pyfunction]
#[pyo3(signature = (source, data_type, name, payload, timestamp_us))]
fn log_json(
    py: Python<'_>,
    source: &RecordingSource,
    data_type: &str,
    name: &str,
    payload: &[u8],
    timestamp_us: i64,
) -> PyResult<()> {
    if data_type.is_empty() || name.is_empty() {
        return Err(PyValueError::new_err(
            "data_type and name must not be empty",
        ));
    }
    let source = source.0.clone();
    let data_type = data_type.to_string();
    let name = name.to_string();
    let owned_payload = payload.to_vec();
    py.detach(move || {
        // Stamp the window-routing clock at enqueue; the publisher thread
        // publishes the `Data` envelope off this call (see [`PublishMsg::Json`]).
        let publish_timestamp_ns = now_ns();
        let _ = publisher_tx().send(PublishMsg::Json {
            source,
            data_type,
            sensor_name: name,
            payload: owned_payload,
            timestamp_us,
            publish_timestamp_ns,
        });
    });
    Ok(())
}

/// Stamp the window's upper bound, drain the data publisher, then publish one
/// `StopRecording`.
///
/// The bound is stamped when the stop is asked for, before the drain, so a
/// slow drain (a daemon too busy to read) cannot pull data logged after this
/// call into the recording. The drain then puts the recording's joint/JSON
/// tail on the wire, and only then is the stop published. The writer's tail
/// video chunks are *not* sealed here — [`flush_source`] does that, and every
/// caller must invoke it straight after this call.
///
/// The stop goes out BEFORE the writer flush barrier because it shares the
/// calling thread's publisher with `StartRecording`: sending it first is what
/// keeps the daemon from seeing this stop after the next recording's start.
/// Late tail chunks still route into the just-closed window, via the daemon's
/// holdback and the `SourceFlushed` marker.
///
/// The producer stamps the window's upper bound on the publish clock here
/// (`publish_timestamp_ns`, wall-clock now on entry), so the whole
/// publish clock is owned by the producer (consistent with the data
/// envelopes). The recording's *capture* stop time (`timestamp_us` when
/// supplied, else the publish time) is separate: it is stored as the row's
/// stop and POSTed as the backend `end_time`, never used for window
/// membership.
#[pyfunction]
#[pyo3(signature = (source, timestamp_us = None, tags = Vec::new()))]
fn stop_recording(
    py: Python<'_>,
    source: &RecordingSource,
    timestamp_us: Option<i64>,
    tags: Vec<String>,
) -> PyResult<()> {
    let source = &source.0;
    py.detach(|| -> PyResult<()> {
        // `log_joint_*` / `log_json` only hand their envelope to the background
        // publisher thread's unbounded queue, which nothing drains at process
        // exit — so the recording's samples are only durable once the drain
        // returns. Draining before the stop (rather than after) also puts them
        // ahead of it on the wire, so they never depend on the daemon's
        // closing-window retention to be routed.
        //
        // Ordering with the stop below is unaffected: data rides the background
        // publisher's port, while `StartRecording`/`StopRecording` share the
        // calling thread's own publisher and stay in program order on it.
        let publish_timestamp_ns = stamp_stop_bound_then_drain(flush_published_data);
        // Caller-supplied capture time, mirroring the `log_*` timestamp default
        // (publish clock when omitted). Decoupled from the window boundary.
        let capture_timestamp_us =
            timestamp_us.unwrap_or(publish_timestamp_ns / NANOSECONDS_PER_MICROSECOND);
        // Publish `StopRecording` FIRST, from THIS (the calling) thread's
        // publisher — the same port as `StartRecording`. Publishing before the
        // (possibly slow) flush barrier keeps consecutive recordings' start/stop
        // boundaries strictly ordered: the stop can never be reordered behind
        // the next recording's `StartRecording` on this thread.
        publish(&Envelope::StopRecording {
            source: source.clone(),
            publish_timestamp_ns,
            timestamp_us: capture_timestamp_us,
            tags,
        })?;
        recording_state_cache::note_local_end(source);
        // Split from [`flush_source`] so the caller can close its logging gate
        // in between, rather than after a backlog-length barrier.
        Ok(())
    })
}

/// Stamp a recording's stop bound, then run `drain_queued_data`; returns the stamp.
fn stamp_stop_bound_then_drain(drain_queued_data: impl FnOnce() -> bool) -> i64 {
    let stop_bound_ns = now_ns();
    drain_queued_data();
    stop_bound_ns
}

/// Run the writer's stop barrier for a source: drain every frame still queued
/// for it (FIFO), seal and announce the tail chunks, publish the
/// `SourceFlushed` marker, and drain the data publisher's queue onto the wire.
///
/// Mandatory after [`stop_recording`] — the tail chunks are sealed nowhere
/// else. Blocking, so once it returns a process exit cannot lose them; the
/// daemon's holdback and the `SourceFlushed` marker route them into the
/// just-closed window. Idempotent.
#[pyfunction]
fn flush_source(py: Python<'_>, source: &RecordingSource) -> PyResult<()> {
    let source = source.0.clone();
    py.detach(|| {
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        // Control messages bypass the frame caps, so this never blocks or stalls.
        let _ = writer_queue().push(WriterMsg::FlushSource {
            source,
            ack: ack_tx,
        });
        let _ = ack_rx.recv();
        // The writer announces its sealed tail chunks by pushing `Announce`
        // onto the data publisher's queue, so the ack above means spooled and
        // queued, not published. Drain once more to put them on the wire.
        flush_published_data();
    });
    Ok(())
}

/// Cancel a recording — drop the source's in-progress chunk state without
/// flushing (the daemon's cancel handler removes the relinked artefacts and
/// the recovery sweep reclaims any spooled NUTs).
///
/// A cancel is a recording stop that discards data, so it carries the same
/// capture `timestamp_us` as `stop_recording` (the caller's value, else the
/// publish clock); the daemon stores it as the row's stop and POSTs it as the
/// backend `end_time`.
#[pyfunction]
#[pyo3(signature = (source, timestamp_us = None))]
fn cancel_recording(
    py: Python<'_>,
    source: &RecordingSource,
    timestamp_us: Option<i64>,
) -> PyResult<()> {
    let source = &source.0;
    py.detach(|| -> PyResult<()> {
        let capture_timestamp_us =
            timestamp_us.unwrap_or_else(|| now_ns() / NANOSECONDS_PER_MICROSECOND);
        // Barrier on the writer: it drains any frames still queued for this
        // source (FIFO) and drops the in-progress chunk state without announcing
        // it, then acks. Block until acked so the cancel is ordered after those
        // frames and no late chunk for this recording is announced.
        let (ack_tx, ack_rx) = std::sync::mpsc::channel();
        // Control messages bypass the frame caps, so this never blocks or stalls.
        let _ = writer_queue().push(WriterMsg::DropSource {
            source: source.clone(),
            ack: ack_tx,
        });
        let _ = ack_rx.recv();
        // Publish `CancelRecording` from THIS (the calling) thread's publisher,
        // ordered with Start/Stop on the same port (see the writer module note).
        publish(&Envelope::CancelRecording {
            source: source.clone(),
            timestamp_us: capture_timestamp_us,
        })?;
        recording_state_cache::note_local_end(source);
        Ok(())
    })
}

/// Build a frame's calibration from flattened row-major matrices.
///
/// Intrinsics must hold 9 values (3x3) and extrinsics 16 values (4x4).
fn parse_frame_calibration(
    intrinsics: Option<Vec<f32>>,
    extrinsics: Option<Vec<f32>>,
) -> Result<FrameCalibration, String> {
    let intrinsics = intrinsics
        .map(|values| {
            <[f32; 9]>::try_from(values.as_slice())
                .map_err(|_| format!("intrinsics must hold 9 values (3x3), got {}", values.len()))
        })
        .transpose()?;
    let extrinsics = extrinsics
        .map(|values| {
            <[f32; 16]>::try_from(values.as_slice())
                .map_err(|_| format!("extrinsics must hold 16 values (4x4), got {}", values.len()))
        })
        .transpose()?;
    Ok(FrameCalibration {
        intrinsics,
        extrinsics,
    })
}

/// Parse a NumPy dtype label and validate it against the declared video type.
///
/// RGB frames must use `uint8`; depth frames must use `uint16` with a positive
/// `depth_scale_m`. Validating the pair at the native
/// boundary prevents incorrectly typed frames from entering the writer and
/// being stored under the wrong trace type.
fn parse_frame_dtype(
    data_type: &str,
    dtype: &str,
    depth_scale_m: Option<f64>,
) -> Result<FrameDtype, String> {
    let frame_dtype = FrameDtype::from_wire_label(dtype, depth_scale_m).ok_or_else(|| {
        if dtype == "uint16" {
            format!(
                "uint16 depth frames need a positive finite depth_scale_m, got {depth_scale_m:?}"
            )
        } else {
            format!(
                "unsupported video frame dtype {dtype:?}; expected one of: \
                 uint8, uint16"
            )
        }
    })?;

    let valid_pair = matches!(
        (data_type, frame_dtype),
        ("RGB_IMAGES", FrameDtype::Rgb8) | ("DEPTH_IMAGES", FrameDtype::DepthU16 { .. })
    );

    if !valid_pair {
        return Err(format!(
            "video data type {data_type:?} is incompatible with dtype {dtype:?}; \
             expected RGB_IMAGES + uint8 or DEPTH_IMAGES + uint16"
        ));
    }

    Ok(frame_dtype)
}

/// A counter this process bumps whenever its source crosses a recording
/// boundary; `None` when no recording is open.
///
/// Cheap enough for the log path: a memory read, never an IPC round trip. It
/// is written by this process's own `start_recording` / `stop_recording`
/// / `cancel_recording` (exactly, at once) and otherwise refreshed off-thread
/// through [`recording_state`], which is what surfaces a recording started
/// from the web or another process.
///
/// Opaque — compare it, do not interpret it, and do not expect it to mean the
/// same thing in another process. A caller that sees it change has crossed a
/// boundary; a caller that sees `None` is either outside a recording or ahead
/// of the first refresh, and must treat both the same.
#[pyfunction]
fn recording_epoch(source: &RecordingSource) -> Option<i64> {
    recording_state_cache::epoch(&source.0)
}

/// Which recording, if any, a source currently has open.
///
/// The daemon holds the only subscription to the backend's org-wide
/// notification stream, so this is how an SDK process learns about a recording
/// it did not itself start or stop.
///
/// Reads the same cache [`recording_epoch`] does, so repeated calls cost a
/// memory read rather than a round trip. Only the first read for a source can
/// block, and only briefly: an entry nothing has answered for is queried on the
/// calling thread with the GIL released.
///
/// Returns `None` for "unknown" — nothing has ever answered for this source —
/// which is never "not recording". An answer is a dict whose `"recording"` is
/// `None` or the recording's `recording_index` / `cloud_recording_id` /
/// `start_timestamp_us`.
#[pyfunction]
#[pyo3(signature = (source, timeout_s))]
fn recording_state<'py>(
    py: Python<'py>,
    source: &RecordingSource,
    timeout_s: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let answer = py.detach(|| recording_state_cache::display(&source.0, timeout_s));
    let Some(recording) = answer else {
        return Ok(None);
    };
    let reply = PyDict::new(py);
    match recording {
        Some(recording) => {
            let live = PyDict::new(py);
            live.set_item("recording_index", recording.recording_index)?;
            live.set_item("cloud_recording_id", recording.recording_id)?;
            live.set_item("start_timestamp_us", recording.start_timestamp_us)?;
            reply.set_item("recording", live)?;
        }
        None => reply.set_item("recording", py.None())?,
    }
    Ok(Some(reply))
}

/// Wait until the Rust daemon answers a side-effect-free IPC health probe.
#[pyfunction]
#[pyo3(signature = (timeout_s))]
fn wait_until_ready(py: Python<'_>, timeout_s: f64) -> PyResult<Option<u32>> {
    py.detach(|| -> PyResult<Option<u32>> { Ok(wait_until_ready_impl(timeout_s)?) })
}

/// Ask the running daemon which neuracore version it was built from.
///
/// Returns `None` when nothing answered within `timeout_s`, which the SDK
/// reads as a daemon older than this query.
#[pyfunction]
#[pyo3(signature = (timeout_s))]
fn daemon_version(py: Python<'_>, timeout_s: f64) -> PyResult<Option<String>> {
    py.detach(|| -> PyResult<Option<String>> { Ok(daemon_version_impl(timeout_s)?) })
}

/// Ask the running daemon what the recordings on this machine are waiting on.
///
/// Returns `None` when nothing answered within `timeout_s`. An answer is a dict
/// with `"connection"` (`"not_checked"`, `"reachable"`, `"unreachable"` or
/// `"offline_profile"`),
/// `"api_key_saved"`, `"org_selected"`, `"waiting"` and `"uploading"` (each a
/// dict of `"recordings"` and `"bytes"` left to upload), `"blocked"` and
/// `"failed"` (lists of dicts of `"reason"`, `"recordings"`,
/// `"deleted_within_seconds"`: the daemon deletes all of those recordings
/// within that many seconds, or `None` when it will not, `"subject"`: a
/// dict of `"kind"` (`"robot"` or `"dataset"`) and `"name"` for the robot or
/// dataset the reason is about, or `None`, `"org_id"`: the organization a
/// `"not_in_org"` reason is about, or `None`, and `"org_name"`: its name when
/// the account is a member of it, or `None`), and
/// `"problems"`: what the user needs to hear about, one sentence each (see
/// `StatusReply::problems`).
#[pyfunction]
#[pyo3(signature = (timeout_s))]
fn daemon_status<'py>(py: Python<'py>, timeout_s: f64) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(status) = py.detach(|| daemon_status_impl(timeout_s))? else {
        return Ok(None);
    };
    let problems = status.problems();
    let count = |count: data_daemon_shared::RecordingCount| -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("recordings", count.recordings)?;
        dict.set_item("bytes", count.bytes)?;
        Ok(dict)
    };
    let reasons =
        |reasons: Vec<data_daemon_shared::ReasonCount>| -> PyResult<Vec<Bound<'py, PyDict>>> {
            reasons
                .into_iter()
                .map(|reason| {
                    let dict = PyDict::new(py);
                    dict.set_item("reason", reason.reason)?;
                    dict.set_item("recordings", reason.recordings)?;
                    dict.set_item("deleted_within_seconds", reason.deleted_within_seconds)?;
                    let subject = match reason.subject {
                        Some(subject) => {
                            let named = PyDict::new(py);
                            named.set_item("kind", subject.kind.as_str())?;
                            named.set_item("name", subject.name)?;
                            Some(named)
                        }
                        None => None,
                    };
                    dict.set_item("subject", subject)?;
                    dict.set_item("org_id", reason.org_id)?;
                    dict.set_item("org_name", reason.org_name)?;
                    Ok(dict)
                })
                .collect()
        };
    let reply = PyDict::new(py);
    reply.set_item("connection", status.connection.as_str())?;
    reply.set_item("api_key_saved", status.api_key_saved)?;
    reply.set_item("org_selected", status.org_selected)?;
    reply.set_item("waiting", count(status.waiting)?)?;
    reply.set_item("uploading", count(status.uploading)?)?;
    reply.set_item("blocked", reasons(status.blocked)?)?;
    reply.set_item("failed", reasons(status.failed)?)?;
    reply.set_item("problems", problems)?;
    Ok(Some(reply))
}

/// Ask the running daemon to reload its profile config immediately (see
/// [`Envelope::RefreshConfig`]). Published on the caller thread's command port
/// so it is strictly ordered ahead of a subsequent `start_recording` from the
/// same thread.
///
/// Best-effort: the SDK caller ignores failures. With no daemon running the
/// command reaches zero subscribers (a no-op); the profile write already
/// persisted, so the daemon picks it up on its next poll or at launch.
#[pyfunction]
fn refresh_config(py: Python<'_>) -> PyResult<()> {
    py.detach(|| -> PyResult<()> {
        publish(&Envelope::RefreshConfig {})?;
        Ok(())
    })
}

pyo3::create_exception!(
    _data_bridge,
    RegistryRefusedError,
    PyRuntimeError,
    "The daemon refused to connect the robot or select the dataset."
);

pyo3::create_exception!(
    _data_bridge,
    RegistryUnavailableError,
    PyRuntimeError,
    "The daemon did not answer a robot or dataset request in time."
);

/// Send `request` to the daemon's registry service with the GIL released.
///
/// Raises `RegistryUnavailableError` when nothing answers within `timeout_s`
/// and `RegistryRefusedError` when the daemon refuses the request.
fn ask_registry(
    py: Python<'_>,
    request: RegistryRequest,
    timeout_s: f64,
) -> PyResult<RegistryReply> {
    match py.detach(|| registry_impl(&request, timeout_s))? {
        None => Err(RegistryUnavailableError::new_err(
            "the data daemon did not answer in time",
        )),
        Some(RegistryReply::Refused(why)) => Err(RegistryRefusedError::new_err(why)),
        Some(reply) => Ok(reply),
    }
}

fn expect_index(reply: RegistryReply) -> PyResult<i64> {
    match reply {
        RegistryReply::Index(index) => Ok(index),
        other => Err(PyRuntimeError::new_err(format!(
            "unexpected registry reply: {other:?}"
        ))),
    }
}

/// A robot or dataset row as the daemon holds it, as Python sees it.
#[pyclass(name = "RowState", frozen, get_all)]
struct PyRowState {
    /// `"pending"`, `"done"` or `"failed"`.
    status: &'static str,
    /// The server's id, once the row is done.
    cloud_id: Option<String>,
    /// Why a pending row is held, or why the row failed, as a reason code.
    reason: Option<String>,
}

/// A row's state, or `None` when the daemon has no row with that index.
fn row_state(reply: RegistryReply) -> PyResult<Option<PyRowState>> {
    let RowState {
        status,
        cloud_id,
        reason,
    } = match reply {
        RegistryReply::State(state) => state,
        RegistryReply::Unknown => return Ok(None),
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "unexpected registry reply: {other:?}"
            )))
        }
    };
    let status = match status {
        RowStatus::Pending => "pending",
        RowStatus::Done => "done",
        RowStatus::Failed => "failed",
    };
    Ok(Some(PyRowState {
        status,
        cloud_id,
        reason,
    }))
}

/// Connect a robot instance through the daemon: the daemon finds or creates
/// its row and has the server confirm it in the background. Returns the
/// row's index, which identifies the robot instance from then on.
#[pyfunction]
#[pyo3(signature = (*, org_id, name, shared, instance, overwrite_urdf, package_path, timeout_s))]
#[allow(clippy::too_many_arguments)]
fn connect_robot(
    py: Python<'_>,
    org_id: String,
    name: String,
    shared: bool,
    instance: i64,
    overwrite_urdf: bool,
    package_path: Option<String>,
    timeout_s: f64,
) -> PyResult<i64> {
    let request = RegistryRequest::ConnectRobot(RobotSpec {
        org_id,
        name,
        shared,
        instance,
        overwrite_urdf,
        package_path,
    });
    expect_index(ask_registry(py, request, timeout_s)?)
}

/// Select a dataset to record into through the daemon: the daemon finds or
/// creates its row and has the server find or create the dataset in the
/// background. Returns the row's index.
#[pyfunction]
#[pyo3(signature = (*, org_id, name, shared, description, tags, timeout_s))]
#[allow(clippy::too_many_arguments)]
fn select_dataset(
    py: Python<'_>,
    org_id: String,
    name: String,
    shared: bool,
    description: Option<String>,
    tags: Vec<String>,
    timeout_s: f64,
) -> PyResult<i64> {
    let request = RegistryRequest::SelectDataset(DatasetSpec {
        org_id,
        name,
        shared,
        description,
        tags,
    });
    expect_index(ask_registry(py, request, timeout_s)?)
}

/// The state of a robot row: whether the server has confirmed it, its server
/// id, and why it is held or failed. `None` when no row has that index.
#[pyfunction]
#[pyo3(signature = (*, robot_index, timeout_s))]
fn robot_state(py: Python<'_>, robot_index: i64, timeout_s: f64) -> PyResult<Option<PyRowState>> {
    row_state(ask_registry(
        py,
        RegistryRequest::RobotState { robot_index },
        timeout_s,
    )?)
}

/// The state of a dataset row, as [`robot_state`].
#[pyfunction]
#[pyo3(signature = (*, dataset_index, timeout_s))]
fn dataset_state(
    py: Python<'_>,
    dataset_index: i64,
    timeout_s: f64,
) -> PyResult<Option<PyRowState>> {
    row_state(ask_registry(
        py,
        RegistryRequest::DatasetState { dataset_index },
        timeout_s,
    )?)
}

/// Find or make the daemon's row for a dataset the server already has, by
/// its server id. A new row starts confirmed. Returns the row's index.
#[pyfunction]
#[pyo3(signature = (*, org_id, cloud_dataset_id, timeout_s))]
fn dataset_for_cloud_id(
    py: Python<'_>,
    org_id: String,
    cloud_dataset_id: String,
    timeout_s: f64,
) -> PyResult<i64> {
    let request = RegistryRequest::DatasetForCloudId {
        org_id,
        cloud_dataset_id,
    };
    expect_index(ask_registry(py, request, timeout_s)?)
}

/// Send the URDF package of a robot the server already registered through
/// the daemon, which uploads it and deletes it. Asks once and waits up to
/// `timeout_s` for the upload to finish: asking again would upload again.
#[pyfunction]
#[pyo3(signature = (*, org_id, robot_id, shared, has_urdf, overwrite_urdf, package_path, timeout_s))]
#[allow(clippy::too_many_arguments)]
fn send_robot_package(
    py: Python<'_>,
    org_id: String,
    robot_id: String,
    shared: bool,
    has_urdf: bool,
    overwrite_urdf: bool,
    package_path: String,
    timeout_s: f64,
) -> PyResult<()> {
    let request = RegistryRequest::SendRobotPackage(RobotPackageSpec {
        org_id,
        robot_id,
        shared,
        has_urdf,
        overwrite_urdf,
        package_path,
    });
    match py.detach(|| registry_once_impl(&request, timeout_s))? {
        None => Err(RegistryUnavailableError::new_err(
            "the data daemon did not finish sending the robot package in time",
        )),
        Some(RegistryReply::Sent) => Ok(()),
        Some(RegistryReply::Refused(why)) => Err(RegistryRefusedError::new_err(why)),
        Some(other) => Err(PyRuntimeError::new_err(format!(
            "unexpected registry reply: {other:?}"
        ))),
    }
}

/// Python module entrypoint registered as `neuracore.data_daemon._data_bridge`.
#[pymodule]
fn _data_bridge(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RecordingSource>()?;
    module.add_function(wrap_pyfunction!(start_recording, module)?)?;
    module.add_function(wrap_pyfunction!(log_joints, module)?)?;
    module.add_function(wrap_pyfunction!(log_frame, module)?)?;
    module.add_function(wrap_pyfunction!(log_json, module)?)?;
    module.add_function(wrap_pyfunction!(stop_recording, module)?)?;
    module.add_function(wrap_pyfunction!(flush_source, module)?)?;
    module.add_function(wrap_pyfunction!(cancel_recording, module)?)?;
    module.add_function(wrap_pyfunction!(recording_state, module)?)?;
    module.add_function(wrap_pyfunction!(recording_epoch, module)?)?;
    module.add_function(wrap_pyfunction!(wait_until_ready, module)?)?;
    module.add_function(wrap_pyfunction!(daemon_version, module)?)?;
    module.add_function(wrap_pyfunction!(daemon_status, module)?)?;
    module.add_function(wrap_pyfunction!(refresh_config, module)?)?;
    module.add_function(wrap_pyfunction!(connect_robot, module)?)?;
    module.add_function(wrap_pyfunction!(select_dataset, module)?)?;
    module.add_function(wrap_pyfunction!(robot_state, module)?)?;
    module.add_function(wrap_pyfunction!(dataset_state, module)?)?;
    module.add_function(wrap_pyfunction!(dataset_for_cloud_id, module)?)?;
    module.add_function(wrap_pyfunction!(send_robot_package, module)?)?;
    module.add_class::<PyRowState>()?;
    module.add(
        "RegistryRefusedError",
        module.py().get_type::<RegistryRefusedError>(),
    )?;
    module.add(
        "RegistryUnavailableError",
        module.py().get_type::<RegistryUnavailableError>(),
    )?;
    module.add(
        "LoggingStalledError",
        module.py().get_type::<LoggingStalledError>(),
    )?;
    Ok(())
}

/// Validate a `log_frame` payload against its declared dtype and geometry.
///
/// Pulled out of [`log_frame`] as a pure function (no `PyBuffer`/GIL
/// involvement) so the native bridge's size-validation rules — the "Native
/// bridge validation" contract every frame must satisfy before it is ever
/// enqueued — are directly unit-testable without standing up a Python
/// interpreter.
fn validate_frame_payload(
    dtype: FrameDtype,
    width: u32,
    height: u32,
    actual_bytes: usize,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("width and height must be non-zero".to_string());
    }
    let expected_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(dtype.bytes_per_pixel()))
        .ok_or_else(|| "width * height * bytes_per_pixel overflows".to_string())?;
    if actual_bytes != expected_bytes {
        return Err(format!(
            "video frame buffer is {actual_bytes} bytes; expected width*height*{} = \
             {expected_bytes} bytes for dtype {dtype:?}",
            dtype.bytes_per_pixel(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_import_start_needs_the_org_it_was_started_in() {
        let import = Source::import_item("session-1", "episode-0", "attempt-1");
        assert!(check_import_org(&import, Some("org-1")).is_ok());
        assert!(check_import_org(&import, Some("")).is_err());
        assert!(check_import_org(&import, None).is_err());
    }

    #[test]
    fn a_robot_start_takes_no_org() {
        let robot = Source::robot_instance(1, 0);
        assert!(check_import_org(&robot, None).is_ok());
        assert!(check_import_org(&robot, Some("org-1")).is_err());
    }

    #[test]
    fn valid_rgb_uint8_frame_is_accepted() {
        assert!(validate_frame_payload(FrameDtype::Rgb8, 4, 4, 4 * 4 * 3).is_ok());
    }

    #[test]
    fn valid_depth_u16_frame_is_accepted() {
        assert!(validate_frame_payload(FrameDtype::depth_u16(1e-4), 4, 4, 4 * 4 * 2).is_ok());
    }

    #[test]
    fn rgb_frame_with_depth_sized_payload_is_rejected() {
        // Same byte count as a 4x4 four-byte frame, but declared RGB —
        // must be rejected, not silently accepted because the lengths differ
        // from *some* valid combination.
        let err = validate_frame_payload(FrameDtype::Rgb8, 4, 4, 4 * 4 * 4).unwrap_err();
        assert!(err.contains("expected width*height*3"), "got: {err}");
    }

    #[test]
    fn depth_frame_with_rgb_sized_payload_is_rejected() {
        let err = validate_frame_payload(FrameDtype::depth_u16(1e-4), 4, 4, 4 * 4 * 3).unwrap_err();
        assert!(err.contains("expected width*height*2"), "got: {err}");
    }

    #[test]
    fn zero_dimensions_are_rejected_for_every_dtype() {
        for dtype in [FrameDtype::Rgb8, FrameDtype::depth_u16(1e-4)] {
            assert!(validate_frame_payload(dtype, 0, 4, 0).is_err());
            assert!(validate_frame_payload(dtype, 4, 0, 0).is_err());
        }
    }

    #[test]
    fn overflowing_dimensions_reject_cleanly_instead_of_wrapping() {
        // u32::MAX * u32::MAX * 4 overflows usize on 32-bit targets and would
        // wrap silently under an unchecked multiply; on 64-bit it still
        // overflows once cubed against bytes_per_pixel for a large enough
        // combination. Either way this must error, never panic or wrap.
        let result = validate_frame_payload(FrameDtype::depth_u16(1e-4), u32::MAX, u32::MAX, 0);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("overflows"));
    }

    #[test]
    fn wrong_byte_length_produces_a_clear_rgb_error() {
        // Regression guard: the existing RGB error message shape (byte counts
        // + the expected formula) must stay meaningful after adding dtype.
        let err = validate_frame_payload(FrameDtype::Rgb8, 10, 10, 42).unwrap_err();
        assert!(err.contains("42 bytes"), "got: {err}");
        assert!(err.contains("300 bytes"), "got: {err}");
    }

    #[test]
    fn unsupported_dtype_label_is_rejected() {
        assert_eq!(FrameDtype::from_wire_label("int32", None), None);
        assert_eq!(FrameDtype::from_wire_label("float64", None), None);
        let error = parse_frame_dtype("DEPTH_IMAGES", "float32", None).unwrap_err();
        assert!(error.contains("unsupported"), "unexpected error: {error}");
    }

    #[test]
    fn frame_calibration_keeps_flattened_matrices() {
        let intrinsics: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let extrinsics: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let calibration =
            parse_frame_calibration(Some(intrinsics.clone()), Some(extrinsics.clone()))
                .expect("valid calibration");
        assert_eq!(calibration.intrinsics.map(|m| m.to_vec()), Some(intrinsics));
        assert_eq!(calibration.extrinsics.map(|m| m.to_vec()), Some(extrinsics));
        assert_eq!(
            parse_frame_calibration(None, None),
            Ok(FrameCalibration::default())
        );
    }

    #[test]
    fn frame_calibration_with_wrong_length_is_rejected() {
        assert!(parse_frame_calibration(Some(vec![0.0; 8]), None).is_err());
        assert!(parse_frame_calibration(None, Some(vec![0.0; 12])).is_err());
    }

    #[test]
    fn valid_data_type_dtype_pairs_are_accepted() {
        assert_eq!(
            parse_frame_dtype("RGB_IMAGES", "uint8", None),
            Ok(FrameDtype::Rgb8)
        );
        assert_eq!(
            parse_frame_dtype("DEPTH_IMAGES", "uint16", Some(1e-4)),
            Ok(FrameDtype::depth_u16(1e-4))
        );
    }

    #[test]
    fn uint16_depth_without_a_scale_is_rejected() {
        let error = parse_frame_dtype("DEPTH_IMAGES", "uint16", None).unwrap_err();
        assert!(error.contains("depth_scale_m"), "unexpected error: {error}");
    }

    #[test]
    fn invalid_data_type_dtype_pairs_are_rejected() {
        for (data_type, dtype) in [("DEPTH_IMAGES", "uint8"), ("RGB_IMAGES", "uint16")] {
            let error = parse_frame_dtype(data_type, dtype, Some(1e-3)).unwrap_err();
            assert!(error.contains("incompatible"), "unexpected error: {error}");
        }
    }

    #[test]
    fn stop_bound_is_stamped_before_a_slow_drain_starts() {
        // A daemon too busy to read makes the drain slow; data logged
        // meanwhile must fall after the bound, not inside the recording.
        let mut drain_started_ns = 0;
        let stop_bound_ns = stamp_stop_bound_then_drain(|| {
            drain_started_ns = now_ns();
            std::thread::sleep(std::time::Duration::from_millis(20));
            true
        });
        assert!(
            stop_bound_ns <= drain_started_ns,
            "stop bound {stop_bound_ns} was stamped after the drain began at {drain_started_ns}"
        );
    }
}
