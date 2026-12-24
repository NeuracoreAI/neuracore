"""Process, filesystem, and data-content assertions for daemon integration tests.

Provides all assertion helpers used by the data-daemon integrity and
behavioural-correctness test suites.  Functions are grouped as follows.

**Process assertions** — verify that daemon and producer processes are (or are
not) running:
:func:`assert_no_daemon_pids`, :func:`assert_exactly_one_daemon_pid`,
:func:`assert_no_producer_processes`.

**File and socket assertions** — verify artefact clean-up:
:func:`assert_no_pid_file`,
:func:`assert_db_absent`, :func:`assert_recordings_folder_absent`,
:func:`assert_recordings_folder_empty`.

**Composite isolation assertions** — one-call helpers that assert all isolation
invariants at once:
:func:`assert_daemon_cleanup`, :func:`assert_post_test_storage_state`.

**Disk-state snapshot / diff** — capture daemon-managed paths before a test and
compare afterwards to detect artefact leaks:
:func:`snapshot_daemon_disk_state`, :func:`assert_disk_state_unchanged`.

**Timer stat helpers** — manage per-run `Timer` stats:
:func:`clear_daemon_timer_stats`.

**Offline DB content assertions** — verify the daemon's SQLite DB after an
offline recording session:
:func:`assert_db_contents`, :func:`assert_disk_traces`.

**Owed-frame assertions** — verify the frames each recording owes, as the
producer logged them:
:func:`assert_owed_frames`.

**Online verification** — download the cloud dataset and verify every episode's
data matches what was logged:
:func:`verify_cloud_results` (structural + data passes),
:func:`_verify_recording_structure`.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from neuracore_types import Dataset, DataType

import neuracore as nc
from neuracore.core.data.recording import Recording
from neuracore.data_daemon.helpers import get_daemon_pid_path
from tests.integration.platform.data_daemon.shared.db_helpers import (
    assert_no_qa_failures_until,
    wait_for_dataset_ready,
    wait_for_recordings_finalized,
)
from tests.integration.platform.data_daemon.shared.depth_assertions import (
    verify_depth_uploads,
)
from tests.integration.platform.data_daemon.shared.process_control import (
    Timer,
    _live_daemon_pids,
    get_runner_pids,
)
from tests.integration.platform.data_daemon.shared.storage_assertions import (
    assert_db_absent,
    assert_db_empty,
    assert_post_test_storage_state,
    assert_recordings_folder_absent,
    assert_recordings_folder_empty,
)
from tests.integration.platform.data_daemon.shared.test_case.build_test_case import (
    DataDaemonTestCase,
    case_timeout_seconds,
)
from tests.integration.platform.data_daemon.shared.test_case.frame_source import (
    depth_scale_for_mode,
    encode_depth_frame,
    frame_code_base,
)
from tests.integration.platform.data_daemon.shared.test_case.streams import (
    late_starting_trace_keys,
    trace_key_for,
)

if TYPE_CHECKING:
    from tests.integration.platform.data_daemon.shared.test_case.boundaries import (
        EmittedFrame,
        ObservedFrameCodes,
        RecordingControlBounds,
    )
    from tests.integration.platform.data_daemon.shared.test_case.context_spec import (
        ContextResult,
        RecordingExpectedTimestamps,
    )

from tests.integration.platform.data_daemon.shared.test_case.constants import (
    DATA_TYPE_BY_STREAM,
    DEPTH_HOLE_SIZE,
    DURATION_MODE_VARIABLE,
    DURATION_VARIABLE_MAX_FACTOR,
    DURATION_VARIABLE_MIN_FACTOR,
    FRAME_BYTE_LENGTH,
    FRAME_GRID_SIZE,
    LATE_START_SYNC_POINT_TOLERANCE,
    MAX_DATA_GAP_S,
    STREAM_JOINT_POSITIONS,
    STREAM_JOINT_TORQUES,
    STREAM_JOINT_VELOCITIES,
    DepthMode,
)

logger = logging.getLogger(__name__)

RECORDING_DURATION_TOLERANCE_S = 2.0
# How long after the recordings finalize to keep watching for QA tags. The
# backend's QA Cloud Task normally lands within seconds; the frontend's QA
# integration test allows 120 s for a tag to appear.
QA_SETTLE_S = 60.0


# ---------------------------------------------------------------------------
# Process assertions
# ---------------------------------------------------------------------------


def assert_no_daemon_pids() -> None:
    """Fail immediately if any daemon PIDs are still running.

    Raises:
        AssertionError: When one or more daemon processes are still alive.
    """
    live = _live_daemon_pids()
    assert not live, (
        f"Daemon processes still running during isolation assertion — "
        f"PIDs: {sorted(live)}"
    )


def assert_exactly_one_daemon_pid() -> int:
    """Fail unless exactly one daemon PID is alive, then return it.

    Returns:
        The single live daemon PID.

    Raises:
        AssertionError: When the number of live daemon PIDs is not exactly one.
    """
    live = _live_daemon_pids()
    assert len(live) == 1, (
        f"Expected exactly one daemon PID after startup but found {len(live)} — "
        f"PIDs: {sorted(live)}"
    )
    return next(iter(live))


def assert_no_producer_processes() -> None:
    """Fail if any runner/producer subprocesses are still in the process table.

    Raises:
        AssertionError: When runner PIDs are found.
    """
    runner_pids = get_runner_pids()
    assert not runner_pids, (
        f"Producer/runner subprocesses still alive after test — "
        f"PIDs: {sorted(runner_pids)}"
    )


# ---------------------------------------------------------------------------
# File / socket assertions
# ---------------------------------------------------------------------------


def assert_no_pid_file() -> None:
    """Fail if the daemon PID file still exists on disk.

    Raises:
        AssertionError: When the PID file path exists.
    """
    pid_path = get_daemon_pid_path()
    assert (
        not pid_path.exists()
    ), f"PID file was not cleaned up after daemon shutdown: {pid_path}"


__all__ = [
    "assert_db_absent",
    "assert_db_empty",
    "assert_post_test_storage_state",
    "assert_recordings_folder_absent",
    "assert_recordings_folder_empty",
]


# ---------------------------------------------------------------------------
# Composite isolation assertions
# ---------------------------------------------------------------------------


def assert_daemon_cleanup() -> None:
    """Assert all process and socket isolation invariants.

    Verifies that no daemon processes, producer subprocesses, PID file, or
    Unix socket remain after the test.  Does not inspect on-disk DB or
    recordings artefacts — those are governed by ``storage_state_action`` and
    belong in :func:`assert_post_test_disk_state`.
    """
    assert_no_daemon_pids()
    assert_no_pid_file()
    assert_no_producer_processes()


# ---------------------------------------------------------------------------
# Owed-frame assertions
# ---------------------------------------------------------------------------


def _assert_data_covers_window(
    trace_key: str,
    disk_key: str,
    owed: list[EmittedFrame],
    bounds: RecordingControlBounds,
) -> None:
    """Assert a trace never went silent inside a recording, edges included."""
    edges = [
        bounds.start_returned_at,
        *(frame.emitted_at for frame in owed),
        bounds.stop_called_at,
    ]
    gap_s, gap_end = max(
        (later - earlier, later) for earlier, later in zip(edges, edges[1:])
    )
    assert gap_s <= MAX_DATA_GAP_S, (
        f"{trace_key} logged nothing inside recording {disk_key} for "
        f"{gap_s:.3f}s, ending {gap_end - bounds.start_returned_at:.3f}s into "
        f"it, more than {MAX_DATA_GAP_S}s; the producer stalled"
    )


def assert_owed_frames(
    expected_by_recording: dict[str, RecordingExpectedTimestamps],
    bounds_by_disk_key: dict[str, RecordingControlBounds],
    *,
    paced: bool,
) -> None:
    """Assert no frame a recording owes breached the logging deadline."""
    for disk_key, expected in expected_by_recording.items():
        for trace_key, classification in expected.by_trace.items():
            breaching = [
                frame for frame in classification.owed if frame.deadline_breaches
            ]
            assert not breaching, (
                f"{trace_key} logged {len(breaching)} frame(s) inside "
                f"recording {disk_key} that breached the logging deadline: "
                f"{breaching[0].deadline_breaches}"
            )
            if paced:
                _assert_data_covers_window(
                    trace_key,
                    disk_key,
                    classification.owed,
                    bounds_by_disk_key[disk_key],
                )


# ---------------------------------------------------------------------------
# Timer stats helpers
# ---------------------------------------------------------------------------


def clear_daemon_timer_stats() -> None:
    """Clear all daemon timer stats before a test case starts."""
    Timer._stats.clear()


def decode_frame_number(img: np.ndarray) -> int:
    """Decode a frame number from a video frame produced by the test encoder.

    Reads the Red-channel byte from each pixel in the top-left 4x4 grid and
    interprets those 16 bytes as a big-endian integer.

    Args:
        img: A NumPy array with shape ``(height, width, 3)`` containing a
            frame previously created by the test encoder.

    Returns:
        The decoded frame number as an integer.
    """
    frame_bytes = bytearray()
    for row in range(FRAME_GRID_SIZE):
        for col in range(FRAME_GRID_SIZE):
            frame_bytes.append(img[row, col, 0])
    return int.from_bytes(frame_bytes[:FRAME_BYTE_LENGTH], byteorder="big")


def _extract_custom_scalar(custom_data: object) -> float | None:
    """Extract a scalar float from synchronized CUSTOM_1D payload data."""
    raw_value = getattr(custom_data, "value", custom_data)

    if isinstance(raw_value, np.ndarray):
        if raw_value.size == 0:
            return None
        return float(raw_value.reshape(-1)[0])

    if isinstance(raw_value, (list, tuple)):
        if not raw_value:
            return None
        return float(raw_value[0])

    try:
        return float(raw_value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Online verification
# ---------------------------------------------------------------------------


def _collect_episode_summary(synced_episode: object) -> dict[str, object]:
    """Walk a synchronised episode and collect per-type counts and values.

    Iterates every sync point in the episode and accumulates:

    - ``sync_points`` — total sync-point count.
    - ``timestamps`` — per-sync-point timestamp values.
    - ``rgb_counts`` — per-camera frame counts.
        - ``frame_codes`` — per-camera list of decoded frame numbers from
            :func:`decode_frame_number`.
    - ``depth_counts`` — per-camera frame counts.
        - ``depth_frames``: per-camera list of
          ``(frame_idx, frame, depth_scale_m)`` triples holding the stored
          uint16 frame,
          where ``frame_idx`` is the *original capture-order* index the
          synchronized episode reports for that frame (see
          ``CameraData.frame_idx`` — "needed so we can index video after
          sync"), **not** this loop's own ``frame_index``. Synchronization can
          repeat or skip frames, so ``frame_idx`` is what lets the verifier
          look up which value was actually logged for this exact frame,
          regardless of where it lands in the synced iteration order.
    - ``joint_position_counts``, ``joint_velocity_counts``,
      ``joint_torque_counts`` — per-joint frame counts.
    - ``joint_position_values`` — list of ``(frame_index, joint_name, value)``
      tuples.
    - ``custom_counts`` — per-channel frame counts for ``CUSTOM_1D`` data.
        - ``custom_values`` — per-channel list of ``(frame_index, value)`` tuples.

    Args:
        synced_episode: A synchronised episode object returned by
            ``dataset.synchronize()``.

    Returns:
        A dict containing all of the accumulated fields described above.
    """
    summary: dict[str, object] = {
        "sync_points": 0,
        "timestamps": [],
        "rgb_counts": {},
        "frame_codes": {},
        "depth_counts": {},
        "depth_frames": {},
        "joint_position_counts": {},
        "joint_velocity_counts": {},
        "joint_torque_counts": {},
        "joint_position_values": [],
        "custom_counts": {},
        "custom_values": {},
    }

    for frame_index, sync_point in enumerate(
        synced_episode
    ):  # type: ignore[call-overload]
        summary["sync_points"] = int(summary["sync_points"]) + 1
        summary["timestamps"].append(float(sync_point.timestamp))

        if DataType.RGB_IMAGES in sync_point.data:
            rgb_counts = dict(summary["rgb_counts"])
            frame_codes = dict(summary["frame_codes"])
            for camera_name, camera_data in sync_point[DataType.RGB_IMAGES].items():
                name = str(camera_name)
                rgb_counts[name] = rgb_counts.get(name, 0) + 1
                frame_codes.setdefault(name, []).append(
                    decode_frame_number(np.array(camera_data.frame))
                )
            summary["rgb_counts"] = rgb_counts
            summary["frame_codes"] = frame_codes

        if DataType.DEPTH_IMAGES in sync_point.data:
            depth_counts = dict(summary["depth_counts"])
            depth_frames = dict(summary["depth_frames"])
            for camera_name, camera_data in sync_point[DataType.DEPTH_IMAGES].items():
                name = str(camera_name)
                depth_counts[name] = depth_counts.get(name, 0) + 1
                depth_frames.setdefault(name, []).append((
                    int(camera_data.frame_idx),
                    np.asarray(camera_data.frame),
                    float(camera_data.depth_scale_m),
                ))
            summary["depth_counts"] = depth_counts
            summary["depth_frames"] = depth_frames

        if DataType.JOINT_POSITIONS in sync_point.data:
            counts = dict(summary["joint_position_counts"])
            for joint_name, joint_data in sync_point[DataType.JOINT_POSITIONS].items():
                name = str(joint_name)
                counts[name] = counts.get(name, 0) + 1
                summary["joint_position_values"].append(
                    (frame_index, name, float(joint_data.value))
                )
            summary["joint_position_counts"] = counts

        if DataType.JOINT_VELOCITIES in sync_point.data:
            counts = dict(summary["joint_velocity_counts"])
            for joint_name in sync_point[DataType.JOINT_VELOCITIES].keys():
                name = str(joint_name)
                counts[name] = counts.get(name, 0) + 1
            summary["joint_velocity_counts"] = counts

        if DataType.JOINT_TORQUES in sync_point.data:
            counts = dict(summary["joint_torque_counts"])
            for joint_name in sync_point[DataType.JOINT_TORQUES].keys():
                name = str(joint_name)
                counts[name] = counts.get(name, 0) + 1
            summary["joint_torque_counts"] = counts

        if DataType.CUSTOM_1D in sync_point.data:
            custom_counts = dict(summary["custom_counts"])
            custom_values = dict(summary["custom_values"])
            for name, custom_data in sync_point[DataType.CUSTOM_1D].items():
                key = str(name)
                custom_counts[key] = custom_counts.get(key, 0) + 1
                scalar = _extract_custom_scalar(custom_data)
                if scalar is not None:
                    values_for_key = list(custom_values.get(key, []))
                    values_for_key.append((frame_index, scalar))
                    custom_values[key] = values_for_key
            summary["custom_counts"] = custom_counts
            summary["custom_values"] = custom_values

    return summary


def _assert_synced_episode_timestamps_are_sane(
    *,
    timestamps: list[float],
    result: ContextResult,
) -> None:
    """Validate synchronized-episode timestamp sanity without sync-window coupling.

    Cloud integrity checks should not re-test the synchronization algorithm.
    Keep this validation broad: values must be finite, and deterministic-phase
    values must additionally be non-decreasing.
    """
    if not timestamps:
        return

    non_finite = [ts for ts in timestamps if not math.isfinite(ts)]
    assert (
        not non_finite
    ), f"Synced episode has non-finite timestamp(s): {non_finite[:5]}"

    if not result.random_phase:
        non_monotonic = [
            (i, timestamps[i], timestamps[i + 1])
            for i in range(len(timestamps) - 1)
            if timestamps[i] >= timestamps[i + 1]
        ]
        assert not non_monotonic, (
            f"Synced episode timestamps are not monotonically non-decreasing — "
            f"e.g. {non_monotonic[:5]}"
        )


def _assert_synced_camera_codes_are_sane(
    *,
    actual_codes: object,
    camera_name: str,
    context_index: int,
    recording_index: int,
    camera_index: int,
    expected_video_frame_count: int,
    observed_codes: ObservedFrameCodes | None = None,
) -> None:
    """Validate camera frame codes are sane, monotonic, and within namespace."""
    if observed_codes is not None:
        expected_codes = set(observed_codes.inside.get(camera_name, ()))
        tolerated_codes = expected_codes | set(
            observed_codes.unknowable.get(camera_name, ())
        )
    else:
        base_code = frame_code_base(
            context_index=context_index,
            recording_ordinal=recording_index,
            camera_index=camera_index,
        )
        expected_codes = set(range(base_code, base_code + expected_video_frame_count))
        tolerated_codes = expected_codes

    assert isinstance(actual_codes, list), (
        f"Frame codes for camera {camera_name!r} must be a list, "
        f"got {type(actual_codes).__name__}: {actual_codes}"
    )
    assert (
        actual_codes
    ), f"Expected at least one camera frame code for camera {camera_name!r}"

    def _ctx(codes, highlight, radius=2):
        lo = max(0, min(highlight) - radius)
        hi = min(len(codes), max(highlight) + radius + 1)
        parts = []
        for j in range(lo, hi):
            entry = f"[{j}]={codes[j]}"
            parts.append(f"*{entry}*" if j in highlight else entry)
        return "  ".join(parts)

    range_violations = [
        (i, code) for i, code in enumerate(actual_codes) if code not in tolerated_codes
    ]
    assert not range_violations, "\n".join([
        f"Frame codes outside this recording's own codes for camera "
        f"{camera_name!r}:",
        f"  expected all within {len(tolerated_codes)} code(s) spanning"
        f" [{min(tolerated_codes)}, {max(tolerated_codes)}],"
        f" got {len(range_violations)} violation(s):",
        *[
            f"  [{i}]={c}\n    context: {_ctx(actual_codes, {i})}"
            for i, c in range_violations[:8]
        ],
    ])

    def _decreasing_pairs(codes):
        return [
            (i, prev, curr)
            for i, (prev, curr) in enumerate(zip(codes, codes[1:]))
            if prev > curr
        ]

    violations = _decreasing_pairs(actual_codes)
    assert not violations, "\n".join([
        f"Frame codes must be non-decreasing for camera {camera_name!r}:",
        f"  got {len(violations)} violation(s):",
        *[
            f"  [{i}]={p} > [{i+1}]={c}\n    context: {_ctx(actual_codes, {i, i+1})}"
            for i, p, c in violations[:8]
        ],
    ])

    missing_codes = expected_codes - set(actual_codes)

    sample = []
    duplicate_count = len(actual_codes) - (len(expected_codes) - len(missing_codes))

    if missing_codes:
        sample = sorted(missing_codes)[: len(missing_codes) // 2 + 1]

    if missing_codes:
        assert duplicate_count >= len(missing_codes), (
            f"Camera {camera_name!r}: {len(missing_codes)} missing frame code(s) "
            f"but only {duplicate_count} duplicate replacement(s) "
            f"(received {len(actual_codes)} frames); "
            f"first missing codes: {sample}"
        )


def _assert_synced_depth_values_round_trip(
    *,
    depth_frames: object,
    camera_name: str,
    context_index: int,
    recording_index: int,
    source_frame_indexes: Sequence[int],
    camera_index: int,
    image_width: int,
    image_height: int,
    depth_mode: DepthMode,
) -> None:
    """Verify retrieved depth frames are frames admitted at this boundary.

    Synchronization can repeat or skip frames, and a boundary frame may be
    admitted without being strictly owed. Count and timestamp checks enforce
    episode shape independently; this check verifies that every retrieved
    frame equals, bit for bit, the uint16 frame of a deterministic frame
    emitted inside or close enough to the recording window, with its holes
    still 0.
    """
    assert depth_frames, f"No depth frames retrieved for camera {camera_name!r}"
    assert source_frame_indexes, f"Camera {camera_name!r}: no classified frames"

    expected_scale = depth_scale_for_mode(depth_mode)
    frame_code_prefix = frame_code_base(
        context_index=context_index,
        recording_ordinal=recording_index,
        camera_index=camera_index,
    )
    expected_candidates = [
        encode_depth_frame(
            frame_code_prefix + source_frame_index,
            image_width,
            image_height,
            depth_mode,
        )
        for source_frame_index in source_frame_indexes
    ]

    mismatches: list[tuple[int, str]] = []
    for frame_idx, actual, depth_scale_m in depth_frames:
        assert frame_idx >= 0, f"Camera {camera_name!r}: negative frame_idx {frame_idx}"
        if actual.dtype != np.uint16:
            mismatches.append((frame_idx, f"dtype {actual.dtype}"))
            continue
        if not math.isclose(depth_scale_m, expected_scale, rel_tol=1e-9):
            mismatches.append((frame_idx, f"depth_scale_m {depth_scale_m}"))
            continue
        holes = actual[
            image_height - DEPTH_HOLE_SIZE :, image_width - DEPTH_HOLE_SIZE :
        ]
        if holes.any():
            mismatches.append((frame_idx, "no-return pixels filled"))
            continue
        matching = any(
            actual.shape == expected.shape
            and actual.flat[0] == expected.flat[0]
            and np.array_equal(actual, expected)
            for expected in expected_candidates
        )
        if not matching:
            fewest_differences = min(
                (
                    int(np.count_nonzero(actual != expected))
                    for expected in expected_candidates
                    if actual.shape == expected.shape
                ),
                default=-1,
            )
            mismatches.append(
                (frame_idx, f"{fewest_differences} pixel(s) differ from the closest")
            )

    assert not mismatches, (
        f"Camera {camera_name!r}: {len(mismatches)}/{len(depth_frames)} depth "
        f"frame(s) are not a logged frame "
        f"(mode={depth_mode}, scale={expected_scale}); "
        f"first (frame_idx, reason): {mismatches[:5]}"
    )


def _assert_channel_counts(
    *,
    label: str,
    data_type: str,
    counts: dict[str, int],
    expected_names: Sequence[str],
    sync_points: int,
    late_trace_keys: frozenset[str],
) -> None:
    """Assert each expected channel appears in each one of the episode's sync points."""
    from neuracore_types.utils import validate_safe_name

    for name in expected_names:
        got = counts.get(name)
        if f"{data_type}/{validate_safe_name(name)}" in late_trace_keys:
            assert got is not None and 0 < got <= sync_points, (
                f"{label} for {name!r} is logged by a late-starting producer, so "
                f"1..{sync_points} frame(s) were expected: got {got}"
            )
            assert sync_points - got <= LATE_START_SYNC_POINT_TOLERANCE, (
                f"{label} for {name!r} missed {sync_points - got} leading sync "
                f"point(s), more than the {LATE_START_SYNC_POINT_TOLERANCE} a "
                "start notification in flight explains"
            )
        else:
            assert got == sync_points, (
                f"{label} missing for {name!r}: "
                f"got {got} frame(s), expected {sync_points}"
            )
    unexpected = set(counts) - set(expected_names)
    assert not unexpected, f"Unexpected {label} channel(s) in episode: {unexpected}"


def _verify_synched_episode_summary(
    *,
    summary: dict[str, object],
    result: ContextResult,
    case: DataDaemonTestCase,
    recording_index: int,
) -> None:
    """Check that an episode summary matches expected values for a case.

    Verifies synchronized-episode data integrity without asserting sync internals.
    This checks type presence, channel completeness, finite values, and encoded
    frame-code provenance while avoiding exact timestamp/frame alignment checks.

    Args:
        summary: Episode summary produced by :func:`_collect_episode_summary`.
        result: Per-context result dict (must contain ``"joint_names"``,
            ``"frame_count"``, ``"fps"``, ``"marker_names"``,
            ``"camera_names"``, ``"context_index"``, and ``"recording_ids"``).
        case: The active :class:`~matrix_test_configs.DataDaemonTestCase`.
        recording_index: Zero-based index of this recording within its
            context, used to reconstruct expected frame codes.

    """
    # --- Episode shape ---
    sync_points = int(summary.get("sync_points", 0))
    assert sync_points > 0, "Synced episode produced zero sync points"

    timestamps = list(summary["timestamps"])
    assert (
        len(timestamps) == sync_points
    ), f"Timestamp count mismatch: got {len(timestamps)}, expected {sync_points}"

    # --- Timestamps ---
    _assert_synced_episode_timestamps_are_sane(timestamps=timestamps, result=result)

    late_trace_keys = late_starting_trace_keys(case)

    # --- Joint data: counts then values ---
    joint_names = result.joint_names
    for label, kind, count_key in (
        ("Joint position", STREAM_JOINT_POSITIONS, "joint_position_counts"),
        ("Joint velocity", STREAM_JOINT_VELOCITIES, "joint_velocity_counts"),
        ("Joint torque", STREAM_JOINT_TORQUES, "joint_torque_counts"),
    ):
        _assert_channel_counts(
            label=label,
            data_type=DATA_TYPE_BY_STREAM[kind],
            counts=dict(summary[count_key]),
            expected_names=joint_names,
            sync_points=sync_points,
            late_trace_keys=late_trace_keys,
        )

    for frame_index, joint_name, actual_value in summary["joint_position_values"]:
        assert (
            joint_name in joint_names
        ), f"Unexpected joint name at synced frame {frame_index}: {joint_name!r}"
        assert math.isfinite(actual_value), (
            f"Non-finite joint position for {joint_name!r} "
            f"at synced frame {frame_index}: {actual_value}"
        )
        assert -1.0 - 1e-5 <= actual_value <= 1.0 + 1e-5, (
            f"Joint position outside sine bounds for {joint_name!r} "
            f"at synced frame {frame_index}: {actual_value}"
        )

    # --- Custom markers ---
    _assert_channel_counts(
        label="Custom marker",
        data_type="CUSTOM_1D",
        counts=dict(summary["custom_counts"]),
        expected_names=result.marker_names,
        sync_points=sync_points,
        late_trace_keys=late_trace_keys,
    )

    # --- Depth cameras: presence, counts, and value round-trip ---
    # Runs independently of the RGB-only gates below — depth is never
    # lossy-only (it always keeps its lossless archive), so its round-trip
    # check must not be skipped by `case.lossy_only`, and a depth-only case
    # (no RGB) must still be checked. Gated on `has_depth` so a depth-count=0
    # case executes no depth-specific assertion or lookup at all.
    if result.has_depth:
        _assert_channel_counts(
            label="Depth frames",
            data_type="DEPTH_IMAGES",
            counts=dict(summary["depth_counts"]),
            expected_names=result.depth_camera_names,
            sync_points=sync_points,
            late_trace_keys=late_trace_keys,
        )

        depth_frames_by_camera = dict(summary["depth_frames"])
        for depth_camera_index, depth_camera_name in enumerate(
            result.depth_camera_names
        ):
            disk_recording_index = str(result.recording_indexes[recording_index])
            depth_classification_record = result.expected_timestamps.by_recording[
                disk_recording_index
            ]
            depth_classification = depth_classification_record.by_trace[
                trace_key_for("DEPTH_IMAGES", depth_camera_name)
            ]
            _assert_synced_depth_values_round_trip(
                depth_frames=depth_frames_by_camera.get(depth_camera_name),
                camera_name=depth_camera_name,
                context_index=result.context_index,
                recording_index=depth_classification_record.observed_frame_codes.recording_index,
                source_frame_indexes=[
                    frame.frame_index
                    for frame in sorted(
                        depth_classification.owed + depth_classification.unknowable,
                        key=lambda candidate: candidate.frame_index,
                    )
                ],
                camera_index=depth_camera_index,
                image_width=int(case.image_width),
                image_height=int(case.image_height),
                depth_mode=result.depth_mode,
            )

    # --- Video presence gate ---
    if not result.has_video:
        rgb_msg = (
            f"Expected no RGB frames for joints-only case "
            f"but got: {summary['rgb_counts']}"
        )
        assert not summary["rgb_counts"], rgb_msg
        fc_msg = (
            f"Expected no frame codes for joints-only case "
            f"but got: {summary['frame_codes']}"
        )
        assert not summary["frame_codes"], fc_msg
        return

    # --- Camera frame counts ---
    _assert_channel_counts(
        label="RGB frames",
        data_type="RGB_IMAGES",
        counts=dict(summary["rgb_counts"]),
        expected_names=result.camera_names,
        sync_points=sync_points,
        late_trace_keys=late_trace_keys,
    )

    # --- Camera frame codes ---
    # Frame codes are integers painted into each frame's pixels so the decoded
    # video can be checked for ordering/completeness. Lossy encoding
    # (nc.Codec.H264_MEDIUM) perturbs those pixels, so the exact codes do not
    # survive round-trip. Frame *counts* are asserted above either way.
    if case.lossy_only:
        return
    # Producer reports actual codes; needed for session-wide frame numbering.
    disk_key = (
        str(result.recording_indexes[recording_index])
        if recording_index < len(result.recording_indexes)
        else ""
    )
    recording_expected = result.expected_timestamps.by_recording.get(disk_key)
    observed_codes = (
        recording_expected.observed_frame_codes
        if recording_expected is not None
        else None
    )
    camera_failures: list[str] = []
    for camera_index, camera_name in enumerate(result.camera_names):
        try:
            _assert_synced_camera_codes_are_sane(
                actual_codes=summary["frame_codes"].get(camera_name),
                camera_name=camera_name,
                context_index=result.context_index,
                recording_index=recording_index,
                camera_index=camera_index,
                expected_video_frame_count=result.video_frame_count,
                observed_codes=observed_codes,
            )
        except AssertionError as exc:
            camera_failures.append(str(exc))
    assert not camera_failures, "\n".join(camera_failures)


def _verify_recording_structure(
    *,
    recording: Recording,
    result: ContextResult,
    case: DataDaemonTestCase,
    dataset_name: str | None = None,
) -> None:
    """Assert structural properties of an unsynced recording.

    Checks that the recording's duration, byte size, and robot ID are
    consistent with what was logged during the recording phase, and that
    each depth camera uploaded lossless.bin, lossy.mp4 and trace.json in the
    depth formats. Does not require synchronization.

    Duration is checked against ``case.duration_sec`` scaled by
    ``DURATION_VARIABLE_MIN_FACTOR``–``DURATION_VARIABLE_MAX_FACTOR`` when
    ``context_duration_mode="variable"``, or against the exact base duration for
    fixed mode.  A ±2 s clock/upload tolerance is applied to both bounds.

    Args:
        recording: A :class:`~neuracore.core.data.recording.Recording` object
            returned by iterating an unsynced
            :class:`~neuracore.core.data.dataset.Dataset`.
        result: Per-context result dict containing ``"duration_sec"`` and
            ``"recording_ids"``.
        case: The active :class:`~matrix_test_configs.DataDaemonTestCase`.
        dataset_name: The name of the dataset containing the recording.
    Raises:
        AssertionError: When any structural property does not match expectations.
    """
    rec_id = str(recording.id)  # type: ignore[union-attr]
    dataset_name = recording.dataset.name  # type: ignore[union-attr]
    logger.info(
        "_verify_recording_structure: recording %s of dataset %r", rec_id, dataset_name
    )

    # Duration bounds: variable mode allows 0.75–1.25× base; fixed mode uses exact
    # base duration.
    base_duration_s = float(result.duration_sec)
    if case.context_duration_mode == DURATION_MODE_VARIABLE:
        min_duration_s = (
            base_duration_s * DURATION_VARIABLE_MIN_FACTOR
            - RECORDING_DURATION_TOLERANCE_S
        )
        max_duration_s = (
            base_duration_s * DURATION_VARIABLE_MAX_FACTOR
            + RECORDING_DURATION_TOLERANCE_S
        )
    else:
        min_duration_s = base_duration_s - RECORDING_DURATION_TOLERANCE_S
        max_duration_s = base_duration_s + RECORDING_DURATION_TOLERANCE_S

    actual_duration_s = (  # type: ignore[union-attr]
        float(recording.end_time) - float(recording.start_time)
    )
    assert min_duration_s <= actual_duration_s <= max_duration_s, (
        f"Recording {rec_id} of dataset {dataset_name!r} "
        f"duration {actual_duration_s:.2f}s outside expected range "
        f"[{min_duration_s:.2f}s, {max_duration_s:.2f}s] "
        f"(base={base_duration_s}s, mode={case.context_duration_mode})"
    )

    # Sanity: recording must have non-zero bytes.
    assert int(recording.total_bytes) > 0, (  # type: ignore[union-attr]
        f"Recording {rec_id} of dataset {dataset_name!r} has zero total_bytes"
    )

    # Robot ID must be set.
    assert recording.robot_id, (  # type: ignore[union-attr]
        f"Recording {rec_id} of dataset {dataset_name!r} has no robot_id"
    )

    if result.has_depth:
        verify_depth_uploads(
            recording=recording,
            camera_names=result.depth_camera_names,
            height=int(case.image_height),
            width=int(case.image_width),
            depth_mode=result.depth_mode,
        )


def verify_cloud_results(
    *,
    results: list[ContextResult],
    case: DataDaemonTestCase,
) -> None:
    """Wait for cloud readiness then verify every recording matches expectations.

    Waits for:

    1. The dataset to contain the expected number of recordings
       (:func:`~db_helpers.wait_for_dataset_ready`).
    2. Every recording's ``end_time`` to be finalized on the backend
       (:func:`~db_helpers.wait_for_recordings_finalized`).

    Then runs two verification passes:

    1. **Structural pass** — iterates unsynced
       :class:`~neuracore.core.data.recording.Recording`
       objects and checks duration, byte size, and robot ID via
       :func:`_verify_recording_structure`.
    2. **Data pass** — synchronises the dataset, then iterates each episode and
       cross-references frame counts and values against the per-context
       ``results`` list using :func:`_verify_episode_summary`.

    Both passes assert that the set of recording IDs is exactly equal to the
    expected set — no missing, no extras.

    Finally, a **QA pass** fails if any recording gets a QA tag within
    ``QA_SETTLE_S`` of the recordings finalizing, using
    :func:`~db_helpers.assert_no_qa_failures_until`.

    Args:
        results: List of per-context result dicts.  The first entry must
            contain ``"dataset_name"``.
        case: The active :class:`~matrix_test_configs.DataDaemonTestCase`.

    Raises:
        AssertionError: When any recording fails structural or data verification,
            fails a backend QA check, or when expected recording IDs are not
            present in the dataset.
    """
    dataset_name = results[0].dataset_name
    expected_count = case.recording_count
    logger.info(
        "verify_cloud_results: dataset=%r expected_recordings=%d",
        dataset_name,
        expected_count,
    )
    wait_for_dataset_ready(
        dataset_name,
        expected_recording_count=expected_count,
        timeout_s=case_timeout_seconds(case),
        poll_interval_s=2.0,
    )

    all_recording_ids = {
        str(rec_id) for result in results for rec_id in result.recording_ids
    }
    wait_for_recordings_finalized(
        dataset_name,
        all_recording_ids,
        timeout_s=case_timeout_seconds(case),
        poll_interval_s=2.0,
    )
    qa_deadline = time.monotonic() + QA_SETTLE_S

    dataset: Dataset = nc.get_dataset(dataset_name)

    recording_lookup: dict[str, tuple[ContextResult, int]] = {}
    for result in results:
        for rec_index, rec_id in enumerate(result.recording_ids):
            recording_lookup[str(rec_id)] = (result, rec_index)

    # --- Structural pass (unsynced) ---
    verified_ids: set[str] = set()
    structural_failures: dict[str, list[str]] = {}
    unexpected_ids: list[str] = []

    recording: Recording
    for recording in dataset:
        recording_id = str(recording.id)
        if recording_id not in recording_lookup:
            unexpected_ids.append(recording_id)
            continue
        result, recording_index = recording_lookup[recording_id]
        logger.info(
            "structural pass: recording %s of dataset %r", recording_id, dataset_name
        )
        try:
            _verify_recording_structure(
                recording=recording,
                dataset_name=dataset_name,
                result=result,
                case=case,
            )
        except AssertionError as exc:
            rec_failures = [str(exc)]
            structural_failures[recording_id] = rec_failures
        verified_ids.add(recording_id)

    missing = set(recording_lookup.keys()) - verified_ids
    structural_errors: list[str] = []
    if unexpected_ids:
        structural_errors.append(
            f"Unexpected recordings in dataset '{dataset_name}': {unexpected_ids}"
        )
    if missing:
        structural_errors.append(
            f"Recordings not found in dataset '{dataset_name}': {missing}"
        )
    for rec_id, rec_failures in structural_failures.items():
        structural_errors.append(
            f"Recording {rec_id} structural failures:\n"
            + "\n".join(f"  - {f}" for f in rec_failures)
        )
    assert not structural_errors, (
        f"Structural pass: {len(structural_failures)} recording(s) failed "
        f"({len(verified_ids)} checked, {len(missing)} missing, "
        f"{len(unexpected_ids)} unexpected):\n" + "\n".join(structural_errors)
    )

    # --- Data pass (synced) ---
    synced_dataset = dataset.synchronize()
    verified_ids = set()
    data_failures: dict[str, list[str]] = {}
    unexpected_ids = []

    for synced_episode in synced_dataset:
        recording_id = str(synced_episode.id)
        if recording_id not in recording_lookup:
            unexpected_ids.append(recording_id)
            continue
        result, recording_index = recording_lookup[recording_id]
        logger.info("data pass: recording %s of dataset %r", recording_id, dataset_name)
        summary = _collect_episode_summary(synced_episode)
        try:
            _verify_synched_episode_summary(
                summary=summary,
                result=result,
                case=case,
                recording_index=recording_index,
            )
        except AssertionError as exc:
            data_failures[recording_id] = [str(exc)]
        verified_ids.add(recording_id)

    missing = set(recording_lookup.keys()) - verified_ids
    data_errors: list[str] = []
    if unexpected_ids:
        data_errors.append(
            f"Unexpected recordings in dataset '{dataset_name}': {unexpected_ids}"
        )
    if missing:
        data_errors.append(
            f"Recordings not found in dataset '{dataset_name}': {missing}"
        )
    for rec_id, ep_failures in data_failures.items():
        data_errors.append(
            f"Recording {rec_id} data failures:\n"
            + "\n".join(f"  - {f}" for f in ep_failures)
        )
    assert not data_errors, (
        f"Data pass: {len(data_failures)} recording(s) failed "
        f"({len(verified_ids)} checked, {len(missing)} missing, "
        f"{len(unexpected_ids)} unexpected):\n" + "\n".join(data_errors)
    )

    # --- QA pass ---
    assert_no_qa_failures_until(dataset_name, all_recording_ids, deadline=qa_deadline)
