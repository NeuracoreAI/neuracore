"""Write the synchronized demonstrations Claude reads, and the frames we score."""

from __future__ import annotations

import http.client
import json
import tarfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from neuracore_types import (
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    DataType,
)
from PIL import Image


def _write_frame_jpegs(
    directory: Path, recording_id: str, index: int, images: dict[str, np.ndarray]
) -> None:
    """Write one timestep's camera frames as JPEGs and keep nothing in memory.

    Args:
        directory: Workspace root.
        recording_id: Recording the frames belong to.
        index: Sync-point index, used as the file name.
        images: Camera name to an HxWx3 uint8 array.
    """
    for camera, array in images.items():
        camera_dir = directory / "recordings" / recording_id / "rgb" / camera
        camera_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array).save(
            camera_dir / f"{index}.jpg", format="JPEG", quality=90
        )


class WorkspaceFrames:
    """Loads one workspace JPEG when a score asks for that frame."""

    def __init__(self, root: Path) -> None:
        """Remember the workspace root the JPEGs were written under.

        Args:
            root: The workspace directory.
        """
        self._root = root

    def get(self, recording_id: str, default: Any = None) -> _RecordingFrames:
        """Return the loader for one recording's frames.

        Args:
            recording_id: The recording.
            default: Unused. Present so this matches ``dict.get``.

        Returns:
            A loader whose ``get`` reads one frame's cameras.
        """
        del default
        return _RecordingFrames(self._root / "recordings" / recording_id / "rgb")


class _RecordingFrames:
    """Reads the JPEGs of one recording."""

    def __init__(self, rgb_root: Path) -> None:
        self._rgb_root = rgb_root

    def get(self, frame: int, default: Any = None) -> dict[str, np.ndarray]:
        """Load every camera JPEG for one sync point.

        Args:
            frame: The sync-point index.
            default: Unused. Present so this matches ``dict.get``.

        Returns:
            Camera name to an HxWx3 uint8 array. Empty when the frame was
            not written.
        """
        del default
        if not self._rgb_root.is_dir():
            return {}
        loaded: dict[str, np.ndarray] = {}
        for camera_dir in sorted(self._rgb_root.iterdir()):
            if not camera_dir.is_dir():
                continue
            path = camera_dir / f"{frame}.jpg"
            if not path.is_file():
                continue
            with Image.open(path) as handle:
                loaded[camera_dir.name] = np.array(handle.convert("RGB"))
        return loaded


@dataclass
class WorkspaceStep:
    """One synchronized timestep before the action window is attached.

    Attributes:
        index: Position of this timestep in the synchronized recording.
        timestamp: Synchronization timestamp, in seconds.
        inputs: Current observation, keyed by data type then sensor.
        values: Current sample of every selected stream, used to build windows.
        images: Camera frames as HxWx3 uint8 arrays.
    """

    index: int
    timestamp: float
    inputs: dict[str, dict[str, list[float]]]
    values: dict[str, dict[str, list[float]]]
    images: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class WorkspaceRecording:
    """One recording reduced to the streams the job selected."""

    recording_id: str
    robot_id: str
    steps: list[WorkspaceStep]


def vector_from_sample(sample: Any) -> list[float] | None:
    """Read one sensor sample as a list of floats.

    Args:
        sample: A synchronized sensor value.

    Returns:
        The numeric vector, or None when the sample is not numeric.
    """
    if isinstance(sample, bool) or sample is None:
        return None
    if isinstance(sample, (int, float)):
        return [float(sample)]
    value = getattr(sample, "value", None)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    open_amount = getattr(sample, "open_amount", None)
    if isinstance(open_amount, (int, float)) and not isinstance(open_amount, bool):
        return [float(open_amount)]
    pose = getattr(sample, "pose", None)
    if pose is not None:
        return [float(item) for item in np.asarray(pose).reshape(-1)]
    data = getattr(sample, "data", None)
    if data is not None and not isinstance(data, (str, bytes, dict)):
        try:
            flat = [float(item) for item in np.asarray(data).reshape(-1)]
        except (TypeError, ValueError):
            return None
        if flat:
            return flat
    return None


def image_array(frame: Any) -> np.ndarray | None:
    """Return one camera frame as an HxWx3 uint8 array.

    Args:
        frame: A PIL image or an array-like frame.

    Returns:
        The array, or None when the frame is missing.
    """
    if frame is None:
        return None
    if hasattr(frame, "convert"):
        array = np.asarray(frame.convert("RGB"))
    else:
        array = np.asarray(frame)
    if array.ndim == 3 and array.shape[0] in {1, 3} and array.shape[-1] not in {1, 3}:
        array = np.transpose(array, (1, 2, 0))
    if array.ndim != 3 or array.shape[-1] != 3:
        return None
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return array


def _data_key(data_type: Any) -> str:
    return data_type.value if isinstance(data_type, DataType) else str(data_type)


def recording_from_synced(
    recording: Any,
    input_types: list[str],
    output_types: list[str],
    image_directory: Path | None = None,
) -> WorkspaceRecording:
    """Copy one synchronized recording into the workspace shape.

    Args:
        recording: A ``SynchronizedRecording``. Indexing it loads each point.
        input_types: Observation data type values.
        output_types: Action data type values.
        image_directory: When set, each camera frame is written as a JPEG
            under this workspace and dropped, so the recording does not keep
            the decoded frames.

    Returns:
        The recording's selected streams. Camera frames are on the steps only
        when ``image_directory`` is empty.
    """
    steps = []
    for index in range(len(recording)):
        point = recording[index]
        inputs: dict[str, dict[str, list[float]]] = {}
        values: dict[str, dict[str, list[float]]] = {}
        images: dict[str, np.ndarray] = {}
        for data_type, sensors in point.data.items():
            key = _data_key(data_type)
            if key == DataType.RGB_IMAGES.value:
                if key not in input_types:
                    continue
                for name, camera in sensors.items():
                    array = image_array(getattr(camera, "frame", None))
                    if array is not None:
                        images[str(name)] = array
                continue
            if key not in input_types and key not in output_types:
                continue
            numeric = {}
            for name, sample in sensors.items():
                vector = vector_from_sample(sample)
                if vector is not None:
                    numeric[str(name)] = vector
            if not numeric:
                continue
            values[key] = numeric
            if key in input_types:
                inputs[key] = numeric
        if image_directory is not None:
            if images:
                _write_frame_jpegs(image_directory, str(recording.id), index, images)
            images = {}
        steps.append(
            WorkspaceStep(
                index=index,
                timestamp=float(getattr(point, "timestamp", index)),
                inputs=inputs,
                values=values,
                images=images,
            )
        )
    return WorkspaceRecording(
        recording_id=str(recording.id),
        robot_id=str(getattr(recording, "robot_id", "") or ""),
        steps=steps,
    )


def _windows(
    recording: WorkspaceRecording,
    output_types: list[str],
    horizon: int,
) -> list[tuple[WorkspaceStep, dict[str, dict[str, list[list[float]]]]]]:
    usable = []
    for index, step in enumerate(recording.steps):
        if index + horizon >= len(recording.steps):
            break
        outputs: dict[str, dict[str, list[list[float]]]] = {}
        for data_type in output_types:
            sensors: dict[str, list[list[float]]] = {}
            names = recording.steps[index + 1].values.get(data_type, {})
            for name in names:
                window: list[list[float]] = []
                for future in recording.steps[index + 1 : index + 1 + horizon]:
                    vector = future.values.get(data_type, {}).get(name)
                    if vector is None:
                        window = []
                        break
                    window.append(vector)
                if len(window) == horizon:
                    sensors[name] = window
            if sensors:
                outputs[data_type] = sensors
        if step.inputs and outputs:
            usable.append((step, outputs))
    return usable


def hold_out_ids(recording_ids: list[str]) -> list[str]:
    """Return the recording ids a candidate must not fit on.

    A single recording is used for both, matching the scorer.
    """
    if len(recording_ids) < 2:
        return []
    held = max(1, len(recording_ids) // 5)
    return recording_ids[-held:]


def write_workspace(
    directory: Path,
    recordings: list[WorkspaceRecording],
    input_types: list[str],
    output_types: list[str],
    horizon: int,
    frequency: int,
) -> CodePolicyEpisodes:
    """Write the demonstration directory and the frames the scorer replays.

    Camera frames already written by ``recording_from_synced`` are left on
    disk. Frames still held on a step are written here and then dropped.

    Args:
        directory: Empty directory that becomes the workspace root.
        recordings: Synchronized recordings in dataset order.
        input_types: Observation data type values.
        output_types: Action data type values.
        horizon: Action rows each prediction returns.
        frequency: Synchronization rate in Hz.

    Returns:
        The numeric episodes. Scoring reads camera frames back from ``directory``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    held = set(hold_out_ids([recording.recording_id for recording in recordings]))
    fit_ids = [
        recording.recording_id
        for recording in recordings
        if recording.recording_id not in held
    ]
    manifest = {
        "frequency": frequency,
        "horizon": horizon,
        "input_data_types": input_types,
        "output_data_types": output_types,
        "fit_recording_ids": fit_ids,
        "held_out_recording_ids": [
            recording.recording_id
            for recording in recordings
            if recording.recording_id in held
        ],
        "held_out_frames": {},
    }
    episodes = []
    held_out_frames: dict[str, list[int]] = {}
    for recording in recordings:
        root = directory / "recordings" / recording.recording_id
        root.mkdir(parents=True, exist_ok=True)
        frames = []
        rows = []
        for step, outputs in _windows(recording, output_types, horizon):
            if step.images:
                _write_frame_jpegs(
                    directory, recording.recording_id, step.index, step.images
                )
                step.images = {}
            frames.append(
                CodePolicyFrame(
                    frame=step.index,
                    inputs=step.inputs,
                    outputs=outputs,
                )
            )
            rows.append({
                "frame": step.index,
                "timestamp": step.timestamp,
                "inputs": step.inputs,
                "outputs": outputs,
                "held_out": False,
            })
        if len(recordings) == 1 and frames:
            held_count = max(1, len(frames) // 5)
            for frame, row in zip(frames[-held_count:], rows[-held_count:]):
                frame.held_out = True
                row["held_out"] = True
            held_out_frames[recording.recording_id] = [
                frame.frame for frame in frames if frame.held_out
            ]
        lines = [json.dumps(row) for row in rows]
        (root / "steps.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        episodes.append(
            CodePolicyRecording(
                recording_id=recording.recording_id,
                recording_name=recording.recording_id,
                robot_id=recording.robot_id,
                frames=frames,
            )
        )
    manifest["held_out_frames"] = held_out_frames
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return CodePolicyEpisodes(recordings=episodes)


def pack_workspace(directory: Path, archive: Path) -> None:
    """Write a gzipped tar of the workspace with paths relative to its root."""
    with tarfile.open(archive, "w:gz") as handle:
        for child in sorted(directory.iterdir()):
            handle.add(child, child.name)


def upload_workspace(directory: Path, bridge_url: str, token: str) -> str:
    """Send the workspace to the bridge and return the id it stores.

    Args:
        directory: The workspace root.
        bridge_url: The bridge origin, without a path.
        token: The bearer token the bridge expects.

    Returns:
        The workspace id.

    Raises:
        RuntimeError: The bridge did not accept the archive.
    """
    archive = directory.parent / f"{directory.name}.tar.gz"
    pack_workspace(directory, archive)
    url = urlsplit(bridge_url)
    port = url.port or (443 if url.scheme == "https" else 80)
    connection_type = (
        http.client.HTTPSConnection
        if url.scheme == "https"
        else http.client.HTTPConnection
    )
    connection = connection_type(url.hostname or "127.0.0.1", port, timeout=600)
    try:
        path = f"{url.path.rstrip('/')}/workspace"
        connection.putrequest("POST", path)
        connection.putheader("Content-Type", "application/gzip")
        connection.putheader("Content-Length", str(archive.stat().st_size))
        connection.putheader("Authorization", f"Bearer {token}")
        connection.putheader("ngrok-skip-browser-warning", "1")
        connection.endheaders()
        with archive.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                connection.send(chunk)
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    if response.status != 200:
        detail = body.decode(errors="replace")[:500]
        raise RuntimeError(f"The Claude bridge rejected the workspace: {detail}")
    payload = json.loads(body.decode())
    identifier = payload.get("id") if isinstance(payload, dict) else None
    if not isinstance(identifier, str) or not identifier:
        raise RuntimeError("The Claude bridge did not return a workspace id.")
    return identifier
