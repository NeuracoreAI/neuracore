"""Export synchronized Neuracore recordings to LeRobot v3.0 dataset files."""

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
from neuracore_types import DataType
from neuracore_types.utils.name_utils import to_safe_name

from neuracore.core.data.dataset import Dataset
from neuracore.core.data.recording import Recording
from neuracore.exporter.export import DatasetExporter, ExportFile, export_recordings

LEROBOT_CODEBASE_VERSION = "v3.0"
DATA_PATH = "data/chunk-000/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-000/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-000/file-000.parquet"

logger = logging.getLogger(__name__)


def _discard(path: Path) -> None:
    """Delete one leftover file without hiding the export error."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Failed to delete %s during export cleanup", path)


class _RunningImageStats:
    """Per-channel image moments, updated one frame at a time.

    The result matches stacking every frame, dividing by 255 and reducing over
    frames and pixels. ``count`` stays the number of frames, which is what
    LeRobot records and what episode aggregation weights by.
    """

    def __init__(self) -> None:
        self._frames = 0
        self._pixels_per_frame = 0
        self._min: np.ndarray | None = None
        self._max: np.ndarray | None = None
        self._sum: np.ndarray | None = None
        self._sum_of_squares: np.ndarray | None = None

    def update(self, frame: np.ndarray) -> None:
        """Include one HWC frame."""
        values = frame.astype(np.float64) / 255.0
        channel_min = values.min(axis=(0, 1))
        channel_max = values.max(axis=(0, 1))
        channel_sum = values.sum(axis=(0, 1))
        channel_sum_of_squares = np.square(values).sum(axis=(0, 1))
        if self._sum is None:
            self._min = channel_min
            self._max = channel_max
            self._sum = channel_sum
            self._sum_of_squares = channel_sum_of_squares
            self._pixels_per_frame = int(values.shape[0] * values.shape[1])
        else:
            assert self._min is not None and self._max is not None
            assert self._sum_of_squares is not None
            np.minimum(self._min, channel_min, out=self._min)
            np.maximum(self._max, channel_max, out=self._max)
            self._sum += channel_sum
            self._sum_of_squares += channel_sum_of_squares
        self._frames += 1

    def to_dict(self) -> dict[str, list]:
        """Return LeRobot's min/max/mean/std/count layout."""
        if (
            self._frames == 0
            or self._min is None
            or self._max is None
            or self._sum is None
            or self._sum_of_squares is None
        ):
            raise RuntimeError("Image statistics need at least one frame.")
        pixels = self._frames * self._pixels_per_frame
        mean = self._sum / pixels
        variance = np.maximum(self._sum_of_squares / pixels - np.square(mean), 0.0)
        std = np.sqrt(variance)
        return {
            "min": self._min.reshape(-1, 1, 1).tolist(),
            "max": self._max.reshape(-1, 1, 1).tolist(),
            "mean": mean.reshape(-1, 1, 1).tolist(),
            "std": std.reshape(-1, 1, 1).tolist(),
            "count": [self._frames],
        }


class _Mp4Stream:
    """H.264 writer that muxes one RGB frame at a time."""

    def __init__(self, path: Path, fps: int, height: int, width: int) -> None:
        import av

        self.path = path
        self._container = av.open(str(path), mode="w", format="mp4")
        stream = self._container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        self._stream = stream
        self._closed = False

    def write(self, frame: np.ndarray) -> None:
        """Encode one HWC uint8 RGB frame."""
        import av

        packet_frame = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(frame), format="rgb24"
        )
        for packet in self._stream.encode(packet_frame):
            self._container.mux(packet)

    def finish(self) -> None:
        """Flush delayed frames and close the container."""
        if self._closed:
            return
        self._closed = True
        try:
            for packet in self._stream.encode():
                self._container.mux(packet)
        finally:
            self._container.close()

    def abort(self) -> None:
        """Close the container without flushing a completed file."""
        if self._closed:
            return
        self._closed = True
        self._container.close()


class LeRobotExporter(DatasetExporter):
    """Write a LeRobot v3.0 dataset: one parquet and video set per recording.

    Every recording is synchronized at a fixed frequency and must share the same
    optional joint names (``JOINT_POSITIONS``, exported as ``observation.state``),
    the same optional target joints (``JOINT_TARGET_POSITIONS``, exported as
    ``action``) and the same optional RGB cameras (``observation.images.<name>``),
    since LeRobot datasets require one feature layout across all episodes. Other
    Neuracore data types (grippers, end-effector poses, point clouds, depth) are
    not exported.

    Each recording has its own data/video files to preserve atomic publication
    and cleanup on failure. v3 metadata maps episodes to these files and records
    their frame ranges and video offsets. All files use a single chunk directory.
    """

    format_name = "neuracore-lerobot-v3.0"

    def __init__(self, fps: int) -> None:
        """Create a writer that synchronizes every recording at ``fps`` Hz."""
        if fps <= 0:
            raise ValueError("fps must be positive.")
        self.fps = fps
        self.output: Path | None = None
        self._schema: tuple[list[str], list[str], list[str]] | None = None
        self._robot_type: str | None = None
        self._camera_sizes: dict[str, tuple[int, int]] = {}
        self._tasks: dict[str, int] = {}
        self._episodes: list[dict] = []
        self._episode_stats: list[dict] = []
        self._total_frames = 0

    @staticmethod
    def _vector_stats(array: np.ndarray) -> dict[str, list]:
        """Per-column min/max/mean/std/count for an ``(n, d)`` array."""
        return {
            "min": np.min(array, axis=0).tolist(),
            "max": np.max(array, axis=0).tolist(),
            "mean": np.mean(array, axis=0).tolist(),
            "std": np.std(array, axis=0).tolist(),
            "count": [len(array)],
        }

    @staticmethod
    def _write_atomic(destination: Path, write_fn: Callable[[Path], None]) -> None:
        """Write via a sibling ``.partial`` file, publishing only on success."""
        partial = destination.with_suffix(destination.suffix + ".partial")
        try:
            write_fn(partial)
            partial.rename(destination)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

    def check_dependencies(self) -> None:
        """Require parquet and task-table support; video encoding uses core av."""
        try:
            import pandas  # noqa: F401
            import pyarrow  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "LeRobot export requires optional dependencies: "
                'pip install "neuracore[export]"'
            ) from exc

    def validate_recording(self, recording: Recording) -> None:
        """Require a complete sensor manifest with a layout shared across recordings."""
        if recording.end_time is None or recording.deleted:
            raise ValueError(
                f"Recording {recording.name} is not a completed recording."
            )
        manifest = recording.sensor_manifest
        if not manifest or set(manifest) != set(recording.data_types):
            raise ValueError(
                f"Recording {recording.name} has no complete sensor manifest. "
                "This exporter requires recordings with a stored sensor manifest. "
                "Please delete this recording or contact support if you believe "
                "this is an error."
            )

        for data_type, names in manifest.items():
            DataType(data_type)
            if not names or len(set(names)) != len(names):
                raise ValueError(f"Invalid sensor manifest for {recording.name}.")
            for name in names:
                if not isinstance(name, str) or not name or name in (".", ".."):
                    raise ValueError("Invalid sensor name in recording manifest.")
        schema = (
            sorted(manifest.get(DataType.JOINT_POSITIONS, [])),
            sorted(manifest.get(DataType.JOINT_TARGET_POSITIONS, [])),
            sorted(manifest.get(DataType.RGB_IMAGES, [])),
        )
        if self._schema is None:
            self._schema = schema
            self._robot_type = recording.robot_id
        elif schema != self._schema:
            raise ValueError(
                f"Recording {recording.name} has a different joint/camera layout than "
                "the rest of the dataset. LeRobot export requires every recording to "
                "share the same observation.state, action and camera names."
            )

    def prepare(self, dataset: Dataset, output: Path) -> None:
        """Create the LeRobot directory layout."""
        if self._schema is None:
            raise RuntimeError("Validate recordings before preparing the exporter.")
        self.output = output
        (output / "meta").mkdir(parents=True)

    def write_recording(self, index: int, recording: Recording) -> list[ExportFile]:
        """Synchronize one recording and publish its parquet and video files.

        Camera frames are encoded as they are read. A recording's decoded frames
        are much larger than the export container's memory limit, so they are
        not retained for a later pass.
        """
        if self.output is None or self._schema is None:
            raise RuntimeError("Prepare the exporter before writing recordings.")
        state_names, action_names, camera_names = self._schema

        synced = recording.synchronize(frequency=self.fps)
        num_frames = len(synced)
        if num_frames == 0:
            raise ValueError(
                f"Recording {recording.name} has no frames at {self.fps} fps."
            )

        states = (
            np.empty((num_frames, len(state_names)), dtype=np.float32)
            if state_names
            else None
        )
        actions = (
            np.empty((num_frames, len(action_names)), dtype=np.float32)
            if action_names
            else None
        )
        image_stats = {name: _RunningImageStats() for name in camera_names}
        streams: dict[str, _Mp4Stream] = {}
        task_text = recording.name

        parquet_path = self.output / DATA_PATH.format(file_index=index)
        video_paths = {
            name: (
                self.output
                / VIDEO_PATH.format(
                    video_key=f"observation.images.{to_safe_name(name)}",
                    file_index=index,
                )
            )
            for name in camera_names
        }
        for path in [parquet_path, *video_paths.values()]:
            path.parent.mkdir(parents=True, exist_ok=True)

        published: list[Path] = []
        try:
            for i, point in enumerate(synced):
                if states is not None:
                    joints = point.data[DataType.JOINT_POSITIONS]
                    states[i] = [joints[name].value for name in state_names]
                if actions is not None:
                    targets = point.data[DataType.JOINT_TARGET_POSITIONS]
                    actions[i] = [targets[name].value for name in action_names]
                for name in camera_names:
                    frame = np.array(point.data[DataType.RGB_IMAGES][name].frame)
                    stream = streams.get(name)
                    if stream is None:
                        height, width = int(frame.shape[0]), int(frame.shape[1])
                        self._camera_sizes.setdefault(name, (width, height))
                        partial_path = video_paths[name].with_suffix(
                            video_paths[name].suffix + ".partial"
                        )
                        stream = _Mp4Stream(partial_path, self.fps, height, width)
                        streams[name] = stream
                    stream.write(frame)
                    image_stats[name].update(frame)
                if i == 0:
                    language = point.data.get(DataType.LANGUAGE)
                    if language:
                        task_text = next(iter(language.values())).text

            for name, stream in streams.items():
                stream.finish()
                partial_path = video_paths[name].with_suffix(
                    video_paths[name].suffix + ".partial"
                )
                partial_path.rename(video_paths[name])
                published.append(video_paths[name])

            task_index = self._tasks.setdefault(task_text, len(self._tasks))
            frame_index = np.arange(num_frames, dtype=np.int64)
            episode_index = np.full(num_frames, index, dtype=np.int64)
            dataset_index = frame_index + self._total_frames
            timestamp = (frame_index / self.fps).astype(np.float32)
            task_index_col = np.full(num_frames, task_index, dtype=np.int64)

            import pyarrow as pa
            import pyarrow.parquet as pq

            float_list = pa.list_(pa.float32())
            columns: dict[str, pa.Array] = {
                "timestamp": pa.array(timestamp, type=pa.float32()),
                "frame_index": pa.array(frame_index, type=pa.int64()),
                "episode_index": pa.array(episode_index, type=pa.int64()),
                "index": pa.array(dataset_index, type=pa.int64()),
                "task_index": pa.array(task_index_col, type=pa.int64()),
            }
            if states is not None:
                columns["observation.state"] = pa.array(
                    states.tolist(), type=float_list
                )
            if actions is not None:
                columns["action"] = pa.array(actions.tolist(), type=float_list)

            self._write_atomic(
                parquet_path, lambda p: pq.write_table(pa.table(columns), p)
            )
            published.append(parquet_path)
        except BaseException:
            try:
                for stream in streams.values():
                    try:
                        stream.abort()
                    except Exception:
                        logger.exception(
                            "Failed to close %s during export cleanup", stream.path
                        )
            finally:
                for path in (*published, *video_paths.values(), parquet_path):
                    _discard(path)
                    _discard(path.with_suffix(path.suffix + ".partial"))
            raise

        episode = {
            "episode_index": index,
            "tasks": [task_text],
            "length": num_frames,
            "dataset_from_index": self._total_frames,
            "dataset_to_index": self._total_frames + num_frames,
            "data/chunk_index": 0,
            "data/file_index": index,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for name in camera_names:
            prefix = f"videos/observation.images.{to_safe_name(name)}"
            episode.update({
                f"{prefix}/chunk_index": 0,
                f"{prefix}/file_index": index,
                f"{prefix}/from_timestamp": 0.0,
                f"{prefix}/to_timestamp": num_frames / self.fps,
            })
        stats = {
            name: self._vector_stats(values.astype(np.float64).reshape(-1, 1))
            for name, values in {
                "timestamp": timestamp,
                "frame_index": frame_index,
                "episode_index": episode_index,
                "index": dataset_index,
                "task_index": task_index_col,
            }.items()
        }
        if states is not None:
            stats["observation.state"] = self._vector_stats(states)
        if actions is not None:
            stats["action"] = self._vector_stats(actions)
        for name in camera_names:
            stats[f"observation.images.{to_safe_name(name)}"] = image_stats[
                name
            ].to_dict()
        self._episode_stats.append(stats)
        for feature, feature_stats in stats.items():
            for statistic, value in feature_stats.items():
                episode[f"stats/{feature}/{statistic}"] = value
        self._episodes.append(episode)
        self._total_frames += num_frames

        files = [ExportFile(str(parquet_path.relative_to(self.output)), recording.id)]
        for video_path in video_paths.values():
            relative_path = str(video_path.relative_to(self.output))
            files.append(ExportFile(relative_path, recording.id))
        return files

    def _aggregate_stats(self) -> dict[str, dict[str, list]]:
        """Combine episode moments, weighted by their frame counts."""
        aggregated = {}
        for feature in self._episode_stats[0]:
            stats = [episode[feature] for episode in self._episode_stats]
            means = np.asarray([stat["mean"] for stat in stats], dtype=np.float64)
            variances = (
                np.asarray([stat["std"] for stat in stats], dtype=np.float64) ** 2
            )
            counts = np.asarray([stat["count"][0] for stat in stats])
            mean = np.average(means, axis=0, weights=counts)
            variance = np.average(
                variances + (means - mean) ** 2, axis=0, weights=counts
            )
            aggregated[feature] = {
                "min": np.min([stat["min"] for stat in stats], axis=0).tolist(),
                "max": np.max([stat["max"] for stat in stats], axis=0).tolist(),
                "mean": mean.tolist(),
                "std": np.sqrt(variance).tolist(),
                "count": [int(counts.sum())],
            }
        return aggregated

    def finalize(self) -> list[ExportFile]:
        """Write dataset-wide metadata and finish the export."""
        if self.output is None or self._schema is None:
            raise RuntimeError("Prepare the LeRobot exporter before finalizing.")
        state_names, action_names, camera_names = self._schema

        features: dict[str, dict[str, object]] = {}
        if state_names:
            features["observation.state"] = {
                "dtype": "float32",
                "shape": [len(state_names)],
                "names": state_names,
            }
        if action_names:
            features["action"] = {
                "dtype": "float32",
                "shape": [len(action_names)],
                "names": action_names,
            }
        for name in camera_names:
            width, height = self._camera_sizes[name]
            features[f"observation.images.{to_safe_name(name)}"] = {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channels"],
                "info": {
                    "video.fps": self.fps,
                    "video.height": height,
                    "video.width": width,
                    "video.channels": 3,
                    "video.codec": "h264",
                    "video.pix_format": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            }
        features.update({
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        })

        info = {
            "codebase_version": LEROBOT_CODEBASE_VERSION,
            "robot_type": self._robot_type,
            "total_episodes": len(self._episodes),
            "total_frames": self._total_frames,
            "total_tasks": len(self._tasks),
            "chunks_size": max(1000, len(self._episodes)),
            "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200,
            "fps": self.fps,
            "splits": {"train": f"0:{len(self._episodes)}"},
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH if camera_names else None,
            "features": features,
        }
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        # LeRobot looks up task text through the pandas index, not a data column.
        tasks = pd.DataFrame(
            {"task_index": list(self._tasks.values())}, index=list(self._tasks)
        )
        episodes = pa.Table.from_pylist(self._episodes)
        stats = self._aggregate_stats()
        meta = self.output / "meta"
        episodes_path = self.output / EPISODES_PATH
        episodes_path.parent.mkdir(parents=True, exist_ok=True)
        files = {
            meta / "info.json": lambda p: p.write_text(json.dumps(info, indent=4)),
            meta / "tasks.parquet": lambda p: tasks.to_parquet(p),
            episodes_path: lambda p: pq.write_table(episodes, p),
            meta / "stats.json": lambda p: p.write_text(json.dumps(stats, indent=4)),
        }
        written: list[Path] = []
        try:
            for path, write_fn in files.items():
                self._write_atomic(path, write_fn)
                written.append(path)
        except BaseException:
            for path in written:
                path.unlink(missing_ok=True)
            raise

        self.output = None
        return [ExportFile(str(path.relative_to(meta.parent))) for path in files]

    def abort(self) -> None:
        """Reset the writer; individual writes clean up their own partial files."""
        self.output = None


def export_dataset_lerobot(
    dataset: Dataset,
    output: Path,
    fps: int,
    progress: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Export LeRobot using the shared workflow, retaining the original Python API."""
    return export_recordings(
        dataset, list(dataset), output, LeRobotExporter(fps), progress=progress
    )
