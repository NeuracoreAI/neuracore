"""Importer scaffold for LeRobot datasets."""

from __future__ import annotations

import shutil
import traceback
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from lerobot.datasets.backward_compatibility import BackwardCompatibilityError
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.v30.convert_dataset_v21_to_v30 import (
    convert_data,
    convert_episodes_metadata,
    convert_info,
    convert_tasks,
    convert_videos,
)
from neuracore_types import (
    DataType,
    EndEffectorPoseInputTypeConfig,
    JointPositionInputTypeConfig,
)
from neuracore_types.importer.config import LanguageConfig
from neuracore_types.importer.data_config import (
    DepthCameraDataMappingItem,
    PointCloudDataMappingItem,
    RGBCameraDataMappingItem,
)
from neuracore_types.nc_data import DatasetImportConfig
from neuracore_types.timestamps import MICROSECONDS_PER_SECOND, now_us

from neuracore.core.robot import JointInfo
from neuracore.importer.core.base import (
    ImportItem,
    NeuracoreDatasetImporter,
    WorkerError,
)
from neuracore.importer.core.exceptions import ImportError


class LeRobotDatasetImporter(NeuracoreDatasetImporter):
    """Importer for LeRobot datasets (Hugging Face based arrow format)."""

    def __init__(
        self,
        input_dataset_name: str,
        dataset_dir: Path,
        dataset_config: DatasetImportConfig,
        output_dataset_id: str,
        joint_info: dict[str, JointInfo] = {},
        urdf_path: str | None = None,
        ik_init_config: list[float] | None = None,
        dry_run: bool = False,
        suppress_warnings: bool = False,
        max_workers: int | None = 1,
        skip_on_error: str = "episode",
        storage_limit: int = 5 * 1024**3,
        random_sample: int | None = None,
        shared: bool = False,
        debug_target_ee_frame: str | None = None,
        robot_id: str | None = None,
        new_session_label: str | None = None,
        skip_joint_targets_matching_next_state: bool = False,
    ) -> None:
        """Initialize the LeRobot dataset importer.

        Args:
            input_dataset_name: Name of the dataset to import.
            output_dataset_id: Neuracore dataset ID for workers and resume cache.
            dataset_dir: Directory containing the dataset.
            dataset_config: Dataset configuration.
            joint_info: Joint info to use for validation.
            urdf_path: URDF path for robot utilities.
            ik_init_config: Initial joint configuration for IK.
            dry_run: If True, skip actual logging (validation only).
            suppress_warnings: If True, suppress warning messages.
            max_workers: Maximum number of worker processes.
            skip_on_error: "episode" to skip a failed episode; "step" to skip only
                failing steps; "all" to abort on the first error.
            random_sample: If set, import only this many episodes chosen at random.
            storage_limit: If set, pause when disk usage reaches this (bytes).
            shared: Whether the dataset should be shared/open-source.
            debug_target_ee_frame: Optional end-effector frame name used
                to log target joint actions as end-effector target poses
                for debugging.
            robot_id: ID of the Neuracore robot the workers record for.
            new_session_label: Imports into a separate session labelled with
                this name instead of resuming an earlier import of the items.
            skip_joint_targets_matching_next_state: If True, omit
                JOINT_TARGET_POSITIONS when they match the next step's joint
                positions. Defaults to False, so mapped joint targets are kept.
        """
        super().__init__(
            dataset_dir=dataset_dir,
            dataset_config=dataset_config,
            output_dataset_id=output_dataset_id,
            max_workers=max_workers,
            joint_info=joint_info,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            dry_run=dry_run,
            suppress_warnings=suppress_warnings,
            skip_on_error=skip_on_error,
            random_sample=random_sample,
            storage_limit=storage_limit,
            shared=shared,
            debug_target_ee_frame=debug_target_ee_frame,
            robot_id=robot_id,
            new_session_label=new_session_label,
            skip_joint_targets_matching_next_state=(
                skip_joint_targets_matching_next_state
            ),
        )
        self.dataset_name = input_dataset_name
        self.dataset_dir = Path(dataset_dir)
        self.dataset_root = self.dataset_dir

        meta = self._load_metadata()
        self.num_episodes = meta.total_episodes
        self.episode_ids = self._metadata_episode_ids(meta)
        self.camera_keys = list(meta.camera_keys)
        self.frequency = self._resolve_frequency(meta.fps)

        self._dataset: LeRobotDataset | None = None

    def __getstate__(self) -> dict:
        """Drop worker-local handles when pickling for multiprocessing."""
        state = self.__dict__.copy()
        state.pop("_dataset", None)
        return state

    def build_work_items(self) -> Sequence[ImportItem]:
        """Build work items for the dataset importer."""
        return [
            ImportItem(index=i, metadata={"episode_id": episode_id})
            for i, episode_id in enumerate(self.episode_ids)
        ]

    def item_key(self, item: ImportItem) -> str:
        """Key an item by its LeRobot episode index."""
        return str(item.metadata["episode_id"])

    def prepare_worker(
        self, worker_id: int, chunk: Sequence[ImportItem] | None = None
    ) -> None:
        """Prepare the worker for the dataset importer."""
        super().prepare_worker(worker_id, chunk)
        self._dataset = self._load_dataset()

    def import_item(self, item: ImportItem) -> None:
        """Import a single episode to the dataset importer."""
        self._reset_episode_state()
        if self._dataset is None:
            raise ImportError("Worker dataset was not initialized.")
        episode_id = item.metadata["episode_id"]

        if self.frequency is None:
            raise ImportError("Frequency is required for importing episodes.")
        base_us = now_us()
        recording_stop_us = base_us
        worker_label = (
            f"worker {self._worker_id}" if self._worker_id is not None else "worker 0"
        )
        self.logger.info(
            "[%s] Importing episode %s (%s/%s)",
            worker_label,
            episode_id,
            item.index + 1,
            self.num_episodes,
        )
        step_iter, total_steps = self._iter_episode_steps(self._dataset, episode_id)
        if total_steps == 0:
            # An empty recording would still count as the episode being saved.
            raise ImportError(f"Episode {episode_id} has no frames.")
        if not self.dry_run:
            self._start_recording(item, base_us / MICROSECONDS_PER_SECOND)
        self._emit_progress(
            item.index, step=0, total_steps=total_steps, episode_label=str(episode_id)
        )
        for step_idx, step_data in enumerate(step_iter, start=1):
            self._reset_step_state()
            timestamp_us = self._step_timestamp_us(base_us, step_idx, self.frequency)
            recording_stop_us = self._step_timestamp_us(
                base_us, step_idx + 1, self.frequency
            )
            try:
                self._record_step(step_data, timestamp_us / MICROSECONDS_PER_SECOND)
            except Exception as exc:  # noqa: BLE001
                if self.skip_on_error == "step":
                    if self._error_queue is not None:
                        self._error_queue.put(
                            WorkerError(
                                worker_id=self._worker_id or 0,
                                item_index=item.index,
                                message=f"Step {step_idx}: {exc}",
                                traceback=traceback.format_exc(),
                            )
                        )
                    self._log_worker_error(
                        self._worker_id or 0, item.index, f"Step {step_idx}: {exc}"
                    )
                    continue
                raise
            self._emit_progress(
                item.index,
                step=step_idx,
                total_steps=total_steps,
                episode_label=str(episode_id),
            )
        if not self.dry_run:
            self._stop_recording(recording_stop_us / MICROSECONDS_PER_SECOND)
        self.logger.info("[%s] Completed episode %s", worker_label, episode_id)

    def _convert_v21_to_v30(self) -> None:
        """Convert a v2.1 dataset in-place to v3.0 format required by lerobot>=0.4.x."""
        root = self.dataset_root
        new_root = root.parent / f"{root.name}_v30"
        old_root = root.parent / f"{root.name}_old"
        self.logger.info(
            "Converting dataset '%s' from v2.1 to v3.0 format at %s",
            self.dataset_name,
            root,
        )
        if new_root.is_dir():
            shutil.rmtree(new_root)
        convert_info(
            root, new_root, data_file_size_in_mb=100, video_file_size_in_mb=200
        )
        convert_tasks(root, new_root)
        episodes_metadata = convert_data(root, new_root, data_file_size_in_mb=100)
        episodes_videos_metadata = convert_videos(
            root, new_root, video_file_size_in_mb=200
        )
        convert_episodes_metadata(
            root, new_root, episodes_metadata, episodes_videos_metadata
        )
        shutil.move(str(root), str(old_root))
        shutil.move(str(new_root), str(root))
        self.logger.info(
            "Conversion complete. Original dataset preserved at %s", old_root
        )

    def _load_metadata(self) -> LeRobotDatasetMetadata:
        """Fetch metadata without pulling down the entire dataset."""
        try:
            ds_meta = LeRobotDatasetMetadata(self.dataset_name, root=self.dataset_root)
        except BackwardCompatibilityError:
            self._convert_v21_to_v30()
            ds_meta = LeRobotDatasetMetadata(self.dataset_name, root=self.dataset_root)
        self.logger.info(
            "Dataset metadata loaded: name=%s root=%s episodes=%s "
            "camera_keys=%s fps=%s",
            self.dataset_name,
            self.dataset_root,
            ds_meta.total_episodes,
            ds_meta.camera_keys,
            ds_meta.fps,
        )
        return ds_meta

    def _resolve_frequency(self, meta_frequency: float | None) -> float:
        """Pick the frequency from config or dataset metadata."""
        if self.data_config.frequency is not None:
            if meta_frequency and meta_frequency != self.data_config.frequency:
                self.logger.warning(
                    "Dataset FPS %s does not match configured FPS %s",
                    meta_frequency,
                    self.data_config.frequency,
                )
            return self.data_config.frequency
        if meta_frequency is None:
            raise ImportError(
                "Frequency not provided in config and missing from metadata."
            )
        return float(meta_frequency)

    def _load_dataset(self) -> LeRobotDataset:
        """Load the actual dataset."""
        self.logger.info(
            "Loading LeRobot dataset '%s' from %s", self.dataset_name, self.dataset_root
        )
        try:
            return LeRobotDataset(self.dataset_name, root=self.dataset_root)
        except Exception as exc:  # noqa: BLE001 - provide clear context
            raise ImportError(
                f"Failed to load LeRobot dataset '{self.dataset_name}' "
                f"from '{self.dataset_root}': {exc}"
            ) from exc

    @staticmethod
    def _metadata_episode_ids(meta: LeRobotDatasetMetadata) -> list[int]:
        """Return sorted episode ids listed in the dataset metadata."""
        episodes = getattr(meta, "episodes", None)
        if episodes is None:
            return list(range(meta.total_episodes))
        return sorted({int(ep) for ep in episodes["episode_index"]})

    def _iter_episode_steps(
        self, ds: LeRobotDataset, episode_id: int
    ) -> tuple[Iterable[dict], int]:
        """Yield step dictionaries for a single episode along with step count."""
        ep_rows = ds.hf_dataset.filter(
            lambda row, target=episode_id: row["episode_index"] == target
        ).sort("frame_index")
        total_steps = len(ep_rows)
        if "index" in ep_rows.column_names:
            indices = [int(i) for i in ep_rows["index"]]
            return (ds[i] for i in indices), total_steps
        return (ep_rows[i] for i in range(total_steps)), total_steps

    def _resolve_source_path(self, source: Any, source_name: str | None) -> Any:
        if not source_name:
            return source
        return source[source_name]

    def _record_step(self, step_data: dict, timestamp: float) -> None:
        """Record a single step to Neuracore."""
        for data_type, import_config in self.ordered_import_configs:
            source_prefix = import_config.source

            ik_requested = (
                data_type == DataType.JOINT_POSITIONS
                and import_config.format.joint_position_input_type
                == JointPositionInputTypeConfig.END_EFFECTOR
            )
            fk_requested = (
                data_type == DataType.END_EFFECTOR_POSES
                and import_config.format.ee_pose_input_type
                == EndEffectorPoseInputTypeConfig.JOINT_POSITIONS
            )

            for item in import_config.mapping:
                if ik_requested or fk_requested:
                    self._log_data(
                        data_type,
                        None,
                        item,
                        import_config.format,
                        timestamp,
                    )
                else:
                    source_data = self._extract_source_data(
                        source=step_data,
                        item=item,
                        import_source_path=source_prefix,
                        data_type=data_type,
                    )

                    if not (
                        data_type == DataType.LANGUAGE
                        and import_config.format.language_type == LanguageConfig.STRING
                    ):
                        source_data = self._convert_source_data(
                            source_data=source_data,
                            data_type=data_type,
                            item_name=item.name,
                        )

                    extrinsics, intrinsics = None, None
                    if isinstance(
                        item,
                        (
                            RGBCameraDataMappingItem,
                            DepthCameraDataMappingItem,
                            PointCloudDataMappingItem,
                        ),
                    ):
                        if item.extrinsics_source is not None:
                            key = (
                                f"{source_prefix}.{item.extrinsics_source}"
                                if source_prefix
                                else item.extrinsics_source
                            )
                            extrinsics = item.extrinsics_transforms(
                                self._convert_source_data(
                                    source_data=step_data[key],
                                    data_type=data_type,
                                    item_name=item.extrinsics_source,
                                )
                            )
                        if item.intrinsics_source is not None:
                            key = (
                                f"{source_prefix}.{item.intrinsics_source}"
                                if source_prefix
                                else item.intrinsics_source
                            )
                            intrinsics = item.intrinsics_transforms(
                                self._convert_source_data(
                                    source_data=step_data[key],
                                    data_type=data_type,
                                    item_name=item.intrinsics_source,
                                )
                            )

                    self._log_data(
                        data_type,
                        source_data,
                        item,
                        import_config.format,
                        timestamp,
                        extrinsics=extrinsics,
                        intrinsics=intrinsics,
                    )
