"""Dataset import utilities for processing and importing datasets to Neuracore."""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from neuracore_types import IMPORT_SESSION_LABEL_MAX_LENGTH, DataType
from neuracore_types.importer.config import (
    DatasetTypeConfig,
    JointPositionInputTypeConfig,
)
from neuracore_types.nc_data import DatasetImportConfig
from rich.logging import RichHandler

import neuracore as nc
from neuracore.core.config.get_current_org import get_current_org
from neuracore.core.data.dataset import Dataset
from neuracore.core.exceptions import DatasetError, RobotArchivedError
from neuracore.core.robot import Robot, list_organization_robots
from neuracore.core.robot import resolve as resolve_robot
from neuracore.importer.core.dataset_detector import (
    DatasetDetector,
    iter_first_two_levels,
)
from neuracore.importer.core.exceptions import (
    CLIError,
    ConfigLoadError,
    DatasetDetectionError,
    DatasetOperationError,
    ImporterError,
)
from neuracore.importer.core.robot_utils import RobotUtils
from neuracore.importer.core.utils import populate_robot_info
from neuracore.importer.core.validation import (
    validate_dataset_config_against_robot_model,
)
from neuracore.importer.lerobot_importer import LeRobotDatasetImporter
from neuracore.importer.mcap.mcap_importer import MCAPDatasetImporter
from neuracore.importer.rlds_tfds_importer import (
    RLDSDatasetImporter,
    TFDSDatasetImporter,
)

logger = logging.getLogger(__name__)
DATASET_DELETE_TIMEOUT_S = 300.0
DATASET_DELETE_POLL_INTERVAL_S = 30.0

# Setup rich handler for colorful logging output in the importer module
importer_logger = logging.getLogger("neuracore.importer")
if not any(isinstance(handler, RichHandler) for handler in importer_logger.handlers):
    rich_handler = RichHandler(rich_tracebacks=True, markup=False)
    rich_handler.setFormatter(logging.Formatter("%(message)s"))
    importer_logger.addHandler(rich_handler)
importer_logger.setLevel(logging.INFO)
importer_logger.propagate = True


def load_dataset_config(path: Path) -> DatasetImportConfig:
    """Read the user-provided YAML/JSON into a strongly typed config."""
    try:
        return DatasetImportConfig.from_file(path)
    except Exception as exc:  # noqa: BLE001 - show root cause to user
        raise ConfigLoadError(f"Failed to load dataset config '{path}': {exc}") from exc


def load_or_detect_dataset_type(
    dataconfig: DatasetImportConfig, dataset_dir: Path
) -> DatasetTypeConfig:
    """Prefer the explicit dataset type in config, otherwise auto-detect."""
    if dataconfig.dataset_type:
        return dataconfig.dataset_type

    try:
        detected = detect_dataset_type(dataset_dir)
        logger.info("Detected dataset type: %s", detected.value.upper())
        return detected
    except Exception as exc:  # noqa: BLE001 - surface detection failure
        raise DatasetDetectionError(str(exc)) from exc


def cli_args_validation(args: SimpleNamespace) -> None:
    """Validate the provided arguments."""
    for path in [args.dataset_config, args.dataset_dir]:
        if not path.exists():
            raise CLIError(f"Path does not exist: {path}")
    if args.robot_dir and not args.robot_dir.exists():
        raise CLIError(f"Robot description directory does not exist: {args.robot_dir}")
    if args.new_session is not None and not (
        1 <= len(args.new_session) <= IMPORT_SESSION_LABEL_MAX_LENGTH
    ):
        raise CLIError(
            f"--new-session must be 1 to {IMPORT_SESSION_LABEL_MAX_LENGTH} characters."
        )


def detect_dataset_type(dataset_dir: Path) -> DatasetTypeConfig:
    """Detect whether the dataset is MCAP, TFDS, RLDS, or LeRobot."""
    detector = DatasetDetector()
    try:
        return detector.detect(dataset_dir)
    except DatasetDetectionError as exc:
        # Preserve previous ValueError interface for callers/tests
        raise ValueError(str(exc)) from exc


def _resolve_robot_descriptions(
    config_urdf_path: str | None,
    config_mjcf_path: str | None,
    robot_dir: Path | None,
) -> tuple[str | None, str | None]:
    """Pick the first matching URDF and MJCF files by extension."""
    urdf_path: str | None = None
    mjcf_path: str | None = None
    suffix_to_target = {".urdf": "urdf", ".xml": "mjcf", ".mjcf": "mjcf"}
    candidates = [
        Path(p)
        for p in (
            config_urdf_path,
            config_mjcf_path,
            robot_dir,
        )
        if p
    ]

    for candidate in candidates:
        if urdf_path and mjcf_path:
            break
        if candidate.is_file():
            target = suffix_to_target.get(candidate.suffix.lower())
            if target == "urdf" and urdf_path is None:
                urdf_path = str(candidate)
            elif target == "mjcf" and mjcf_path is None:
                mjcf_path = str(candidate)
            continue
        if candidate.is_dir():
            for path in iter_first_two_levels(candidate):
                if not path.is_file():
                    continue
                target = suffix_to_target.get(path.suffix.lower())
                if target == "urdf" and urdf_path is None:
                    urdf_path = str(path)
                elif target == "mjcf" and mjcf_path is None:
                    mjcf_path = str(path)
                if urdf_path and mjcf_path:
                    break

    return urdf_path, mjcf_path


def _robot_exists(robot_name: str) -> bool:
    """Return whether a robot with the given name already exists (incl. archived)."""
    org_id = get_current_org()
    for is_shared in (False, True):
        robots = list_organization_robots(org_id, is_shared=is_shared, mode="mixed")
        if any(robot.get("name") == robot_name for robot in robots):
            return True
    return False


def _connect_import_robot(
    robot_name: str,
    urdf_path: str | None,
    mjcf_path: str | None,
    overwrite: bool,
    shared: bool,
) -> tuple[Robot, bool]:
    """Resolve the import robot, unarchiving it if the server refuses it.

    The importer archives the robots it creates, so importing into the same
    robot again finds it archived. No robot instance is registered: workers
    record through an import session instead.

    Returns:
        The resolved robot, and whether this call unarchived it.

    Raises:
        RobotError: If the robot is archived and cannot be unarchived.
    """

    def connect() -> Robot:
        return resolve_robot(
            robot_name=robot_name,
            urdf_path=urdf_path,
            mjcf_path=mjcf_path,
            overwrite=overwrite,
            shared=shared,
        )

    try:
        return connect(), False
    except RobotArchivedError:
        logger.info("Robot '%s' is archived; unarchiving it to import.", robot_name)
        Robot(robot_name=robot_name, instance=None, shared=shared).set_archived(False)
        return connect(), True


def _run_import(
    dataset_config: Path,
    dataset_dir: Path,
    robot_dir: Path | None = None,
    overwrite: bool = False,
    shared: bool = False,
    dry_run: bool = False,
    skip_on_error: str = "episode",
    suppress_validation_warnings: bool = False,
    max_workers: int | None = 1,
    storage_limit: int = 5 * 1024**3,
    random_sample: int | None = None,
    debug_target_ee_frame: str | None = None,
    new_session: str | None = None,
    skip_joint_targets_matching_next_state: bool = False,
) -> None:
    """Execute the dataset import workflow."""
    args = SimpleNamespace(
        dataset_config=dataset_config,
        dataset_dir=dataset_dir,
        robot_dir=robot_dir,
        overwrite=overwrite,
        shared=shared,
        dry_run=dry_run,
        skip_on_error=skip_on_error,
        no_validation_warnings=suppress_validation_warnings,
        max_workers=max_workers,
        random_sample=random_sample,
        storage_limit=storage_limit,
        debug_target_ee_frame=debug_target_ee_frame,
        new_session=new_session,
        skip_joint_targets_matching_next_state=(skip_joint_targets_matching_next_state),
    )

    cli_args_validation(args)

    logger.info(
        "Starting dataset import | dataset_config=%s | dataset_dir=%s | robot_dir=%s",
        args.dataset_config,
        args.dataset_dir,
        args.robot_dir,
    )

    dataconfig = load_dataset_config(dataset_config)

    dataset_type = load_or_detect_dataset_type(dataconfig, dataset_dir)

    output_dataset = dataconfig.output_dataset
    if not output_dataset or not output_dataset.name:
        raise CLIError("'output_dataset.name' is required in the dataset config.")

    nc.login()

    dataset_name = output_dataset.name
    dataset = Dataset.get_by_name(dataset_name, non_exist_ok=True)
    dry_run_cleanup_dataset = False
    if dataset is not None:
        if args.overwrite:
            logger.warning(
                "Dataset '%s' already exists. Overwrite requested; "
                "deleting existing dataset.",
                dataset_name,
            )
            deleted_dataset_id = dataset.id
            try:
                dataset.delete()
            except Exception as exc:  # noqa: BLE001 - preserve traceback for user
                raise DatasetOperationError(
                    f"Failed to delete dataset '{dataset_name}': {exc}"
                ) from exc
            logger.info("Deleting existing dataset '%s'.", dataset_name)
            dataset = None
        else:
            logger.warning(
                "Dataset '%s' already exists; new data will be appended.",
                dataset_name,
            )
            deleted_dataset_id = None
    else:
        deleted_dataset_id = None
    if dataset is None:
        dataset = _create_dataset_with_overwrite_guard(
            dataset_name=dataset_name,
            description=dataconfig.output_dataset.description,
            tags=dataconfig.output_dataset.tags,
            shared=args.shared,
            deleted_dataset_id=deleted_dataset_id,
        )
        dry_run_cleanup_dataset = args.dry_run
    logger.info(
        "Output dataset ready: %s (id=%s), shared=%s",
        dataset.name,
        dataset.id,
        dataset.is_shared,
    )

    robot_config = dataconfig.robot
    urdf_path, mjcf_path = _resolve_robot_descriptions(
        robot_config.urdf_path,
        robot_config.mjcf_path,
        args.robot_dir,
    )
    if urdf_path is None and mjcf_path is None:
        search_hints = [
            str(p)
            for p in (
                robot_config.urdf_path,
                robot_config.mjcf_path,
                args.robot_dir,
            )
            if p
        ]
        searched_locations = (
            ", ".join(search_hints) if search_hints else "none provided"
        )
        logger.warning(
            f"No robot description files found. Searched: {searched_locations}. "
            "Robot information will not be populated in the dataset.",
        )

    if urdf_path is not None and mjcf_path is not None:
        logger.warning("Both URDF and MJCF files found. Using URDF file.")
        mjcf_path = None

    robot_existed_before = _robot_exists(robot_config.name)
    robot, unarchived_for_import = _connect_import_robot(
        robot_name=robot_config.name,
        urdf_path=urdf_path,
        mjcf_path=mjcf_path,
        overwrite=robot_config.overwrite_existing,
        shared=args.shared,
    )
    urdf_path = robot.urdf_path
    logger.info(
        "Using robot model: %s (id=%s), shared=%s", robot.name, robot.id, robot.shared
    )

    if robot.joint_info:
        validate_dataset_config_against_robot_model(dataconfig, robot.joint_info)
        dataconfig = populate_robot_info(dataconfig, robot.joint_info)

    ik_init_config = None
    if urdf_path:
        if DataType.JOINT_POSITIONS in dataconfig.data_import_config:
            format_config = dataconfig.data_import_config[
                DataType.JOINT_POSITIONS
            ].format
            if (
                format_config.joint_position_input_type
                == JointPositionInputTypeConfig.END_EFFECTOR
            ):
                ik_init_config = format_config.ik_init_config
                try:
                    urdf_packages_dir = os.path.dirname(urdf_path)
                    RobotUtils(urdf_path, urdf_packages_dir)
                except Exception as exc:
                    raise ConfigLoadError(
                        f"Failed to initialize Inverse Kinematics: {exc}"
                    ) from exc

    logger.info("Setup complete; beginning import.")

    skip_on_error = args.skip_on_error
    try:
        _run_dataset_import(
            dataset_type=dataset_type,
            dataconfig=dataconfig,
            args=args,
            dataset_dir=dataset_dir,
            robot=robot,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            skip_on_error=skip_on_error,
            output_dataset_id=dataset.id,
        )
    finally:
        if args.dry_run and dry_run_cleanup_dataset:
            _cleanup_dry_run_dataset(dataset_name=dataset_name, dataset=dataset)
        # Only clean up robots created by this import. Shared robots and
        # pre-existing robots (including archived) are left alone.
        if not robot_existed_before and not robot.shared:
            if args.dry_run:
                logger.info(
                    "Dry-run complete; deleting temporary robot '%s' (id=%s).",
                    robot.name,
                    robot.id,
                )
                robot.delete()
            else:
                logger.info(
                    "Import complete; archiving robot '%s' (id=%s).",
                    robot.name,
                    robot.id,
                )
                robot.set_archived(True)
        elif unarchived_for_import:
            logger.info(
                "Import complete; archiving robot '%s' (id=%s) again.",
                robot.name,
                robot.id,
            )
            robot.set_archived(True)

    logger.info("Finished importing dataset.")


def _run_dataset_import(
    *,
    dataset_type: DatasetTypeConfig,
    dataconfig: DatasetImportConfig,
    args: SimpleNamespace,
    dataset_dir: Path,
    robot: Robot,
    urdf_path: str | None,
    ik_init_config: list[float] | None,
    skip_on_error: str,
    output_dataset_id: str,
) -> None:
    importer: (
        TFDSDatasetImporter
        | RLDSDatasetImporter
        | LeRobotDatasetImporter
        | MCAPDatasetImporter
    )
    if dataset_type == DatasetTypeConfig.TFDS:
        logger.info("Starting TFDS dataset import from %s", args.dataset_dir)
        importer = TFDSDatasetImporter(
            input_dataset_name=dataconfig.input_dataset_name,
            output_dataset_id=output_dataset_id,
            dataset_dir=args.dataset_dir,
            dataset_config=dataconfig,
            joint_info=robot.joint_info,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            dry_run=args.dry_run,
            suppress_warnings=args.no_validation_warnings,
            max_workers=args.max_workers,
            skip_on_error=skip_on_error,
            random_sample=args.random_sample,
            storage_limit=args.storage_limit,
            shared=args.shared,
            debug_target_ee_frame=args.debug_target_ee_frame,
            robot_id=robot.id,
            new_session_label=args.new_session,
            skip_joint_targets_matching_next_state=(
                args.skip_joint_targets_matching_next_state
            ),
        )
        importer.import_all()
    elif dataset_type == DatasetTypeConfig.MCAP:
        logger.info(f"Starting MCAP dataset import from {args.dataset_dir}")
        importer = MCAPDatasetImporter(
            input_dataset_name=dataconfig.input_dataset_name,
            output_dataset_id=output_dataset_id,
            dataset_dir=args.dataset_dir,
            dataset_config=dataconfig,
            joint_info=robot.joint_info,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            dry_run=args.dry_run,
            suppress_warnings=args.no_validation_warnings,
            max_workers=args.max_workers,
            skip_on_error=skip_on_error,
            random_sample=args.random_sample,
            storage_limit=args.storage_limit,
            shared=args.shared,
            debug_target_ee_frame=args.debug_target_ee_frame,
            robot_id=robot.id,
            new_session_label=args.new_session,
            skip_joint_targets_matching_next_state=(
                args.skip_joint_targets_matching_next_state
            ),
        )
        importer.import_all()
    elif dataset_type == DatasetTypeConfig.RLDS:
        logger.info("Starting RLDS dataset import from %s", args.dataset_dir)
        importer = RLDSDatasetImporter(
            input_dataset_name=dataconfig.input_dataset_name,
            output_dataset_id=output_dataset_id,
            dataset_dir=dataset_dir,
            dataset_config=dataconfig,
            joint_info=robot.joint_info,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            dry_run=args.dry_run,
            suppress_warnings=args.no_validation_warnings,
            max_workers=args.max_workers,
            skip_on_error=skip_on_error,
            random_sample=args.random_sample,
            storage_limit=args.storage_limit,
            shared=args.shared,
            debug_target_ee_frame=args.debug_target_ee_frame,
            robot_id=robot.id,
            new_session_label=args.new_session,
            skip_joint_targets_matching_next_state=(
                args.skip_joint_targets_matching_next_state
            ),
        )
        importer.import_all()
    elif dataset_type == DatasetTypeConfig.LEROBOT:
        logger.info("Starting LeRobot dataset import from %s", args.dataset_dir)
        importer = LeRobotDatasetImporter(
            input_dataset_name=dataconfig.input_dataset_name,
            output_dataset_id=output_dataset_id,
            dataset_dir=dataset_dir,
            dataset_config=dataconfig,
            joint_info=robot.joint_info,
            urdf_path=urdf_path,
            ik_init_config=ik_init_config,
            dry_run=args.dry_run,
            suppress_warnings=args.no_validation_warnings,
            max_workers=args.max_workers,
            skip_on_error=skip_on_error,
            random_sample=args.random_sample,
            storage_limit=args.storage_limit,
            shared=args.shared,
            debug_target_ee_frame=args.debug_target_ee_frame,
            robot_id=robot.id,
            new_session_label=args.new_session,
            skip_joint_targets_matching_next_state=(
                args.skip_joint_targets_matching_next_state
            ),
        )
        importer.import_all()
    else:
        raise DatasetOperationError(f"Unsupported dataset type: {dataset_type}")


def _cleanup_dry_run_dataset(*, dataset_name: str, dataset: Dataset) -> None:
    """Delete a dataset created solely for a dry-run import."""
    logger.info(
        "Dry-run complete; deleting temporary dataset '%s' (id=%s).",
        dataset_name,
        dataset.id,
    )
    try:
        dataset.delete()
    except Exception as exc:  # noqa: BLE001 - preserve traceback for user
        raise DatasetOperationError(
            f"Failed to delete dry-run dataset '{dataset_name}': {exc}"
        ) from exc


def _create_dataset_with_overwrite_guard(
    dataset_name: str,
    description: str | None,
    tags: list[str] | None,
    shared: bool,
    deleted_dataset_id: str | None,
    timeout_s: float = DATASET_DELETE_TIMEOUT_S,
    poll_interval_s: float = DATASET_DELETE_POLL_INTERVAL_S,
) -> Dataset:
    """Create dataset, ensuring overwrite does not reuse the deleted dataset id."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            dataset = nc.create_dataset(
                name=dataset_name,
                description=description,
                tags=tags,
                shared=shared,
            )
        except DatasetError as exc:
            retryable_soft_delete_error = (
                deleted_dataset_id is not None and "already exists" in str(exc).lower()
            )
            if not retryable_soft_delete_error:
                raise DatasetOperationError(
                    f"Failed to create dataset '{dataset_name}': {exc}"
                ) from exc
            if time.monotonic() >= deadline:
                raise DatasetOperationError(
                    f"Timed out waiting to create replacement dataset '{dataset_name}'."
                ) from exc
            logger.info(
                "Dataset '%s' creation still blocked by pending delete; "
                "retrying in %.1fs.",
                dataset_name,
                poll_interval_s,
            )
            time.sleep(poll_interval_s)
            continue
        if deleted_dataset_id is None or dataset.id != deleted_dataset_id:
            return dataset
        if time.monotonic() >= deadline:
            raise DatasetOperationError(
                f"Timed out waiting to create replacement dataset '{dataset_name}'."
            )
        logger.info(
            "Dataset '%s' still resolves to previous id; retrying in %.1fs.",
            dataset_name,
            poll_interval_s,
        )
        time.sleep(poll_interval_s)


def main() -> None:
    """Delegate to the Typer cli app located in neuracore.importer.cli.app."""
    # Import locally to keep importer.py free of Typer dependency for library use
    from neuracore.importer.cli.app import main as cli_main

    cli_main()


if __name__ == "__main__":
    try:
        main()
    except ImporterError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    except Exception:  # noqa: BLE001 - unexpected crash; show stack
        logger.exception("Unexpected error during dataset import.")
        sys.exit(1)
