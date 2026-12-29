"""LeRobot round trip configured with the constants below.

Exports at EXPORT_FPS, imports with the existing importer, and checks every
recording lands with the source joints, actions, and cameras.
"""

import json
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
import yaml
from neuracore_types import DataType
from neuracore_types.importer.config import (
    ImageChannelOrderConfig,
    ImageConventionConfig,
    LanguageConfig,
)
from neuracore_types.nc_data import (
    DATA_TYPE_TO_NC_DATA_IMPORT_CONFIG_CLASS,
    DatasetImportConfig,
)
from neuracore_types.utils.name_utils import to_safe_name

import neuracore as nc
from neuracore.core.data.dataset import Dataset
from neuracore.core.data.recording import Recording
from tests.integration.importer_exporter.utils import (
    cleanup_imported_roundtrip,
    select_org_id,
    wait_for_recording_count,
    write_synthetic_urdf,
)
from tests.integration.platform.data_daemon.shared.runners import online_daemon_running

ORG_NAME = "Service Account's Project"  # Enter your organization name.
DATASET_NAME = "Data Upload Integrity Check"
EXPORT_FPS = 10
IMAGE_FEATURE_PREFIX = "observation.images."
EXPORTED_SENSOR_TYPES = (
    DataType.JOINT_POSITIONS,
    DataType.JOINT_TARGET_POSITIONS,
    DataType.RGB_IMAGES,
)
# The exporter writes the first language string, or the recording name, as the
# LeRobot task. Import maps that task back to this LANGUAGE sensor name.
IMPORTED_LANGUAGE_SENSOR = "instruction"


def _sensor_names(recording: Recording, data_type: DataType) -> list[str]:
    """Return sorted sensor names for one data type, or an empty list."""
    return sorted(recording.sensor_manifest.get(data_type, []))


def _exported_layout(recording: Recording) -> dict[DataType, list[str]]:
    """Return the joint, action, and camera names the LeRobot exporter keeps."""
    return {
        data_type: names
        for data_type in EXPORTED_SENSOR_TYPES
        if (names := _sensor_names(recording, data_type))
    }


def _assert_shared_export_layout(recordings: list[Recording]) -> Recording:
    """Require every source recording to share the exporter's sensor layout."""
    source = recordings[0]
    expected = _exported_layout(source)
    for recording in recordings[1:]:
        assert _exported_layout(recording) == expected, (
            f"Recording {recording.name} has a different joint/camera layout "
            f"than {source.name}"
        )
    return source


def _assert_export_matches_source(info: dict, recording: Recording) -> None:
    """Fail if the export omitted joints, actions, or cameras from the source."""
    features = info["features"]
    state_names = _sensor_names(recording, DataType.JOINT_POSITIONS)
    action_names = _sensor_names(recording, DataType.JOINT_TARGET_POSITIONS)
    camera_names = _sensor_names(recording, DataType.RGB_IMAGES)

    if state_names:
        assert features["observation.state"]["names"] == state_names
    else:
        assert "observation.state" not in features

    if action_names:
        assert features["action"]["names"] == action_names
    else:
        assert "action" not in features

    expected_camera_keys = {
        f"{IMAGE_FEATURE_PREFIX}{to_safe_name(name)}" for name in camera_names
    }
    actual_camera_keys = {
        key for key in features if key.startswith(IMAGE_FEATURE_PREFIX)
    }
    assert actual_camera_keys == expected_camera_keys


def _assert_imported_layout(recording: Recording, source: Recording) -> None:
    """Check a re-imported recording kept the exported sensors and camera names."""
    assert _exported_layout(recording) == _exported_layout(source)
    assert _sensor_names(recording, DataType.LANGUAGE) == [IMPORTED_LANGUAGE_SENSOR]


def _lerobot_import_config(
    recording: Recording, dataset_name: str, robot_name: str, fps: float
) -> DatasetImportConfig:
    """Map the source recording's exported sensors back onto Neuracore types."""
    mappings: dict[DataType, dict] = {}
    state_names = _sensor_names(recording, DataType.JOINT_POSITIONS)
    action_names = _sensor_names(recording, DataType.JOINT_TARGET_POSITIONS)
    camera_names = _sensor_names(recording, DataType.RGB_IMAGES)
    if state_names:
        mappings[DataType.JOINT_POSITIONS] = {
            "source": "observation.state",
            "mapping": [
                {"name": name, "index": index} for index, name in enumerate(state_names)
            ],
        }
    if action_names:
        mappings[DataType.JOINT_TARGET_POSITIONS] = {
            "source": "action",
            "mapping": [
                {"name": name, "index": index}
                for index, name in enumerate(action_names)
            ],
        }
    if camera_names:
        mappings[DataType.RGB_IMAGES] = {
            "source": "observation.images",
            # LeRobot loads videos as normalized channel-first tensors.
            "format": {
                "image_convention": ImageConventionConfig.CHANNELS_FIRST,
                "order_of_channels": ImageChannelOrderConfig.RGB,
                "normalized_pixel_values": True,
            },
            "mapping": [
                {"name": name, "source_name": to_safe_name(name)}
                for name in camera_names
            ],
        }
    mappings[DataType.LANGUAGE] = {
        "source": "task",
        "format": {"language_type": LanguageConfig.STRING},
        "mapping": [{"name": IMPORTED_LANGUAGE_SENSOR}],
    }
    return DatasetImportConfig(
        input_dataset_name=dataset_name,
        dataset_type="LEROBOT",
        frequency=fps,
        output_dataset={"name": dataset_name},
        robot={"name": robot_name},
        data_import_config={
            kind: DATA_TYPE_TO_NC_DATA_IMPORT_CONFIG_CLASS[kind](**config)
            for kind, config in mappings.items()
        },
    )


def test_lerobot_dataset_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export recordings to LeRobot at EXPORT_FPS, re-import, and check sensors."""

    assert ORG_NAME, "Set ORG_NAME at the top of this file"

    nc.login()
    monkeypatch.setenv("NEURACORE_ORG_ID", select_org_id(ORG_NAME))

    source_dataset = Dataset.get_by_name(DATASET_NAME)
    originals = list(source_dataset)
    assert originals, "An empty source dataset cannot test integrity"
    source = _assert_shared_export_layout(originals)

    neuracore_cli = shutil.which("neuracore")
    assert neuracore_cli is not None, "neuracore CLI entry point not on PATH"

    export_dir = tmp_path / "export"
    export_command = [
        neuracore_cli,
        "export",
        "lerobot",
        "--output",
        str(export_dir),
        "--dataset",
        DATASET_NAME,
        "--fps",
        str(EXPORT_FPS),
    ]
    print("Running:", " ".join(export_command))
    subprocess.run(export_command, check=True)
    manifest = json.loads((export_dir / "manifest.json").read_text())
    info = json.loads((export_dir / "meta" / "info.json").read_text())
    source_ids = [recording.id for recording in originals]
    assert manifest["status"] == "succeeded"
    assert manifest["completed_recording_ids"] == source_ids
    assert {
        entry["recording_id"]
        for entry in manifest["files"]
        if entry.get("recording_id")
    } == set(source_ids)
    assert info["total_episodes"] == len(originals)
    assert info["fps"] == EXPORT_FPS
    assert info["total_frames"] > 0
    _assert_export_matches_source(info, source)

    run_id = uuid.uuid4().hex
    dataset_name = f"lerobot_integrity_{run_id}"
    robot_name = f"lerobot_integrity_robot_{run_id}"
    config = _lerobot_import_config(source, dataset_name, robot_name, float(EXPORT_FPS))
    config_path = tmp_path / "import_config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    joint_names = set(_sensor_names(source, DataType.JOINT_POSITIONS)) | set(
        _sensor_names(source, DataType.JOINT_TARGET_POSITIONS)
    )
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    if joint_names:
        write_synthetic_urdf(
            joint_names,
            robot_dir / "robot.urdf",
            robot_name="lerobot_integrity_robot",
        )

    import_command = [
        neuracore_cli,
        "importer",
        "import",
        "--dataset-config",
        str(config_path),
        "--dataset-dir",
        str(export_dir),
        "--max-workers",
        "1",
        "--skip-on-error",
        "all",
        "--no-validation-warnings",
    ]
    if joint_names:
        import_command.extend(["--robot-dir", str(robot_dir)])
    print("Running:", " ".join(import_command))

    try:
        with online_daemon_running():
            subprocess.run(import_command, check=True)
            imported = wait_for_recording_count(dataset_name, len(originals))
            for recording in imported:
                _assert_imported_layout(recording, source)
    finally:
        cleanup_imported_roundtrip(dataset_name, robot_name)
