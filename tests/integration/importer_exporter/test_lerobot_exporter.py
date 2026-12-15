"""LeRobot round trip configured with the constants below.

Exports, imports with the existing importer, and checks every recording lands.
"""

import json
import shutil
import subprocess
import time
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
from neuracore_types.utils.name_utils import from_safe_name

import neuracore as nc
from neuracore.core.data.dataset import Dataset
from neuracore.core.organizations import list_my_orgs
from tests.integration.platform.data_daemon.shared.runners import online_daemon_running
from tests.integration.platform.data_daemon.shared.test_infrastructure import (
    delete_cloud_robot,
)

ORG_NAME = "Service Account's Project"  # Enter your organization name.
DATASET_NAME = "Data Upload Integrity Check"
EXPORT_FPS = 10
IMAGE_FEATURE_PREFIX = "observation.images."


def _lerobot_import_config(info: dict, dataset_name: str, robot_name: str):
    """Map the exported LeRobot features back onto Neuracore data types."""

    features = info["features"]
    mappings: dict[DataType, dict] = {}
    state_names = features.get("observation.state", {}).get("names") or []
    action_names = features.get("action", {}).get("names") or []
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
    cameras = [
        (from_safe_name(key.removeprefix(IMAGE_FEATURE_PREFIX)), key)
        for key in features
        if key.startswith(IMAGE_FEATURE_PREFIX)
    ]
    if cameras:
        mappings[DataType.RGB_IMAGES] = {
            "source": "observation.images",
            # LeRobot loads videos as normalized channel-first tensors.
            "format": {
                "image_convention": ImageConventionConfig.CHANNELS_FIRST,
                "order_of_channels": ImageChannelOrderConfig.RGB,
                "normalized_pixel_values": True,
            },
            "mapping": [
                {
                    "name": name,
                    "source_name": key.removeprefix(IMAGE_FEATURE_PREFIX),
                }
                for name, key in cameras
            ],
        }
    mappings[DataType.LANGUAGE] = {
        "source": "task",
        "format": {"language_type": LanguageConfig.STRING},
        "mapping": [{"name": "instruction"}],
    }
    return DatasetImportConfig(
        input_dataset_name=dataset_name,
        dataset_type="LEROBOT",
        frequency=float(info["fps"]),
        output_dataset={"name": dataset_name},
        robot={"name": robot_name},
        data_import_config={
            kind: DATA_TYPE_TO_NC_DATA_IMPORT_CONFIG_CLASS[kind](**config)
            for kind, config in mappings.items()
        },
    )


def _write_synthetic_urdf(joint_names: set[str], path: Path) -> None:
    """Write a throwaway serial-chain URDF so joints have a robot model.

    This fixture's joints have no real kinematics or limits; a minimal
    continuous-joint chain is enough for the importer to accept them.
    """
    links = ['  <link name="link_0"/>']
    joints = []
    for i, name in enumerate(sorted(joint_names)):
        links.append(f'  <link name="link_{i + 1}"/>')
        joints.append(
            f'  <joint name="{name}" type="continuous">\n'
            f'    <parent link="link_{i}"/>\n'
            f'    <child link="link_{i + 1}"/>\n'
            f'    <axis xyz="0 0 1"/>\n'
            "  </joint>"
        )
    urdf = (
        '<robot name="lerobot_integrity_robot">\n'
        + "\n".join(links)
        + "\n"
        + "\n".join(joints)
        + "\n</robot>\n"
    )
    path.write_text(urdf)


def test_lerobot_dataset_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export every recording to LeRobot, re-import it, and check it all lands."""

    assert ORG_NAME, "Set ORG_NAME at the top of this file"

    nc.login()

    matches = [org for org in list_my_orgs() if org.name == ORG_NAME]
    assert (
        len(matches) == 1
    ), f"Expected one organization named {ORG_NAME!r}, found {len(matches)}"
    monkeypatch.setenv("NEURACORE_ORG_ID", matches[0].id)

    source = Dataset.get_by_name(DATASET_NAME)
    originals = list(source)
    assert originals, "An empty source dataset cannot test integrity"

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

    run_id = uuid.uuid4().hex
    dataset_name = f"lerobot_integrity_{run_id}"
    robot_name = f"lerobot_integrity_robot_{run_id}"
    config = _lerobot_import_config(info, dataset_name, robot_name)
    config_path = tmp_path / "import_config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    joint_names = {
        name
        for names in (
            info["features"].get("observation.state", {}).get("names") or [],
            info["features"].get("action", {}).get("names") or [],
        )
        for name in names
    }
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    if joint_names:
        _write_synthetic_urdf(joint_names, robot_dir / "robot.urdf")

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

            deadline = time.monotonic() + 300
            uploaded_count = len(Dataset.get_by_name(dataset_name))
            while uploaded_count != len(originals) and time.monotonic() < deadline:
                time.sleep(2)
                uploaded_count = len(Dataset.get_by_name(dataset_name))
            assert uploaded_count == len(originals), (
                f"Expected {len(originals)} uploaded recordings, "
                f"found {uploaded_count} after 300s"
            )
    finally:
        target = Dataset.get_by_name(dataset_name, non_exist_ok=True)
        if target is not None:
            target.delete()
        delete_cloud_robot(robot_name)
