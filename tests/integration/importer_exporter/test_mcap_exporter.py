"""MCAP round trip configured with the constants below.

Exports, imports with the existing importer, and checks every recording lands.
"""

import json
import shutil
import subprocess
import uuid
from pathlib import Path
from urllib.parse import quote

import pytest
import yaml
from neuracore_types import DataType
from neuracore_types.nc_data import (
    DATA_TYPE_TO_NC_DATA_IMPORT_CONFIG_CLASS,
    DatasetImportConfig,
)
from neuracore_types.nc_data.camera_data import LEGACY_DEPTH_SCALE_M
from neuracore_types.utils.name_utils import to_safe_name

import neuracore as nc
from neuracore.core.data.dataset import Dataset
from tests.integration.importer_exporter.utils import (
    cleanup_imported_roundtrip,
    select_org_id,
    wait_for_recording_count,
    write_synthetic_urdf,
)
from tests.integration.platform.data_daemon.shared.runners import online_daemon_running

ORG_NAME = "Service Account's Project"  # Enter your organization name.
DATASET_NAME = "Data Upload Integrity Check"
MAXIMUM_EXPORT_TO_STORED_SIZE_RATIO = 1.1


def _depth_scale_m(recording) -> float:
    """Return the scale the source depth traces record, or the legacy default."""

    for kind, names in recording.sensor_manifest.items():
        if DataType(kind) != DataType.DEPTH_IMAGES:
            continue
        for name in names:
            prefix = f"{DataType.DEPTH_IMAGES.value}/{to_safe_name(name)}"
            trace = json.loads(recording.download(f"{prefix}/trace.json"))
            if trace and trace[0].get("depth_scale_m") is not None:
                return float(trace[0]["depth_scale_m"])
    return float(LEGACY_DEPTH_SCALE_M)


def _import_config(recording, dataset_name: str, robot_name: str):
    """Map every exported sensor to its raw value; never omit a modality."""

    depth_scale_m = _depth_scale_m(recording)
    fields = {
        DataType.JOINT_POSITIONS: "value",
        DataType.JOINT_TARGET_POSITIONS: "value",
        DataType.JOINT_VELOCITIES: "value",
        DataType.JOINT_TORQUES: "value",
        DataType.VISUAL_JOINT_POSITIONS: "value",
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS: "open_amount",
        DataType.PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS: "open_amount",
        DataType.POSES: "pose",
        DataType.END_EFFECTOR_POSES: "pose",
        DataType.END_EFFECTOR_TARGET_POSES: "pose",
        DataType.CUSTOM_1D: "data",
        DataType.LANGUAGE: "text",
        # The importer fills frame and points from the export attachments.
        DataType.RGB_IMAGES: "frame",
        DataType.DEPTH_IMAGES: "frame",
        DataType.POINT_CLOUDS: "points",
    }
    mappings = {}
    for kind, names in recording.sensor_manifest.items():
        field = fields[kind]  # Unknown future modalities must fail, not disappear.
        mappings[kind.value] = {
            "mapping": [
                {
                    "name": name,
                    "source_name": (
                        f"/neuracore/{kind.value}/"
                        f"{quote(name, safe='').replace('.', '%2E')}"
                        + (f".{field}" if field else "")
                    ),
                }
                for name in names
            ]
        }
        if DataType(kind) == DataType.DEPTH_IMAGES:
            mappings[kind.value]["format"] = {"depth_scale_m": depth_scale_m}
    for kind in (
        DataType.POSES,
        DataType.END_EFFECTOR_POSES,
        DataType.END_EFFECTOR_TARGET_POSES,
    ):
        if kind.value in mappings:
            mappings[kind.value]["format"] = {
                "pose_type": "POSITION_ORIENTATION",
                "orientation": {"type": "QUATERNION", "quaternion_order": "XYZW"},
            }
            for item in mappings[kind.value]["mapping"]:
                item["index_range"] = {"start": 0, "end": 7}
    config = DatasetImportConfig(
        input_dataset_name=recording.dataset.name,
        dataset_type="MCAP",
        output_dataset={"name": dataset_name},
        robot={"name": robot_name},
        data_import_config={
            DataType(kind): DATA_TYPE_TO_NC_DATA_IMPORT_CONFIG_CLASS[DataType(kind)](
                **config
            )
            for kind, config in mappings.items()
        },
    )

    # Scalar topic fields are already selected; remove automatic array indexes.
    for kind, mapping in config.data_import_config.items():
        if fields[kind] in ("value", "open_amount"):
            for item in mapping.mapping:
                item.index = None
    return config


def test_mcap_dataset_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export every recording to MCAP, re-import it, and check it all lands."""

    assert ORG_NAME, "Set ORG_NAME at the top of this file"

    monkeypatch.setenv("NCD_VIDEO_CODEC", "h264_lossless")

    nc.login()
    monkeypatch.setenv("NEURACORE_ORG_ID", select_org_id(ORG_NAME))

    source = Dataset.get_by_name(DATASET_NAME)
    originals = list(source)
    assert originals, "An empty source dataset cannot test integrity"

    neuracore_cli = shutil.which("neuracore")
    assert neuracore_cli is not None, "neuracore CLI entry point not on PATH"

    export_dir = tmp_path / "export"
    export_command = [
        neuracore_cli,
        "export",
        "mcap",
        "--output",
        str(export_dir),
        "--dataset",
        DATASET_NAME,
    ]
    print("Running:", " ".join(export_command))
    subprocess.run(export_command, check=True)
    manifest = json.loads((export_dir / "manifest.json").read_text())
    source_ids = [r.id for r in originals]
    assert manifest["status"] == "succeeded"
    assert manifest["completed_recording_ids"] == source_ids
    assert {entry["recording_id"] for entry in manifest["files"]} == set(source_ids)
    exported_mcap_bytes = sum(
        mcap_path.stat().st_size for mcap_path in export_dir.glob("*.mcap")
    )
    stored_recording_bytes = sum(recording.total_bytes for recording in originals)
    assert (
        exported_mcap_bytes
        <= MAXIMUM_EXPORT_TO_STORED_SIZE_RATIO * stored_recording_bytes
    ), (
        f"Export holds {exported_mcap_bytes} bytes against "
        f"{stored_recording_bytes} bytes stored"
    )

    run_id = uuid.uuid4().hex
    dataset_name = f"mcap_integrity_{run_id}"
    robot_name = f"mcap_integrity_robot_{run_id}"

    # All recordings share one config; the CLI imports every MCAP file in
    # export_dir in a single run, one recording per file.
    config = _import_config(originals[0], dataset_name, robot_name)
    config_path = tmp_path / "import_config.yaml"
    config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))

    # This synthetic fixture has named joints but no real URDF; generate a
    # throwaway one so the CLI's robot model recognizes every joint name.
    joint_names = {
        name
        for recording in originals
        for kind, names in recording.sensor_manifest.items()
        if "JOINT" in kind.value
        for name in names
    }
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    write_synthetic_urdf(
        joint_names, robot_dir / "robot.urdf", robot_name="mcap_integrity_robot"
    )

    import_command = [
        neuracore_cli,
        "importer",
        "import",
        "--dataset-config",
        str(config_path),
        "--dataset-dir",
        str(export_dir),
        "--robot-dir",
        str(robot_dir),
        "--max-workers",
        "1",
        "--skip-on-error",
        "all",
        "--no-validation-warnings",
    ]
    print("Running:", " ".join(import_command))

    try:
        with online_daemon_running():
            subprocess.run(import_command, check=True)
            wait_for_recording_count(dataset_name, len(originals))
    finally:
        cleanup_imported_roundtrip(dataset_name, robot_name)
