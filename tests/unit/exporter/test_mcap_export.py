"""Read exported MCAPs back to verify data fidelity and failure handling."""

import io
import json
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest
import requests
from neuracore_types import DataType
from typer.testing import CliRunner

from neuracore.exporter import cli
from neuracore.exporter.export import export_recordings
from neuracore.exporter.mcap import McapExporter

mcap_reader = pytest.importorskip("mcap.reader")


def _video_bytes(pixels):
    """Encode one lossless frame for the real exporter to decode."""
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264rgb", rate=10)
        stream.width, stream.height = pixels.shape[1], pixels.shape[0]
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0"}
        frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


@pytest.fixture
def dataset():
    class Dataset(list):
        id = "dataset-1"
        name = "Demo"
        org_id = "org-1"

    return Dataset()


@pytest.fixture
def recording():
    files = {
        "JOINT_POSITIONS/arm%2Fjoint/trace.json": json.dumps([
            {"timestamp": 1.250000001, "value": 0.75},
            {"timestamp": 1.5, "value": -0.1},
        ]).encode(),
        "RGB_IMAGES/front/trace.json": json.dumps(
            [{"timestamp": 1.3, "frame_idx": 0}]
        ).encode(),
        "POINT_CLOUDS/lidar/trace.json": json.dumps(
            [{"timestamp": 1.4, "frame_idx": 0, "offset": 0, "length": 4}]
        ).encode(),
        "RGB_IMAGES/front/lossless.mp4": _video_bytes(
            np.full((16, 16, 3), 73, dtype=np.uint8)
        ),
        "POINT_CLOUDS/lidar/trace.bin": b"cloud-bytes",
    }
    return SimpleNamespace(
        id="recording-1",
        name="recording-1",
        robot_id="robot-1",
        instance=0,
        start_time=1.25,
        end_time=2.0,
        start_timestamp_us=None,
        deleted=False,
        metadata=Mock(model_dump=Mock(return_value={"name": "recording-1"})),
        data_types={
            DataType.JOINT_POSITIONS,
            DataType.RGB_IMAGES,
            DataType.POINT_CLOUDS,
        },
        sensor_manifest={
            DataType.JOINT_POSITIONS: ["arm/joint"],
            DataType.RGB_IMAGES: ["front"],
            DataType.POINT_CLOUDS: ["lidar"],
        },
        download=Mock(side_effect=files.__getitem__),
        _files=files,
    )


def test_round_trip_raw_timestamps_payloads_and_attachments(
    dataset, recording, tmp_path
):
    writer = McapExporter()
    progress = Mock()
    manifest_path = export_recordings(
        dataset, [recording], tmp_path / "export", writer, progress
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "succeeded"
    assert manifest["recording_ids"] == ["recording-1"]
    assert manifest["files"] == [
        {"path": "nc_recording-1.mcap", "recording_id": "recording-1"}
    ]
    with (manifest_path.parent / "nc_recording-1.mcap").open("rb") as stream:
        reader = mcap_reader.make_reader(stream, validate_crcs=True)
        messages = list(reader.iter_messages())
        joints = [
            message
            for _, channel, message in messages
            if channel.topic == "/neuracore/JOINT_POSITIONS/arm%2Fjoint"
        ]
        assert [m.log_time for m in joints] == [1250000001, 1500000000]
        assert json.loads(joints[0].data) == {"timestamp": 1.250000001, "value": 0.75}
        assert len(messages) == 4
        for schema, channel, message in messages:
            assert schema.encoding == "jsonschema"
            assert schema.name == f"neuracore.{channel.metadata['data_type']}.v1"
            entry_schema = json.loads(schema.data)
            assert entry_schema["additionalProperties"] is True
            assert set(entry_schema["required"]) <= set(json.loads(message.data))
            assert channel.message_encoding == "json"
            assert message.publish_time == message.log_time
        attachments = {a.name: a.data for a in reader.iter_attachments()}
        assert {a.log_time for a in reader.iter_attachments()} == {1_250_000_000}
        assert attachments == {
            "RGB_IMAGES/front/lossless.mp4": recording._files[
                "RGB_IMAGES/front/lossless.mp4"
            ],
            "POINT_CLOUDS/lidar/trace.bin": recording._files[
                "POINT_CLOUDS/lidar/trace.bin"
            ],
        }
        camera = next(c for _, c, _ in messages if c.metadata["sensor_name"] == "front")
        assert camera.metadata["attachment"] in attachments
        saved_metadata = next(reader.iter_metadata())
        assert json.loads(saved_metadata.metadata["json"])["id"] == "recording-1"
    progress.assert_called_once_with(0, 1, "recording-1")


def test_failure_does_not_publish_partial_mcap(dataset, recording, tmp_path):
    recording.download = Mock(side_effect=RuntimeError("download failed"))
    output = tmp_path / "export"
    with pytest.raises(RuntimeError, match="download failed"):
        export_recordings(dataset, [recording], output, McapExporter())
    assert not list(output.glob("*.partial"))
    assert not list(output.glob("*.mcap"))
    assert json.loads((output / "manifest.json").read_text())["status"] == "incomplete"


def test_existing_output_is_untouched(dataset, recording, tmp_path):
    output = tmp_path / "export"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        export_recordings(dataset, [recording], output, McapExporter())
    assert sentinel.read_text() == "keep"
    recording.download.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"sensor_manifest": {}},
        {"end_time": None},
        {"deleted": True},
        {"sensor_manifest": {DataType.JOINT_POSITIONS: ["arm"]}},
    ],
)
def test_rejects_incomplete_recordings_before_writing(
    dataset, recording, tmp_path, changes
):
    for key, value in changes.items():
        setattr(recording, key, value)
    output = tmp_path / "export"
    with pytest.raises(ValueError):
        export_recordings(dataset, [recording], output, McapExporter())
    assert not output.exists()


def test_microsecond_timestamps_export_exactly(dataset, recording, tmp_path):
    recording._files["JOINT_POSITIONS/arm%2Fjoint/trace.json"] = json.dumps([
        {"timestamp": 1.25, "timestamp_us": 1_250_001, "value": 0.75},
        {"timestamp": 1.5, "value": -0.1},
        {"timestamp_us": 1_750_001, "value": 0.2},
    ]).encode()
    recording.start_timestamp_us = 1_000_001

    manifest_path = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter(), Mock()
    )

    with (manifest_path.parent / "nc_recording-1.mcap").open("rb") as stream:
        reader = mcap_reader.make_reader(stream, validate_crcs=True)
        joints = [
            message
            for _, channel, message in reader.iter_messages()
            if channel.topic == "/neuracore/JOINT_POSITIONS/arm%2Fjoint"
        ]
        assert [m.log_time for m in joints] == [
            1_250_001_000,
            1_500_000_000,
            1_750_001_000,
        ]
        assert {a.log_time for a in reader.iter_attachments()} == {1_000_001_000}


def test_video_fallback_only_on_not_found(dataset, recording, tmp_path):
    files = dict(recording._files)
    del files["RGB_IMAGES/front/lossless.mp4"]
    files["RGB_IMAGES/front/lossy.mp4"] = recording._files[
        "RGB_IMAGES/front/lossless.mp4"
    ]
    response = requests.Response()
    response.status_code = 404

    signed_url = "https://storage.example.com/lossless.mp4?X-Goog-Signature=secret"

    def download(path):
        if path.endswith("lossless.mp4"):
            raise requests.HTTPError(f"GET {signed_url}", response=response)
        return files[path]

    recording.download = Mock(side_effect=download)
    manifest_path = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )
    with (manifest_path.parent / "nc_recording-1.mcap").open("rb") as stream:
        attachments = list(mcap_reader.make_reader(stream).iter_attachments())
    assert any(a.name.endswith("lossy.mp4") for a in attachments)

    response.status_code = 403
    recording.download = Mock(side_effect=download)
    with pytest.raises(RuntimeError, match="HTTP 403") as failure:
        export_recordings(dataset, [recording], tmp_path / "forbidden", McapExporter())
    assert "X-Goog-Signature" not in str(failure.value)


def test_cli_requires_dataset(tmp_path, monkeypatch):
    login = Mock()
    monkeypatch.setattr(cli, "login", login)
    result = CliRunner().invoke(cli.export_app, ["--output", str(tmp_path / "out")])
    assert result.exit_code != 0
    login.assert_not_called()


def test_cli_exports_selected_dataset(dataset, recording, tmp_path, monkeypatch):
    dataset.append(recording)
    monkeypatch.setattr(cli, "login", Mock())
    monkeypatch.setattr(cli, "get_dataset", Mock(return_value=dataset))
    output = tmp_path / "out"
    result = CliRunner().invoke(
        cli.export_app, ["mcap", "--dataset", "Demo", "-o", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert "Export complete" in result.output
    assert json.loads((output / "manifest.json").read_text())["status"] == "succeeded"


def test_registered_cli_writes_dataset(dataset, recording, tmp_path, monkeypatch):
    from neuracore.core.cli.app import app

    dataset.append(recording)
    monkeypatch.setattr(cli, "login", Mock())
    monkeypatch.setattr(cli, "get_dataset", Mock(return_value=dataset))
    output = tmp_path / "out"
    result = CliRunner().invoke(
        app, ["export", "mcap", "--dataset", "Demo", "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads((output / "manifest.json").read_text())["status"] == "succeeded"
    assert "[1/1] Exporting recording recording-1" in result.output


def test_second_recording_failure_retains_completed_file(dataset, recording, tmp_path):
    second = SimpleNamespace(**{**vars(recording)})
    second.id = "recording-2"
    dataset.extend([recording, second])

    def fail_on_second_recording(completed, total, recording_name):
        if completed == 1:
            second.download = Mock(side_effect=RuntimeError("download failed"))

    output = tmp_path / "out"
    with pytest.raises(RuntimeError, match="download failed"):
        export_recordings(
            dataset, list(dataset), output, McapExporter(), fail_on_second_recording
        )
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"
    assert manifest["files"] == [
        {"path": "nc_recording-1.mcap", "recording_id": "recording-1"}
    ]
    assert (output / "nc_recording-1.mcap").exists()
    assert not list(output.glob("*.partial"))


def test_depth_without_frames_file_fails_instead_of_using_legacy_video(
    dataset, recording, tmp_path
):
    """Fail a depth camera that has only the legacy lossless.mp4."""
    files = {
        "DEPTH_IMAGES/d405/trace.json": json.dumps(
            [{"timestamp": 1.3, "frame_idx": 0}]
        ).encode(),
        "DEPTH_IMAGES/d405/lossless.mp4": _video_bytes(
            np.full((16, 16, 3), 73, dtype=np.uint8)
        ),
    }
    response = requests.Response()
    response.status_code = 404

    def download(path):
        if path not in files:
            raise requests.HTTPError(response=response)
        return files[path]

    recording.data_types = {DataType.DEPTH_IMAGES}
    recording.sensor_manifest = {DataType.DEPTH_IMAGES: ["d405"]}
    recording.download = Mock(side_effect=download)

    with pytest.raises(ValueError, match="No camera data found"):
        export_recordings(dataset, [recording], tmp_path / "export", McapExporter())

    assert not list((tmp_path / "export").glob("*.mcap"))


def test_depth_recording_with_frames_file_exports_the_file_and_trace_unchanged(
    dataset, recording, tmp_path, depth_frames_fn
):
    """Attach lossless.bin as stored and keep every trace member in the messages."""
    from neuracore.core.utils.depth_utils import decode_depth_frame

    frames = np.zeros((2, 4, 6), dtype=np.uint16)
    frames[0, 1:, 2:] = 26000
    frames[1, :, :3] = 12000
    payload, ranges = depth_frames_fn(frames)
    files = {
        "DEPTH_IMAGES/d405/trace.json": json.dumps([
            {
                "timestamp": 1.3 + 0.1 * index,
                "frame_idx": index,
                "depth_scale_m": 1e-4,
                "offset": offset,
                "length": length,
            }
            for index, (offset, length) in enumerate(ranges)
        ]).encode(),
        "DEPTH_IMAGES/d405/lossless.bin": payload,
    }
    recording.data_types = {DataType.DEPTH_IMAGES}
    recording.sensor_manifest = {DataType.DEPTH_IMAGES: ["d405"]}
    recording.download = Mock(side_effect=files.__getitem__)

    manifest = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )

    with (manifest.parent / "nc_recording-1.mcap").open("rb") as stream:
        reader = mcap_reader.make_reader(stream)
        payloads = [
            json.loads(message.data) for _, _, message in reader.iter_messages()
        ]
        attachments = {a.name: a.data for a in reader.iter_attachments()}
    assert attachments == {"DEPTH_IMAGES/d405/lossless.bin": payload}
    assert payloads == json.loads(files["DEPTH_IMAGES/d405/trace.json"])
    for entry, frame in zip(payloads, frames, strict=True):
        assert "data" not in entry
        stored = payload[entry["offset"] : entry["offset"] + entry["length"]]
        np.testing.assert_array_equal(decode_depth_frame(stored), frame)


def test_rgb_messages_hold_the_trace_entry_without_pixels(dataset, recording, tmp_path):
    manifest = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )
    with (manifest.parent / "nc_recording-1.mcap").open("rb") as stream:
        reader = mcap_reader.make_reader(stream)
        camera_messages = [
            json.loads(message.data)
            for _, channel, message in reader.iter_messages()
            if channel.metadata["data_type"] == "RGB_IMAGES"
        ]
    assert camera_messages == [{"timestamp": 1.3, "frame_idx": 0}]


def test_mcap_chunks_are_zstd_compressed(dataset, recording, tmp_path):
    manifest = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )
    with (manifest.parent / "nc_recording-1.mcap").open("rb") as stream:
        summary = mcap_reader.make_reader(stream).get_summary()
    assert {chunk.compression for chunk in summary.chunk_indexes} == {"zstd"}


def test_point_cloud_without_trace_bin_exports_the_inline_trace(
    dataset, recording, tmp_path
):
    """Export a point cloud held inline in trace.json, with no attachment."""
    inline_entry = {
        "timestamp": 1.4,
        "frame_idx": 0,
        "points": "AAAA",
        "rgb_points": "BB",
    }
    files = {
        "POINT_CLOUDS/lidar/trace.json": json.dumps([inline_entry]).encode(),
    }
    response = requests.Response()
    response.status_code = 404

    def download(path):
        if path not in files:
            raise requests.HTTPError(response=response)
        return files[path]

    recording.data_types = {DataType.POINT_CLOUDS}
    recording.sensor_manifest = {DataType.POINT_CLOUDS: ["lidar"]}
    recording.download = Mock(side_effect=download)

    manifest = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )

    with (manifest.parent / "nc_recording-1.mcap").open("rb") as stream:
        reader = mcap_reader.make_reader(stream)
        messages = [json.loads(m.data) for _, _, m in reader.iter_messages()]
        channel = next(c for _, c, _ in reader.iter_messages())
        assert not list(reader.iter_attachments())
    assert messages == [inline_entry]
    assert "attachment" not in channel.metadata


def test_video_frame_count_must_match_trace():
    media = (
        "video.mp4",
        "video/mp4",
        _video_bytes(np.zeros((16, 16, 3), dtype=np.uint8)),
    )
    McapExporter._check_video_matches_trace([{"timestamp": 1.0, "frame_idx": 0}], media)
    with pytest.raises(ValueError, match="holds 1 frames but the trace has 2"):
        McapExporter._check_video_matches_trace(
            [{"timestamp": 1.0, "frame_idx": 0}, {"timestamp": 1.1, "frame_idx": 1}],
            media,
        )


def test_video_frame_times_must_match_trace_timestamps():
    pixels = np.zeros((16, 16, 3), dtype=np.uint8)
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264rgb", rate=10)
        stream.width, stream.height = 16, 16
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0"}
        for index in range(2):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index * 100_000
            frame.time_base = Fraction(1, 1_000_000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    media = ("video.mp4", "video/mp4", output.getvalue())
    on_time = [
        {"timestamp_us": 5_000_000, "frame_idx": 0},
        {"timestamp_us": 5_100_000, "frame_idx": 1},
    ]
    late = [
        {"timestamp_us": 5_000_000, "frame_idx": 0},
        {"timestamp_us": 5_100_050, "frame_idx": 1},
    ]

    McapExporter._check_video_matches_trace(on_time, media)
    with pytest.raises(ValueError, match="Frame 1 of video.mp4"):
        McapExporter._check_video_matches_trace(late, media)


def test_dotted_sensor_name_does_not_conflict_with_importer_field_paths(
    dataset, recording, tmp_path
):
    recording.data_types = {DataType.JOINT_POSITIONS}
    recording.sensor_manifest = {DataType.JOINT_POSITIONS: ["joint_pos_-0.250"]}
    recording.download = Mock(return_value=b'[{"timestamp":1.25,"value":-0.25}]')
    manifest = export_recordings(
        dataset, [recording], tmp_path / "export", McapExporter()
    )
    with (manifest.parent / "nc_recording-1.mcap").open("rb") as stream:
        _, channel, _ = next(mcap_reader.make_reader(stream).iter_messages())
    assert channel.topic == "/neuracore/JOINT_POSITIONS/joint_pos_-0%2E250"
    assert channel.metadata["sensor_name"] == "joint_pos_-0.250"
