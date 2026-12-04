from __future__ import annotations

import io
import json
import logging
import struct
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock

import av
import numpy as np
import pytest
import requests
from google.protobuf import descriptor_pb2
from mcap.reader import make_reader
from mcap.writer import Writer
from neuracore_types import DataType
from neuracore_types.nc_data import DatasetImportConfig
from neuracore_types.nc_data.point_cloud_data import (
    PointCloudData,
    encode_point_cloud_frame_parts,
)
from neuracore_types.timestamps import seconds_to_us
from PIL import Image

from neuracore.exporter.export import export_recordings
from neuracore.exporter.mcap import McapExporter
from neuracore.importer.core.base import ImportItem
from neuracore.importer.core.exceptions import ImportError
from neuracore.importer.mcap.mcap_importer import MCAPDatasetImporter
from neuracore.importer.mcap.neuracore_attachments import VideoAttachmentFrameReader
from neuracore.importer.mcap.utils import (
    MAX_TRAILING_SCHEMA_BYTES,
    H264StreamDecoder,
    JSONDecoderFactory,
    MCAPSourceEvent,
    RawPassthroughDecoderFactory,
    SkipMCAPMessage,
    TolerantProtobufDecoderFactory,
    build_topic_map,
    convert_decoded_mcap_data,
    estimate_total_messages,
    flatten_numeric_protobuf,
    get_mcap_topics,
    is_h264_image_format,
    iter_mcap_source_events,
    list_decoder_factories,
    read_image_data,
    read_mcap_summary,
    repair_protobuf_schema_data,
    resolve_path,
    resolve_timestamp_ns,
    split_topic_path,
    to_numpy,
    to_python_types,
    topic_schema_names,
    validate_requested_topics,
)


def _make_mapping_item(
    name: str,
    *,
    source_name: str | None = None,
    index=None,
    index_range=None,
):
    return SimpleNamespace(
        name=name,
        source_name=source_name,
        index=index,
        index_range=index_range,
        transforms=lambda value: value,
    )


def _make_import_config(source: str, mapping: list[SimpleNamespace]):
    return SimpleNamespace(
        source=source,
        mapping=mapping,
        format=SimpleNamespace(language_type=None),
    )


def _make_dataset_config(data_import_config: dict) -> DatasetImportConfig:
    return cast(
        DatasetImportConfig,
        SimpleNamespace(
            data_import_config=data_import_config,
            robot=SimpleNamespace(name="test_robot"),
            frequency=30,
        ),
    )


def test_split_topic_path_and_resolve_path():
    topic, path = split_topic_path("/camera/color.image.data")
    assert topic == "/camera/color"
    assert path == ["image", "data"]

    payload = {
        "outer": {
            "values": [
                {"x": 1},
                {"x": 2},
            ]
        }
    }
    value = resolve_path(payload, ["outer", "values", "1", "x"])
    assert value == 2


def test_topic_mapper_builds_mixed_absolute_and_relative_topics():
    topic_map = build_topic_map(
        _make_dataset_config({
            DataType.RGB_IMAGES: _make_import_config(
                source="/camera/color",
                mapping=[
                    _make_mapping_item(
                        "cam_left",
                        source_name="/camera/color/image_cam1.data",
                    ),
                    _make_mapping_item("color_main", source_name="image"),
                ],
            )
        })
    )

    topics = get_mcap_topics(topic_map)
    assert topics == ["/camera/color", "/camera/color/image_cam1"]

    relative_cfg = topic_map["/camera/color"][0]
    absolute_cfg = topic_map["/camera/color/image_cam1"][0]

    assert [item.name for item in relative_cfg.import_config.mapping] == ["color_main"]
    assert absolute_cfg.mapping_item.name == "cam_left"
    assert absolute_cfg.item_base_path == ["data"]


def test_topic_mapper_requires_source_for_relative_items():
    with pytest.raises(ImportError, match="Relative mapping entries require"):
        build_topic_map(
            _make_dataset_config({
                DataType.RGB_IMAGES: _make_import_config(
                    source="",
                    mapping=[_make_mapping_item("cam", source_name="image")],
                )
            })
        )


def test_json_decoder_factory_decodes_json():
    decoder = JSONDecoderFactory().decoder_for("json", None)
    assert decoder is not None
    assert decoder(b'{"a": 1}') == {"a": 1}


def test_raw_passthrough_decoder_factory_decodes_unknown_payload():
    decoder = RawPassthroughDecoderFactory().decoder_for("custom", None)
    assert decoder is not None
    assert decoder(b"\x01\x02") == b"\x01\x02"


def test_list_decoder_factories_has_raw_fallback_last():
    factories = list_decoder_factories(
        enable_discovery=False, include_raw_fallback=True
    )
    assert factories
    assert isinstance(factories[-1], RawPassthroughDecoderFactory)


def test_preprocessor_estimate_total_messages():
    summary = SimpleNamespace(
        statistics=SimpleNamespace(channel_message_counts={1: 10, 2: 5}),
        channels={
            1: SimpleNamespace(topic="/a"),
            2: SimpleNamespace(topic="/b"),
        },
    )
    assert estimate_total_messages(summary, ["/a", "/b"]) == 15


def test_image_decoder_handles_base64_compressed_payload():
    import base64
    import io

    image = Image.fromarray(np.array([[1000, 2000]], dtype=np.uint16))
    with io.BytesIO() as buf:
        image.save(buf, format="PNG")
        raw_png = buf.getvalue()

    message = {
        "data": base64.b64encode(raw_png).decode("ascii"),
        "format": "png",
    }
    image_data = read_image_data(
        DataType.DEPTH_IMAGES,
        message["data"],
        message,
        logger=logging.getLogger(__name__),
    )
    assert isinstance(image_data, np.ndarray)
    assert image_data.shape == (1, 2)


def _make_importer(
    monkeypatch,
    tmp_path: Path,
    *,
    dry_run: bool = False,
    skip_on_error: str = "episode",
) -> MCAPDatasetImporter:
    """Build a minimally patched MCAPDatasetImporter for testing."""
    mcap_path = tmp_path / "episode_001.mcap"
    mcap_path.write_bytes(b"mcap")

    monkeypatch.setattr(
        MCAPDatasetImporter,
        "_discover_mcap_files",
        staticmethod(lambda dataset_dir: [mcap_path]),
    )

    return MCAPDatasetImporter(
        input_dataset_name="in",
        output_dataset_id="out-dataset-id",
        dataset_dir=tmp_path,
        dataset_config=_make_dataset_config({
            DataType.CUSTOM_1D: _make_import_config(
                source="/topic",
                mapping=[_make_mapping_item("value")],
            )
        }),
        dry_run=dry_run,
        skip_on_error=skip_on_error,
    )


def test_mcap_importer_build_work_items(monkeypatch, tmp_path: Path):
    importer = _make_importer(monkeypatch, tmp_path)
    items = list(importer.build_work_items())
    assert len(items) == 1
    assert items[0].description == "episode_001.mcap"
    assert items[0].metadata["path"].endswith("episode_001.mcap")


def test_mcap_importer_item_key_is_the_dataset_relative_path(
    monkeypatch, tmp_path: Path
):
    importer = _make_importer(monkeypatch, tmp_path)
    nested = tmp_path / "day1" / "episode_002.mcap"

    item = ImportItem(index=0, metadata={"path": str(nested)})

    assert importer.item_key(item) == "day1/episode_002.mcap"


def test_mcap_importer_item_key_of_a_single_file_dataset_is_its_name(
    monkeypatch, tmp_path: Path
):
    importer = _make_importer(monkeypatch, tmp_path)
    importer.dataset_dir = tmp_path / "episode_001.mcap"

    item = importer.build_work_items()[0]

    assert importer.item_key(item) == "episode_001.mcap"


def test_mcap_importer_import_item_starts_and_stops_recording(
    monkeypatch, tmp_path: Path
):
    calls: list[tuple[str, object]] = []

    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.now_us",
        lambda: 100_000_000,
    )
    importer = _make_importer(monkeypatch, tmp_path)
    monkeypatch.setattr(
        importer,
        "_start_recording",
        lambda item, timestamp: calls.append(("start", item.index, timestamp)),
    )
    monkeypatch.setattr(
        importer,
        "_stop_recording",
        lambda timestamp: calls.append(("stop", timestamp)),
    )

    def _stream_episode_file(*_args, **kwargs):
        assert kwargs["recording_start_us"] == 100_000_000
        return 3, 105_000_000

    monkeypatch.setattr(importer, "_stream_episode_file", _stream_episode_file)

    importer.import_item(importer.build_work_items()[0])

    assert calls == [("start", 0, 100.0), ("stop", 105.0)]


def test_mcap_importer_failed_stream_leaves_the_recording_to_be_cancelled(
    monkeypatch, tmp_path: Path
):
    """The worker cancels a failed episode, so the importer must not stop it."""
    importer = _make_importer(monkeypatch, tmp_path)
    monkeypatch.setattr(importer, "_start_recording", lambda item, timestamp: None)
    stop_recording = MagicMock()
    monkeypatch.setattr(importer, "_stop_recording", stop_recording)

    def _stream_episode_file(*_args, **_kwargs):
        raise RuntimeError("corrupt chunk")

    monkeypatch.setattr(importer, "_stream_episode_file", _stream_episode_file)

    with pytest.raises(RuntimeError, match="corrupt chunk"):
        importer.import_item(importer.build_work_items()[0])

    stop_recording.assert_not_called()


def test_mcap_importer_rejects_a_file_without_messages(monkeypatch, tmp_path: Path):
    importer = _make_importer(monkeypatch, tmp_path)
    monkeypatch.setattr(importer, "_start_recording", lambda item, timestamp: None)
    stop_recording = MagicMock()
    monkeypatch.setattr(importer, "_stop_recording", stop_recording)
    monkeypatch.setattr(
        importer,
        "_stream_episode_file",
        lambda *_args, **_kwargs: (0, 100_000_000),
    )

    with pytest.raises(ImportError, match="has no messages"):
        importer.import_item(importer.build_work_items()[0])

    stop_recording.assert_not_called()


def test_mcap_importer_dry_run_skips_recording(monkeypatch, tmp_path: Path):
    def _unexpected(*_args, **_kwargs):
        raise AssertionError("dry-run must not call start/stop recording")

    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(importer, "_start_recording", _unexpected)
    monkeypatch.setattr(importer, "_stop_recording", _unexpected)
    monkeypatch.setattr(
        importer,
        "_stream_episode_file",
        lambda *_args, **_kwargs: (1, 100_000_000),
    )

    importer.import_item(importer.build_work_items()[0])


def test_mcap_importer_record_step_logs_each_event(monkeypatch, tmp_path: Path):
    logged: list[tuple[DataType, str]] = []

    importer = _make_importer(monkeypatch, tmp_path)
    monkeypatch.setattr(
        importer,
        "_log_data",
        lambda data_type, source_data, item, format, timestamp: logged.append(
            (data_type, item.name)
        ),
    )

    topic_map = build_topic_map(
        _make_dataset_config({
            DataType.CUSTOM_1D: _make_import_config(
                source="/topic.values",
                mapping=[
                    _make_mapping_item("a"),
                    _make_mapping_item("b"),
                ],
            )
        })
    )
    importer.topic_map = topic_map

    importer._record_step(  # noqa: SLF001
        step={"/topic": {"values": {"a": 1.0, "b": 2.0}}},
        timestamp=0.5,
    )

    assert len(logged) == 2
    assert {name for _, name in logged} == {"a", "b"}


@pytest.mark.parametrize(
    "source,match",
    [
        ("", "Source must include a topic"),
        (".field", "topic segment is empty"),
    ],
)
def test_split_topic_path_raises(source, match):
    with pytest.raises(ImportError, match=match):
        split_topic_path(source)


def test_split_topic_path_no_subpath():
    topic, path = split_topic_path("/joint_states")
    assert topic == "/joint_states"
    assert path == []


def test_resolve_path_numeric_string_as_integer_dict_key():
    assert resolve_path({0: "zero"}, ["0"]) == "zero"


def test_resolve_path_attribute_access_on_object():
    assert resolve_path(SimpleNamespace(x=42), ["x"]) == 42


def test_resolve_path_index_on_list():
    assert resolve_path({"items": [10, 20, 30]}, ["items", "2"]) == 30


def test_resolve_path_missing_key_raises():
    with pytest.raises(ImportError, match="Key 'missing' not found"):
        resolve_path({"a": 1}, ["missing"])


@pytest.mark.parametrize(
    "log_ns,pub_ns,expected",
    [
        (2_000_000_000, 0, 2_000_000_000),
        (0, 1_000_000_000, 1_000_000_000),
    ],
)
def test_resolve_timestamp_ns(log_ns, pub_ns, expected):
    assert resolve_timestamp_ns(log_time_ns=log_ns, publish_time_ns=pub_ns) == expected


def test_resolve_timestamp_ns_preserves_sub_microsecond_spacing():
    first = 1788363776958256896
    second = 1788363776958257000
    assert (
        resolve_timestamp_ns(log_time_ns=second, publish_time_ns=0)
        - resolve_timestamp_ns(log_time_ns=first, publish_time_ns=0)
        == 104
    )


def test_resolve_timestamp_falls_back_to_wall_clock():
    before = time.time_ns()
    ts = resolve_timestamp_ns(log_time_ns=0, publish_time_ns=0)
    assert before <= ts <= time.time_ns()


def test_validate_requested_topics_raises_on_missing():
    summary = SimpleNamespace(channels={1: SimpleNamespace(topic="/present")})
    with pytest.raises(ImportError, match="/missing"):
        validate_requested_topics(summary, ["/missing"])


def test_validate_requested_topics_passes_when_all_present():
    summary = SimpleNamespace(
        channels={1: SimpleNamespace(topic="/a"), 2: SimpleNamespace(topic="/b")}
    )
    validate_requested_topics(summary, ["/a", "/b"])  # must not raise


@pytest.mark.parametrize("value", [None, True, 42, 3.14, "hello"])
def test_to_python_types_primitives_passthrough(value):
    assert to_python_types(value) == value


def test_to_python_types_numpy_scalar_becomes_python():
    result = to_python_types(np.float32(1.5))
    assert isinstance(result, float)
    assert result == pytest.approx(1.5)


def test_to_python_types_bytearray_becomes_bytes():
    assert to_python_types(bytearray(b"\x01\x02")) == b"\x01\x02"


def test_to_python_types_numpy_array_passthrough():
    arr = np.array([1, 2, 3])
    assert to_python_types(arr) is arr


def test_to_python_types_dict_all_primitive_same_object():
    d = {"a": 1, "b": "x"}
    assert to_python_types(d) is d


def test_to_python_types_dict_with_nested_recurses():
    result = to_python_types({"a": SimpleNamespace(x=1)})
    assert result == {"a": {"x": 1}}


def test_to_python_types_list_all_primitive_same_object():
    lst = [1, 2, 3]
    assert to_python_types(lst) is lst


def test_to_python_types_list_with_nested_recurses():
    result = to_python_types([SimpleNamespace(x=1)])
    assert result == [{"x": 1}]


def test_to_python_types_object_with_dict_attrs():
    result = to_python_types(SimpleNamespace(a=1, b="hello"))
    assert result == {"a": 1, "b": "hello"}


def test_to_python_types_unknown_falls_back_to_repr():
    class _Opaque:
        __slots__ = ()

        def __repr__(self):
            return "opaque"

    assert to_python_types(_Opaque()) == "opaque"


def test_to_numpy_list_becomes_ndarray():
    result = to_numpy([1, 2, 3])
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, [1, 2, 3])


@pytest.mark.parametrize("value", [5, 2.5])
def test_to_numpy_scalar_becomes_float64(value):
    assert isinstance(to_numpy(value), np.float64)


def test_to_numpy_bool_passthrough():
    assert to_numpy(True) is True


def test_to_numpy_ndarray_passthrough():
    arr = np.array([1.0])
    assert to_numpy(arr) is arr


def test_to_numpy_tensor_with_numpy_method():
    class _FakeTensor:
        def numpy(self):
            return np.array([7.0])

    np.testing.assert_array_equal(to_numpy(_FakeTensor()), [7.0])


def test_read_image_data_non_image_type_passthrough():
    data = {"position": 1.0}
    assert (
        read_image_data(
            DataType.JOINT_POSITIONS, data, data, logger=logging.getLogger(__name__)
        )
        is data
    )


def test_read_image_data_decodes_raw_rgb8():
    h, w = 2, 3
    raw = np.zeros((h, w, 3), dtype=np.uint8)
    raw[0, 0] = [255, 0, 0]
    message = SimpleNamespace(
        height=h,
        width=w,
        encoding="rgb8",
        step=w * 3,
        is_bigendian=False,
        data=raw.tobytes(),
    )
    result = read_image_data(
        DataType.RGB_IMAGES, message.data, message, logger=logging.getLogger(__name__)
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (h, w, 3)


def test_read_image_data_decodes_bigendian_mono16():
    raw = np.array([[1000, 2000]], dtype=">u2")
    message = SimpleNamespace(
        height=1,
        width=2,
        encoding="mono16",
        step=4,
        is_bigendian=True,
        data=raw.tobytes(),
    )

    result = read_image_data(
        DataType.DEPTH_IMAGES,
        message.data,
        message,
        logger=logging.getLogger(__name__),
    )

    assert result.dtype == np.uint16
    np.testing.assert_array_equal(result, np.array([[1000, 2000]], dtype=np.uint16))


def _float_depth_tiff(metres: np.ndarray) -> bytes:
    """Encode depth metres as the float TIFF the MCAP exporter writes."""
    buffer = io.BytesIO()
    Image.fromarray(metres.astype(np.float32)).save(buffer, format="TIFF")
    return buffer.getvalue()


def test_read_image_data_converts_metre_depth_with_message_scale():
    """A float-metre depth message with its scale imports as uint16 units."""
    message = {
        "data": _float_depth_tiff(
            np.array([[0.0, 0.05], [1.0, 6.5535]], dtype=np.float32)
        ),
        "depth_scale_m": 1e-4,
    }

    result = read_image_data(
        DataType.DEPTH_IMAGES,
        message["data"],
        message,
        logger=logging.getLogger(__name__),
    )

    assert result.dtype == np.uint16
    np.testing.assert_array_equal(
        result, np.array([[0, 500], [10000, 65535]], dtype=np.uint16)
    )


def test_read_image_data_keeps_float_depth_without_message_scale():
    """Without a scale the reader leaves float depth for validation to reject."""
    metres = np.array([[0.0, 1.0]], dtype=np.float32)
    message = {"data": _float_depth_tiff(metres)}

    result = read_image_data(
        DataType.DEPTH_IMAGES,
        message["data"],
        message,
        logger=logging.getLogger(__name__),
    )

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, metres)


@pytest.mark.parametrize("scale", [0.0, -1e-4, float("nan")])
def test_read_image_data_rejects_invalid_message_depth_scale(scale):
    """A depth message scale must be finite and positive."""
    message = {
        "data": _float_depth_tiff(np.array([[1.0]], dtype=np.float32)),
        "depth_scale_m": scale,
    }

    with pytest.raises(ImportError, match="Invalid depth_scale_m"):
        read_image_data(
            DataType.DEPTH_IMAGES,
            message["data"],
            message,
            logger=logging.getLogger(__name__),
        )


def test_read_image_data_rejects_metre_depth_outside_uint16():
    """Metres that do not fit uint16 at the declared scale raise."""
    message = {
        "data": _float_depth_tiff(np.array([[100.0]], dtype=np.float32)),
        "depth_scale_m": 1e-4,
    }

    with pytest.raises(ImportError, match="does not fit uint16"):
        read_image_data(
            DataType.DEPTH_IMAGES,
            message["data"],
            message,
            logger=logging.getLogger(__name__),
        )


def test_read_image_data_raises_on_unsupported_encoding():
    message = SimpleNamespace(
        height=1,
        width=1,
        encoding="yuv422",
        step=2,
        is_bigendian=False,
        data=b"\x00\x00",
    )
    with pytest.raises(ImportError, match="Unsupported image encoding"):
        read_image_data(
            DataType.RGB_IMAGES,
            message.data,
            message,
            logger=logging.getLogger(__name__),
        )


@pytest.mark.parametrize("encoding", ["32FC1", "64FC1"])
def test_read_image_data_rejects_float_depth_encodings(encoding):
    message = SimpleNamespace(
        height=1,
        width=1,
        encoding=encoding,
        step=8,
        is_bigendian=False,
        data=b"\x00" * 8,
    )
    with pytest.raises(ImportError, match="Unsupported image encoding"):
        read_image_data(
            DataType.DEPTH_IMAGES,
            message.data,
            message,
            logger=logging.getLogger(__name__),
        )


def test_convert_decoded_mcap_data_converts_non_protobuf():
    result = convert_decoded_mcap_data({"a": SimpleNamespace(x=1)})
    assert result == {"a": {"x": 1}}


def test_convert_decoded_mcap_data_plain_dict_passthrough():
    d = {"a": 1}
    assert convert_decoded_mcap_data(d) is d


def test_mcap_importer_getstate_clears_video_decoders(monkeypatch, tmp_path):
    importer = _make_importer(monkeypatch, tmp_path)
    importer._video_decoders = {"/topic": object()}
    state = importer.__getstate__()
    assert state["_video_decoders"] == {}


def test_mcap_importer_import_item_missing_file_raises(monkeypatch, tmp_path):
    importer = _make_importer(monkeypatch, tmp_path)
    bad_item = ImportItem(
        index=0, description="gone.mcap", metadata={"path": str(tmp_path / "gone.mcap")}
    )
    with pytest.raises(ImportError, match="MCAP file not found"):
        importer.import_item(bad_item)


def test_discover_mcap_files_single_mcap_file(tmp_path):
    f = tmp_path / "episode.mcap"
    f.write_bytes(b"mcap")
    assert MCAPDatasetImporter._discover_mcap_files(f) == [f]


def test_discover_mcap_files_rejects_non_mcap_file(tmp_path):
    f = tmp_path / "data.bag"
    f.write_bytes(b"bag")
    with pytest.raises(ImportError, match="Expected an MCAP file"):
        MCAPDatasetImporter._discover_mcap_files(f)


def test_discover_mcap_files_raises_on_nonexistent_path(tmp_path):
    with pytest.raises(ImportError, match="does not exist"):
        MCAPDatasetImporter._discover_mcap_files(tmp_path / "nonexistent")


def test_discover_mcap_files_raises_when_no_mcap_in_dir(tmp_path):
    (tmp_path / "data.txt").write_text("hello")
    with pytest.raises(ImportError, match="No MCAP files found"):
        MCAPDatasetImporter._discover_mcap_files(tmp_path)


def test_iter_mcap_source_events_yields_source_event():
    topic_map = build_topic_map(
        _make_dataset_config({
            DataType.JOINT_POSITIONS: _make_import_config(
                source="/joint.position",
                mapping=[_make_mapping_item("joint_1")],
            )
        })
    )

    decoded_data = {"position": [1, 2, 3]}
    events = list(
        iter_mcap_source_events(
            "/joint",
            decoded_data,
            topic_map=topic_map,
            logger=logging.getLogger(__name__),
            timestamp=1.0,
        )
    )

    assert len(events) == 1
    assert isinstance(events[0], MCAPSourceEvent)
    assert events[0].data_type == DataType.JOINT_POSITIONS
    assert events[0].item.name == "joint_1"
    np.testing.assert_array_equal(events[0].source_data, np.array([1, 2, 3]))


def test_iter_mcap_source_events_unknown_topic_yields_nothing():
    topic_map = build_topic_map(
        _make_dataset_config({
            DataType.JOINT_POSITIONS: _make_import_config(
                source="/joint.position",
                mapping=[_make_mapping_item("j1")],
            )
        })
    )

    events = list(
        iter_mcap_source_events(
            "/unknown",
            {},
            topic_map=topic_map,
            logger=logging.getLogger(__name__),
            timestamp=0.0,
        )
    )

    assert events == []


# --------------------------------------------------------------------------
# Numeric protobuf flattening
# --------------------------------------------------------------------------


def _build_pose_message_classes():
    """Build foxglove-shaped pose protos in a private descriptor pool.

    Mirrors the field numbering of ``foxglove.Vector3``/``Quaternion``/``Pose``
    so the flattening order under test matches real DAS-Ego payloads, without
    depending on the foxglove schemas being installed.
    """
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    file_proto = descriptor_pb2.FileDescriptorProto(
        name="nc_pose_test.proto", package="nctest", syntax="proto3"
    )

    def _add_message(name: str, fields: list[tuple[str, int, int, str | None]]):
        message = file_proto.message_type.add()
        message.name = name
        for field_name, number, field_type, type_name in fields:
            field = message.field.add()
            field.name = field_name
            field.number = number
            field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
            field.type = field_type
            if type_name is not None:
                field.type_name = type_name

    double = descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE
    message_type = descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE
    string_type = descriptor_pb2.FieldDescriptorProto.TYPE_STRING

    _add_message(
        "Vector3", [(axis, i + 1, double, None) for i, axis in enumerate("xyz")]
    )
    _add_message(
        "Quaternion", [(axis, i + 1, double, None) for i, axis in enumerate("xyzw")]
    )
    _add_message(
        "Pose",
        [
            ("position", 1, message_type, ".nctest.Vector3"),
            ("orientation", 2, message_type, ".nctest.Quaternion"),
        ],
    )
    _add_message(
        "PoseInFrame",
        [("frame_id", 1, string_type, None), ("pose", 2, message_type, ".nctest.Pose")],
    )
    repeated = file_proto.message_type.add()
    repeated.name = "Samples"
    repeated_field = repeated.field.add()
    repeated_field.name = "values"
    repeated_field.number = 1
    repeated_field.label = descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED
    repeated_field.type = double

    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_proto)
    classes = {
        name: message_factory.GetMessageClass(
            pool.FindMessageTypeByName(f"nctest.{name}")
        )
        for name in ("Vector3", "Quaternion", "Pose", "PoseInFrame", "Samples")
    }
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    descriptor_set.file.add().CopyFrom(file_proto)
    return classes, descriptor_set.SerializeToString()


def _sample_pose():
    classes, _ = _build_pose_message_classes()
    return classes, classes["Pose"](
        position=classes["Vector3"](x=1.0, y=2.0, z=3.0),
        orientation=classes["Quaternion"](x=0.1, y=0.2, z=0.3, w=0.9),
    )


def test_flatten_numeric_protobuf_uses_field_order():
    _, pose = _sample_pose()
    assert flatten_numeric_protobuf(pose) == [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9]


def test_flatten_numeric_protobuf_reads_proto3_zero_defaults():
    classes, _ = _build_pose_message_classes()
    pose = classes["Pose"](orientation=classes["Quaternion"](w=1.0))
    assert flatten_numeric_protobuf(pose) == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_flatten_numeric_protobuf_rejects_non_numeric_fields():
    classes, pose = _sample_pose()
    wrapped = classes["PoseInFrame"](frame_id="world", pose=pose)
    assert flatten_numeric_protobuf(wrapped) is None


def test_flatten_numeric_protobuf_rejects_repeated_fields():
    classes, _ = _build_pose_message_classes()
    assert flatten_numeric_protobuf(classes["Samples"](values=[1.0, 2.0])) is None


def test_flatten_numeric_protobuf_ignores_non_protobuf_values():
    assert flatten_numeric_protobuf({"x": 1.0}) is None
    assert flatten_numeric_protobuf(np.zeros(3)) is None


def test_to_numpy_flattens_numeric_protobuf_message():
    _, pose = _sample_pose()
    converted = to_numpy(pose)
    assert isinstance(converted, np.ndarray)
    assert converted.shape == (7,)
    np.testing.assert_allclose(converted, [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9])


def test_to_numpy_passes_through_non_numeric_protobuf_message():
    classes, pose = _sample_pose()
    wrapped = classes["PoseInFrame"](frame_id="world", pose=pose)
    assert to_numpy(wrapped) is wrapped


# --------------------------------------------------------------------------
# Malformed protobuf schema repair
# --------------------------------------------------------------------------


def test_repair_protobuf_schema_data_drops_trailing_bytes():
    _, descriptor_bytes = _build_pose_message_classes()
    corrupted = descriptor_bytes + b".mcap"
    assert repair_protobuf_schema_data(corrupted) == descriptor_bytes


def test_repair_protobuf_schema_data_gives_up_beyond_limit():
    _, descriptor_bytes = _build_pose_message_classes()
    corrupted = descriptor_bytes + b"x" * (MAX_TRAILING_SCHEMA_BYTES + 1)
    assert repair_protobuf_schema_data(corrupted) is None


def _make_schema(data: bytes):
    from mcap.records import Schema

    return Schema(id=7, data=data, encoding="protobuf", name="nctest.Pose")


def test_tolerant_protobuf_factory_repairs_malformed_schema(caplog):
    _, descriptor_bytes = _build_pose_message_classes()
    _, pose = _sample_pose()
    factory = TolerantProtobufDecoderFactory(logger=logging.getLogger(__name__))

    with caplog.at_level(logging.WARNING):
        decoder = factory.decoder_for(
            "protobuf", _make_schema(descriptor_bytes + b"junk")
        )

    assert decoder is not None
    decoded = decoder(pose.SerializeToString())
    assert flatten_numeric_protobuf(decoded) == [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9]
    assert "Repaired malformed MCAP protobuf schema" in caplog.text


def test_tolerant_protobuf_factory_matches_upstream_on_valid_schema():
    _, descriptor_bytes = _build_pose_message_classes()
    factory = TolerantProtobufDecoderFactory()
    assert factory.decoder_for("protobuf", _make_schema(descriptor_bytes)) is not None
    assert factory.decoder_for("json", _make_schema(descriptor_bytes)) is None


def test_tolerant_protobuf_factory_returns_none_when_unrepairable(caplog):
    factory = TolerantProtobufDecoderFactory(logger=logging.getLogger(__name__))
    with caplog.at_level(logging.WARNING):
        assert factory.decoder_for("protobuf", _make_schema(b"\xff" * 32)) is None
    assert "Falling back to raw bytes" in caplog.text


def test_list_decoder_factories_uses_tolerant_protobuf_factory():
    factories = list_decoder_factories()
    assert any(isinstance(f, TolerantProtobufDecoderFactory) for f in factories)


# --------------------------------------------------------------------------
# H.264 image topics
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("h264", True),
        ("H.264", True),
        ("avc1", True),
        ("h264; z_min_m=0.1; z_max_m=1.5", True),
        ("png", False),
        ("jpeg", False),
        ("", False),
        (None, False),
    ],
)
def test_is_h264_image_format(value, expected):
    assert is_h264_image_format(value) is expected


def _h264_packets(count: int = 4, width: int = 32, height: int = 16) -> list[bytes]:
    """Encode `count` frames and return their Annex-B packet payloads."""
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 encoder unavailable in this PyAV build")
    context = av.CodecContext.create("libx264", "w")
    context.width, context.height, context.pix_fmt = width, height, "yuv420p"
    context.options = {"tune": "zerolatency", "preset": "ultrafast"}
    rng = np.random.default_rng(0)
    packets: list[bytes] = []
    for _ in range(count):
        image = rng.integers(0, 255, (height, width, 3)).astype(np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(
            format="yuv420p"
        )
        packets.extend(bytes(p) for p in context.encode(frame))
    packets.extend(bytes(p) for p in context.encode(None))
    return packets


def test_h264_stream_decoder_decodes_every_frame():
    packets = _h264_packets()
    decoder = H264StreamDecoder()
    frames = [decoder.decode(packet) for packet in packets]
    assert all(frame is not None for frame in frames)
    assert {frame.shape for frame in frames} == {(16, 32, 3)}
    assert all(frame.dtype == np.uint8 for frame in frames)
    assert decoder.skipped_before_keyframe == 0


def test_h264_stream_decoder_skips_until_first_keyframe():
    packets = _h264_packets()
    decoder = H264StreamDecoder()
    # Starting mid-stream: every packet before the first SPS is unusable.
    assert decoder.decode(packets[1]) is None
    assert decoder.decode(packets[2]) is None
    assert decoder.skipped_before_keyframe == 2
    assert decoder.decode(packets[0]) is not None


def test_h264_stream_decoder_ignores_empty_payload():
    assert H264StreamDecoder().decode(b"") is None


def test_read_image_data_decodes_h264_with_context():
    from neuracore.importer.mcap.utils import MCAPImageContext

    packets = _h264_packets()
    context = MCAPImageContext(topic="/cam/compressed", decoders={})
    message = {"data": packets[0], "format": "h264"}
    image = read_image_data(
        DataType.RGB_IMAGES,
        message["data"],
        message,
        logger=logging.getLogger(__name__),
        image_context=context,
    )
    assert image.shape == (16, 32, 3)


def test_h264_decode_raises_skip_before_keyframe():
    from neuracore.importer.mcap.utils import MCAPImageContext, _decode_h264_image

    packets = _h264_packets()
    context = MCAPImageContext(topic="/cam/compressed", decoders={})
    with pytest.raises(SkipMCAPMessage):
        _decode_h264_image(
            DataType.RGB_IMAGES,
            packets[1],
            logger=logging.getLogger(__name__),
            image_context=context,
        )
    # A skip is not an import failure: ImportError must not match it.
    assert not isinstance(SkipMCAPMessage("x"), ImportError)


def test_read_image_data_h264_requires_a_decoder_registry():
    packets = _h264_packets()
    message = {"data": packets[0], "format": "h264"}
    with pytest.raises(ImportError, match="video decoder registry"):
        read_image_data(
            DataType.RGB_IMAGES,
            message["data"],
            message,
            logger=logging.getLogger(__name__),
        )


def test_read_image_data_rejects_h264_depth():
    from neuracore.importer.mcap.utils import MCAPImageContext

    packets = _h264_packets()
    message = {"data": packets[0], "format": "h264"}
    with pytest.raises(ImportError, match="only supported for RGB_IMAGES"):
        read_image_data(
            DataType.DEPTH_IMAGES,
            message["data"],
            message,
            logger=logging.getLogger(__name__),
            image_context=MCAPImageContext(topic="/cam", decoders={}),
        )


def _rgb_topic_map(names: list[str]):
    mapping = [
        _make_mapping_item(name, source_name="/cam/compressed") for name in names
    ]
    return build_topic_map(
        dataset_config=_make_dataset_config(
            {DataType.RGB_IMAGES: _make_import_config("", mapping)}
        )
    )


def test_iter_mcap_source_events_skips_messages_before_keyframe():
    packets = _h264_packets()
    topic_map = _rgb_topic_map(["cam"])
    decoders: dict = {}
    logger = logging.getLogger(__name__)

    def events(packet: bytes):
        return list(
            iter_mcap_source_events(
                topic="/cam/compressed",
                decoded_data={"data": packet, "format": "h264"},
                topic_map=topic_map,
                logger=logger,
                timestamp=0.0,
                video_decoders=decoders,
            )
        )

    assert events(packets[1]) == []
    assert len(events(packets[0])) == 1
    assert len(events(packets[1])) == 1


def test_iter_mcap_source_events_decodes_h264_once_per_message():
    packets = _h264_packets()
    topic_map = _rgb_topic_map(["cam_a", "cam_b"])
    decoders: dict = {}
    events = list(
        iter_mcap_source_events(
            topic="/cam/compressed",
            decoded_data={"data": packets[0], "format": "h264"},
            topic_map=topic_map,
            logger=logging.getLogger(__name__),
            timestamp=0.0,
            video_decoders=decoders,
        )
    )
    assert [event.item.name for event in events] == ["cam_a", "cam_b"]
    # Both mapping entries must share the single decode of this packet; a second
    # decode() call would advance the stream and corrupt later frames.
    assert events[0].source_data is events[1].source_data


def test_iter_mcap_source_events_applies_index_range_to_absolute_source():
    from neuracore_types.importer.config import IndexRangeConfig

    classes, pose = _sample_pose()
    message = classes["PoseInFrame"](frame_id="world", pose=pose)
    topic_map = build_topic_map(
        dataset_config=_make_dataset_config({
            DataType.CUSTOM_1D: _make_import_config(
                "",
                [
                    _make_mapping_item(
                        "position",
                        source_name="/robot0/vio/eef_pose.pose",
                        index_range=IndexRangeConfig(start=0, end=3),
                    ),
                    _make_mapping_item(
                        "orientation",
                        source_name="/robot0/vio/eef_pose.pose",
                        index_range=IndexRangeConfig(start=3, end=7),
                    ),
                    _make_mapping_item(
                        "height",
                        source_name="/robot0/vio/eef_pose.pose.position",
                        index=2,
                    ),
                ],
            )
        })
    )
    events = list(
        iter_mcap_source_events(
            topic="/robot0/vio/eef_pose",
            decoded_data=message,
            topic_map=topic_map,
            logger=logging.getLogger(__name__),
            timestamp=0.0,
        )
    )
    by_name = {event.item.name: event.source_data for event in events}
    np.testing.assert_allclose(by_name["position"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(by_name["orientation"], [0.1, 0.2, 0.3, 0.9])
    assert float(by_name["height"]) == 3.0


def test_mcap_importer_resets_video_decoders_between_episodes(monkeypatch, tmp_path):
    importer = _make_importer(monkeypatch, tmp_path)
    importer._video_decoders["/cam"] = object()  # noqa: SLF001
    assert importer.__getstate__()["_video_decoders"] == {}


def test_das_ego_example_config_maps_every_das_topic():
    config = DatasetImportConfig.from_file(
        Path("neuracore/importer/config/mcap/example_das_ego.yaml")
    )
    topics = get_mcap_topics(topic_map=build_topic_map(dataset_config=config))
    assert "/robot0/sensor/camera0/compressed" in topics
    assert "/robot1/vio/eef_pose" in topics
    assert "/robot2/sensor/magnetic_encoder" in topics
    # robot0 = ego head, robot1 = left DAS Finger, robot2 = right DAS Finger.
    assert len(topics) == 20


def _protobuf_schema_bytes(file_name: str, message_name: str, fields) -> bytes:
    """Serialize a one message FileDescriptorSet for use as an MCAP schema."""
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    file_descriptor = descriptor_set.file.add()
    file_descriptor.name = file_name
    file_descriptor.package = "demo"
    file_descriptor.syntax = "proto3"
    message = file_descriptor.message_type.add()
    message.name = message_name
    for number, (field_name, field_type) in enumerate(fields, start=1):
        field = message.field.add()
        field.name = field_name
        field.number = number
        field.label = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL
        field.type = field_type
    return descriptor_set.SerializeToString()


_MCAP_TEST_TYPES = {
    "/cam": (
        "CompressedImage",
        "cam.proto",
        [("payload", descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)],
        bytes([0x0A, 4]) + b"\xff\xd8\xff\xe0",
    ),
    "/jnt": (
        "JointState",
        "jnt.proto",
        [("position", descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)],
        bytes([0x09]) + struct.pack("<d", 1.5),
    ),
}


def _write_protobuf_mcap(
    path: Path, registration_order: list[str], *, swap_types: bool = False
) -> None:
    """Write a two topic protobuf MCAP, assigning schema ids in the given order.

    Set swap_types to record each topic with the other topic's message type.
    """
    other = {"/cam": "/jnt", "/jnt": "/cam"}
    with path.open("wb") as handle:
        writer = Writer(handle)
        writer.start()
        schema_ids = {}
        for topic in registration_order:
            source = other[topic] if swap_types else topic
            message_name, file_name, fields, _payload = _MCAP_TEST_TYPES[source]
            schema_ids[topic] = writer.register_schema(
                name=f"demo.{message_name}",
                encoding="protobuf",
                data=_protobuf_schema_bytes(file_name, message_name, fields),
            )
        for log_time, topic in enumerate(registration_order, start=1):
            channel_id = writer.register_channel(
                topic=topic,
                message_encoding="protobuf",
                schema_id=schema_ids[topic],
            )
            payload_topic = other[topic] if swap_types else topic
            writer.add_message(
                channel_id,
                log_time=log_time,
                data=_MCAP_TEST_TYPES[payload_topic][3],
                publish_time=log_time,
            )
        writer.finish()


def test_stream_episode_file_decodes_each_file_with_its_own_schema_ids(
    monkeypatch, tmp_path: Path
):
    first = tmp_path / "ep1.mcap"
    second = tmp_path / "ep2.mcap"
    _write_protobuf_mcap(first, ["/cam", "/jnt"])
    _write_protobuf_mcap(second, ["/jnt", "/cam"])

    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.get_mcap_topics",
        lambda topic_map: ["/cam", "/jnt"],
    )

    decoded: list[tuple[str, str]] = []
    monkeypatch.setattr(
        importer,
        "_record_step",
        lambda step, timestamp: decoded.extend(
            (topic, type(value).DESCRIPTOR.full_name) for topic, value in step.items()
        ),
    )

    for path in (first, second):
        importer._stream_episode_file(
            episode_file_path=path,
            item=ImportItem(index=0, description=path.name, metadata={}),
            label=path.name,
            recording_start_us=100_000_000,
        )

    expected = {"/cam": "demo.CompressedImage", "/jnt": "demo.JointState"}
    assert dict(decoded[:2]) == expected
    assert dict(decoded[2:]) == expected


def test_topic_schema_names_reads_types_without_decoding(tmp_path: Path):
    path = tmp_path / "ep.mcap"
    _write_protobuf_mcap(path, ["/cam", "/jnt"])
    with path.open("rb") as stream:
        summary = read_mcap_summary(reader=make_reader(stream=stream))

    assert topic_schema_names(summary=summary, topics=["/cam", "/jnt"]) == {
        "/cam": "demo.CompressedImage",
        "/jnt": "demo.JointState",
    }


def test_topic_schema_names_ignores_unrequested_topics(tmp_path: Path):
    path = tmp_path / "ep.mcap"
    _write_protobuf_mcap(path, ["/cam", "/jnt"])
    with path.open("rb") as stream:
        summary = read_mcap_summary(reader=make_reader(stream=stream))

    assert topic_schema_names(summary=summary, topics=["/cam"]) == {
        "/cam": "demo.CompressedImage"
    }


def _work_items(paths: list[Path]) -> list[ImportItem]:
    return [
        ImportItem(index=i, description=path.name, metadata={"path": str(path)})
        for i, path in enumerate(paths)
    ]


def test_validate_work_items_accepts_permuted_schema_ids(monkeypatch, tmp_path: Path):
    first = tmp_path / "ep1.mcap"
    second = tmp_path / "ep2.mcap"
    _write_protobuf_mcap(first, ["/cam", "/jnt"])
    _write_protobuf_mcap(second, ["/jnt", "/cam"])

    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.get_mcap_topics",
        lambda topic_map: ["/cam", "/jnt"],
    )

    importer.validate_work_items(_work_items([first, second]))


def test_validate_work_items_raises_on_topic_type_change(monkeypatch, tmp_path: Path):
    first = tmp_path / "ep1.mcap"
    second = tmp_path / "ep2.mcap"
    _write_protobuf_mcap(first, ["/cam", "/jnt"])
    _write_protobuf_mcap(second, ["/cam", "/jnt"], swap_types=True)

    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.get_mcap_topics",
        lambda topic_map: ["/cam", "/jnt"],
    )

    with pytest.raises(ImportError) as excinfo:
        importer.validate_work_items(_work_items([first, second]))

    message = str(excinfo.value)
    assert "/cam" in message
    assert "demo.CompressedImage" in message
    assert "demo.JointState" in message
    assert "ep1.mcap" in message
    assert "ep2.mcap" in message


def test_stream_episode_file_logs_a_one_microsecond_source_on_consecutive_microseconds(
    monkeypatch, tmp_path: Path
):
    path = tmp_path / "ep.mcap"
    source_start_ns = 1_788_363_776_958_256_896
    message_name, file_name, fields, payload = _MCAP_TEST_TYPES["/jnt"]
    with path.open("wb") as handle:
        writer = Writer(handle)
        writer.start()
        schema_id = writer.register_schema(
            name=f"demo.{message_name}",
            encoding="protobuf",
            data=_protobuf_schema_bytes(file_name, message_name, fields),
        )
        channel_id = writer.register_channel(
            topic="/jnt", message_encoding="protobuf", schema_id=schema_id
        )
        for delta_ns in (0, 1_000, 2_000):
            writer.add_message(
                channel_id,
                log_time=source_start_ns + delta_ns,
                data=payload,
                publish_time=source_start_ns + delta_ns,
            )
        writer.finish()

    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.get_mcap_topics",
        lambda topic_map: ["/jnt"],
    )
    logged: list[float] = []
    monkeypatch.setattr(
        importer, "_record_step", lambda step, timestamp: logged.append(timestamp)
    )
    recording_start_us = 1_788_363_776_958_257

    message_count, recording_stop_us = importer._stream_episode_file(
        episode_file_path=path,
        item=ImportItem(index=0, description=path.name, metadata={}),
        label=path.name,
        recording_start_us=recording_start_us,
    )

    assert message_count == 3
    assert [seconds_to_us(stamp) for stamp in logged] == [
        recording_start_us,
        recording_start_us + 1,
        recording_start_us + 2,
    ]
    assert recording_stop_us == recording_start_us + 2


def _gray_rgb_video_bytes(gray_levels, *, with_b_frames):
    frame_size = 64
    output = io.BytesIO()
    with av.open(output, mode="w", format="mp4") as container:
        if with_b_frames:
            stream = container.add_stream(
                "libx264", rate=10, options={"bf": "2", "b_strategy": "0"}
            )
            stream.pix_fmt = "yuv420p"
            stream.codec_context.max_b_frames = 2
        else:
            stream = container.add_stream("libx264rgb", rate=10)
            stream.pix_fmt = "rgb24"
            stream.options = {"qp": "0"}
        stream.width, stream.height = frame_size, frame_size
        for index, gray_level in enumerate(gray_levels):
            frame = av.VideoFrame.from_ndarray(
                np.full((frame_size, frame_size, 3), gray_level, dtype=np.uint8),
                format="rgb24",
            )
            frame.pts = index
            frame.time_base = Fraction(1, 10)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


def _point_cloud_frame_bytes(point_cloud):
    return b"".join(
        bytes(part)
        for part in encode_point_cloud_frame_parts(point_cloud)
        if part is not None
    )


def _export_neuracore_mcap(tmp_path, depth_frames_fn):
    rgb_gray_levels = [10, 90, 170]
    depth_frames = np.zeros((2, 4, 6), dtype=np.uint16)
    depth_frames[0, 1:, 2:] = 26000
    depth_frames[1, :, :3] = 12000
    depth_payload, depth_ranges = depth_frames_fn(depth_frames)
    stored_point_cloud = PointCloudData(
        timestamp=1.3,
        points=np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]], dtype=np.float16),
        rgb_points=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8),
    )
    stored_point_cloud_bytes = _point_cloud_frame_bytes(stored_point_cloud)
    inline_point_cloud = PointCloudData(
        timestamp=1.3,
        points=np.array([[7.0, 8.0, 9.0]], dtype=np.float16),
    )
    files = {
        "RGB_IMAGES/front/trace.json": json.dumps([
            {"timestamp": 1.3 + 0.1 * index, "frame_idx": index}
            for index in range(len(rgb_gray_levels))
        ]).encode(),
        "RGB_IMAGES/front/lossless.mp4": _gray_rgb_video_bytes(
            rgb_gray_levels, with_b_frames=False
        ),
        "DEPTH_IMAGES/d405/trace.json": json.dumps([
            {
                "timestamp": 1.3 + 0.1 * index,
                "frame_idx": index,
                "depth_scale_m": 1e-4,
                "offset": offset,
                "length": length,
            }
            for index, (offset, length) in enumerate(depth_ranges)
        ]).encode(),
        "DEPTH_IMAGES/d405/lossless.bin": depth_payload,
        "POINT_CLOUDS/lidar/trace.json": json.dumps([{
            "timestamp": 1.3,
            "frame_idx": 0,
            "offset": 0,
            "length": len(stored_point_cloud_bytes),
        }]).encode(),
        "POINT_CLOUDS/lidar/trace.bin": stored_point_cloud_bytes,
        "POINT_CLOUDS/inline_lidar/trace.json": json.dumps(
            [{**inline_point_cloud.model_dump(mode="json"), "frame_idx": 0}]
        ).encode(),
    }
    not_found_response = requests.Response()
    not_found_response.status_code = 404

    def download(path):
        if path not in files:
            raise requests.HTTPError(response=not_found_response)
        return files[path]

    class Dataset(list):
        id = "dataset-1"
        name = "Demo"
        org_id = "org-1"

    recording = SimpleNamespace(
        id="recording-1",
        name="recording-1",
        robot_id="robot-1",
        instance=0,
        start_time=1.3,
        end_time=2.0,
        start_timestamp_us=None,
        deleted=False,
        metadata=Mock(model_dump=Mock(return_value={"name": "recording-1"})),
        data_types={
            DataType.RGB_IMAGES,
            DataType.DEPTH_IMAGES,
            DataType.POINT_CLOUDS,
        },
        sensor_manifest={
            DataType.RGB_IMAGES: ["front"],
            DataType.DEPTH_IMAGES: ["d405"],
            DataType.POINT_CLOUDS: ["lidar", "inline_lidar"],
        },
        download=Mock(side_effect=download),
    )
    manifest_path = export_recordings(
        Dataset(), [recording], tmp_path / "export", McapExporter()
    )
    expected = {
        "rgb_gray_levels": rgb_gray_levels,
        "depth_frames": depth_frames,
        "stored_point_cloud": stored_point_cloud,
        "inline_point_cloud": inline_point_cloud,
    }
    return manifest_path.parent / "nc_recording-1.mcap", expected


def test_stream_episode_file_fills_neuracore_export_frames_from_attachments(
    monkeypatch, tmp_path, depth_frames_fn
):
    mcap_path, expected = _export_neuracore_mcap(tmp_path, depth_frames_fn)
    importer = _make_importer(monkeypatch, tmp_path, dry_run=True)
    monkeypatch.setattr(
        "neuracore.importer.mcap.mcap_importer.get_mcap_topics",
        lambda topic_map: [
            "/neuracore/RGB_IMAGES/front",
            "/neuracore/DEPTH_IMAGES/d405",
            "/neuracore/POINT_CLOUDS/lidar",
            "/neuracore/POINT_CLOUDS/inline_lidar",
        ],
    )
    messages_by_topic = {}
    monkeypatch.setattr(
        importer,
        "_record_step",
        lambda step, timestamp: [
            messages_by_topic.setdefault(topic, []).append(message)
            for topic, message in step.items()
        ],
    )

    importer._stream_episode_file(
        episode_file_path=mcap_path,
        item=ImportItem(index=0, description=mcap_path.name, metadata={}),
        label=mcap_path.name,
        recording_start_us=100_000_000,
    )

    rgb_messages = messages_by_topic["/neuracore/RGB_IMAGES/front"]
    assert [message["frame_idx"] for message in rgb_messages] == [0, 1, 2]
    for message, gray_level in zip(
        rgb_messages, expected["rgb_gray_levels"], strict=True
    ):
        np.testing.assert_array_equal(
            message["frame"], np.full((64, 64, 3), gray_level, dtype=np.uint8)
        )
    depth_messages = messages_by_topic["/neuracore/DEPTH_IMAGES/d405"]
    for message, depth_frame in zip(
        depth_messages, expected["depth_frames"], strict=True
    ):
        assert message["depth_scale_m"] == 1e-4
        np.testing.assert_array_equal(message["frame"], depth_frame)
    for topic, point_cloud in (
        ("/neuracore/POINT_CLOUDS/lidar", expected["stored_point_cloud"]),
        ("/neuracore/POINT_CLOUDS/inline_lidar", expected["inline_point_cloud"]),
    ):
        (message,) = messages_by_topic[topic]
        np.testing.assert_array_equal(message["points"], point_cloud.points)
        assert message["points"].dtype == np.float16
        if point_cloud.rgb_points is None:
            assert message["rgb_points"] is None
        else:
            np.testing.assert_array_equal(message["rgb_points"], point_cloud.rgb_points)


def test_video_attachment_frame_reader_returns_b_frame_video_in_display_order():
    gray_levels = [10, 50, 90, 130, 170, 210]
    video_bytes = _gray_rgb_video_bytes(gray_levels, with_b_frames=True)
    with av.open(io.BytesIO(video_bytes)) as container:
        packets = [
            packet for packet in container.demux(video=0) if packet.pts is not None
        ]
    packet_pts_in_decode_order = [packet.pts for packet in packets]
    assert packet_pts_in_decode_order != sorted(packet_pts_in_decode_order)

    frame_reader = VideoAttachmentFrameReader("RGB_IMAGES/front/lossy.mp4", video_bytes)
    try:
        frames = [
            frame_reader.fill_message({"timestamp": index, "frame_idx": index})["frame"]
            for index in range(len(gray_levels))
        ]
    finally:
        frame_reader.close()

    np.testing.assert_allclose(
        [int(frame[0, 0, 0]) for frame in frames], gray_levels, atol=2
    )
