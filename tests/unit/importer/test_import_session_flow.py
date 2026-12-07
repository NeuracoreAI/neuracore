from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from neuracore_types import (
    IMPORT_SESSION_ITEM_KEY_MAX_LENGTH,
    ImportSession,
    ImportSessionItemState,
)

from neuracore.importer.core import base as base_module
from neuracore.importer.core.base import ImportItem, NeuracoreDatasetImporter
from neuracore.importer.core.exceptions import ImporterError, ImportError
from neuracore.importer.core.import_session import ImportSessionError


class _SessionTestImporter(NeuracoreDatasetImporter):
    item_count = 4
    dataset_name = "test-dataset"

    def build_work_items(self):
        return [ImportItem(index=i) for i in range(self.item_count)]

    def item_key(self, item):
        return f"episode-{item.index}"

    def import_item(self, item):
        return None

    def _record_step(self, step, timestamp):
        return None

    def _resolve_source_path(self, source, source_name):
        return source


def _session(
    expected_recording_count: int = 4, recording_count: int = 0
) -> ImportSession:
    return ImportSession(
        id="session-1",
        org_id="org-1",
        robot_id="robot-id",
        dataset_id="dataset-id",
        created_by="user-1",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        expected_recording_count=expected_recording_count,
        recording_count=recording_count,
        is_complete=recording_count == expected_recording_count,
    )


def _importer(dataset_dir):
    config = MagicMock()
    config.robot.name = "test_robot"
    config.frequency = 30.0
    return _SessionTestImporter(
        dataset_dir=dataset_dir,
        dataset_config=config,
        output_dataset_id="dataset-id",
        robot_id="robot-id",
        max_workers=2,
    )


@pytest.fixture
def importer(tmp_path):
    return _importer(tmp_path)


class _SessionApi:
    """Plays the backend for the session calls import_all makes."""

    def __init__(self, monkeypatch):
        self.created: list[dict] = []
        self.session: ImportSession | None = None
        self.item_keys = {
            ImportSessionItemState.SAVED: set(),
            ImportSessionItemState.IN_FLIGHT: set(),
        }
        self.listed: list[ImportSessionItemState] = []
        api = self

        def create(**kwargs):
            api.created.append(kwargs)
            return api.session or _session(kwargs["expected_recording_count"])

        def list_item_keys(session_id, state):
            assert session_id == "session-1"
            api.listed.append(state)
            return set(api.item_keys[state])

        monkeypatch.setattr(base_module, "create_import_session", create)
        monkeypatch.setattr(
            base_module, "list_import_session_item_keys", list_item_keys
        )


@pytest.fixture
def api(monkeypatch):
    return _SessionApi(monkeypatch)


def _record_live_runs(importer, monkeypatch):
    """Pre-check passes; records the session and items of each live run."""
    runs: list[tuple[str | None, list[int]]] = []

    def run_import_workers(items, worker_count, use_precheck_result_queue=False):
        if not use_precheck_result_queue:
            runs.append((importer._import_session_id, [item.index for item in items]))
        return [], [], None

    monkeypatch.setattr(importer, "_run_import_workers", run_import_workers)
    return runs


@pytest.fixture
def live_runs(importer, monkeypatch):
    return _record_live_runs(importer, monkeypatch)


def test_a_new_import_creates_a_session_for_the_selection(importer, api, live_runs):
    importer.import_all()

    assert len(api.created) == 1
    created = api.created[0]
    assert created["robot_id"] == "robot-id"
    assert created["dataset_id"] == "dataset-id"
    assert created["expected_recording_count"] == 4
    assert created["label"] is None
    assert len(created["fingerprint"]) == 64
    assert live_runs == [("session-1", [0, 1, 2, 3])]


def test_the_fingerprint_does_not_depend_on_where_the_dataset_is(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = _importer(first_dir)
    second = _importer(second_dir)
    items = first.build_work_items()

    assert first._source_fingerprint(items) == second._source_fingerprint(items)


def test_the_fingerprint_identifies_the_dataset_and_its_items(importer):
    items = importer.build_work_items()
    fingerprint = importer._source_fingerprint(items)

    assert importer._source_fingerprint(list(reversed(items))) == fingerprint
    assert importer._source_fingerprint(items[:3]) != fingerprint
    importer.dataset_name = "other-dataset"
    assert importer._source_fingerprint(items) != fingerprint


def test_a_new_session_label_is_sent(importer, api, live_runs):
    importer.new_session_label = "retake"

    importer.import_all()

    assert api.created[0]["label"] == "retake"


def test_the_expected_count_is_the_random_sample(importer, api, live_runs):
    importer.random_sample = 2

    importer.import_all()

    assert api.created[0]["expected_recording_count"] == 2
    assert len(live_runs[0][1]) == 2


def test_a_rerun_samples_the_same_items_into_the_same_session(
    tmp_path, api, monkeypatch
):
    runs = []
    for _ in range(2):
        importer = _importer(tmp_path)
        importer.item_count = 50
        importer.random_sample = 5
        runs.append(_record_live_runs(importer, monkeypatch))
        importer.import_all()

    assert runs[0] == runs[1]
    assert api.created[0]["fingerprint"] == api.created[1]["fingerprint"]


def test_a_random_sample_picks_distinct_items_from_across_the_dataset(importer):
    importer.item_count = 1000
    importer.random_sample = 10
    items = importer.build_work_items()

    indexes = [item.index for item in importer._select_items(items)]

    assert len(indexes) == 10
    assert len(set(indexes)) == 10
    assert set(indexes) <= set(range(1000))
    assert max(indexes) - min(indexes) > 9


def test_a_random_sample_is_seeded_by_the_dataset(importer):
    importer.item_count = 1000
    importer.random_sample = 10
    items = importer.build_work_items()
    selected = importer._select_items(items)

    assert importer._select_items(items) == selected
    importer.dataset_name = "other-dataset"
    assert importer._select_items(items) != selected


def test_a_random_sample_larger_than_the_dataset_imports_every_item(
    importer, api, live_runs
):
    importer.random_sample = 10

    importer.import_all()

    assert api.created[0]["expected_recording_count"] == 4
    [(_, imported)] = live_runs
    assert sorted(imported) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("item_count", "random_sample"), [(0, 5), (4, 0)], ids=["no_items", "no_sample"]
)
def test_an_empty_selection_creates_no_session(
    importer, api, live_runs, item_count, random_sample
):
    importer.item_count = item_count
    importer.random_sample = random_sample

    importer.import_all()

    assert api.created == []
    assert live_runs == []


def test_a_resumed_random_sample_imports_only_its_unsaved_items(
    tmp_path, api, monkeypatch
):
    def run():
        importer = _importer(tmp_path)
        importer.item_count = 50
        importer.random_sample = 5
        runs = _record_live_runs(importer, monkeypatch)
        importer.import_all()
        return runs

    [(_, sampled)] = run()
    api.session = _session(expected_recording_count=5, recording_count=2)
    api.item_keys[ImportSessionItemState.SAVED] = {
        f"episode-{index}" for index in sampled[:2]
    }

    assert run() == [("session-1", sampled[2:])]
    assert [created["expected_recording_count"] for created in api.created] == [5, 5]
    assert api.created[0]["fingerprint"] == api.created[1]["fingerprint"]


def test_a_completed_file_of_an_earlier_release_is_ignored(
    tmp_path, importer, api, live_runs
):
    completed_file = tmp_path / ".neuracore_import_completed_dataset-id.txt"
    completed_file.write_text(":0\n:1\n", encoding="utf-8")

    importer.import_all()

    assert api.created[0]["expected_recording_count"] == 4
    assert live_runs == [("session-1", [0, 1, 2, 3])]


def test_the_pre_check_runs_before_the_session_is_created(importer, api, monkeypatch):
    created_at_precheck: list[int] = []

    def run_import_workers(items, worker_count, use_precheck_result_queue=False):
        if use_precheck_result_queue:
            created_at_precheck.append(len(api.created))
        return [], [], None

    monkeypatch.setattr(importer, "_run_import_workers", run_import_workers)

    importer.import_all()

    assert created_at_precheck == [0]
    assert len(api.created) == 1


def test_a_dry_run_creates_no_session(importer, api, live_runs):
    importer.dry_run = True

    importer.import_all()

    assert api.created == []
    assert live_runs == [(None, [0, 1, 2, 3])]


def test_a_session_create_failure_stops_the_import(importer, monkeypatch, live_runs):
    def create(**_kwargs):
        raise ImportSessionError("Failed to create import session: HTTP 403")

    monkeypatch.setattr(base_module, "create_import_session", create)

    with pytest.raises(ImportSessionError, match="HTTP 403"):
        importer.import_all()

    assert live_runs == []


def test_creating_a_session_requires_a_robot_id(importer, api, live_runs):
    importer.robot_id = None

    with pytest.raises(ImporterError, match="robot_id is required"):
        importer.import_all()

    assert api.created == []


@pytest.mark.parametrize(
    ("keys", "message"),
    [
        (["a", "a"], "More than one item"),
        (["a", ""], "1 to"),
        (["a", "k" * (IMPORT_SESSION_ITEM_KEY_MAX_LENGTH + 1)], "1 to"),
    ],
    ids=["duplicate", "empty", "too_long"],
)
def test_invalid_item_keys_stop_the_import_before_a_session_exists(
    importer, api, live_runs, monkeypatch, keys, message
):
    importer.item_count = len(keys)
    monkeypatch.setattr(importer, "item_key", lambda item: keys[item.index])

    with pytest.raises(ImporterError, match=message):
        importer.import_all()

    assert api.created == []


class TestResume:
    def test_imports_only_items_neither_saved_nor_uploading(
        self, importer, api, live_runs
    ):
        api.session = _session(recording_count=1)
        api.item_keys[ImportSessionItemState.SAVED] = {"episode-1"}
        api.item_keys[ImportSessionItemState.IN_FLIGHT] = {"episode-0", "episode-1"}

        importer.import_all()

        assert live_runs == [("session-1", [2, 3])]
        assert api.listed == [
            ImportSessionItemState.IN_FLIGHT,
            ImportSessionItemState.SAVED,
        ]

    def test_reports_the_progress_of_the_session(self, importer, api, live_runs):
        importer.logger = MagicMock()
        api.session = _session(recording_count=1)
        api.item_keys[ImportSessionItemState.SAVED] = {"episode-1"}
        api.item_keys[ImportSessionItemState.IN_FLIGHT] = {"episode-0", "episode-1"}

        importer.import_all()

        importer.logger.info.assert_any_call(
            "Resuming import session %s: %s of %s saved, %s uploading; "
            "importing %s episode(s).",
            "session-1",
            1,
            4,
            1,
            2,
        )

    def test_a_complete_session_imports_nothing(self, importer, api, live_runs):
        api.session = _session(recording_count=4)

        importer.import_all()

        assert live_runs == []
        assert api.listed == []

    def test_a_session_with_every_item_saved_or_uploading_imports_nothing(
        self, importer, api, live_runs
    ):
        importer.item_count = 2
        api.session = _session(expected_recording_count=2, recording_count=1)
        api.item_keys[ImportSessionItemState.SAVED] = {"episode-0"}
        api.item_keys[ImportSessionItemState.IN_FLIGHT] = {"episode-1"}

        importer.import_all()

        assert live_runs == []


@pytest.mark.parametrize("worker_id", [0, 1])
def test_workers_disable_live_data_and_attach_without_registering(
    importer, monkeypatch, worker_id
):
    calls: list[tuple] = []
    nc = MagicMock()
    nc.login.side_effect = lambda: calls.append(("login",))
    nc.stop_live_data.side_effect = lambda: calls.append(("stop_live_data",))
    nc.connect_robot.side_effect = AssertionError("workers must not register")
    monkeypatch.setattr(base_module, "nc", nc)
    monkeypatch.setattr(
        base_module, "_attach_robot", lambda *args: calls.append(("attach", *args))
    )

    importer.prepare_worker(worker_id=worker_id)

    assert calls == [
        ("login",),
        ("stop_live_data",),
        ("attach", "test_robot", "robot-id", False),
    ]


@pytest.fixture
def worker_nc(importer, monkeypatch):
    """Worker 0 of the session with a mocked ``nc`` module."""
    nc = MagicMock()
    monkeypatch.setattr(base_module, "nc", nc)
    importer._import_session_id = "session-1"
    importer._worker_id = 0
    return nc


def test_recordings_start_in_the_import_session_under_the_item_key(importer, worker_nc):
    importer._start_recording(ImportItem(index=2), 5.0)

    worker_nc.start_recording.assert_called_once_with(
        timestamp=5.0,
        import_session_id="session-1",
        item_key="episode-2",
    )


def test_stopping_a_cloud_recording_waits_for_it(importer, worker_nc):
    worker_nc.get_cloud_recording_id.return_value = "recording-1"

    importer._stop_recording(12.5)

    worker_nc.stop_recording.assert_called_once_with(wait=True, timestamp=12.5)


def test_a_recording_that_never_reached_cloud_fails_the_episode(importer, worker_nc):
    worker_nc.get_cloud_recording_id.return_value = None

    with pytest.raises(ImportError, match="may already be saved"):
        importer._stop_recording(12.5)

    worker_nc.stop_recording.assert_not_called()
    worker_nc.get_cloud_recording_id.assert_called_once_with()


def test_an_episode_failing_at_stop_is_cancelled(importer, monkeypatch, worker_nc):
    worker_nc.get_cloud_recording_id.return_value = None
    importer.skip_on_error = "episode"

    def import_item(item):
        importer._start_recording(item, 0.0)
        importer._stop_recording(1.0)

    monkeypatch.setattr(importer, "import_item", import_item)
    error_queue = MagicMock()

    importer._step(ImportItem(index=4), 0, 0, 1, error_queue)

    worker_nc.cancel_recording.assert_called_once_with()
    worker_nc.stop_recording.assert_not_called()
    assert error_queue.put.call_args.args[0].item_index == 4


def test_an_episode_failing_before_it_starts_cancels_nothing(
    importer, monkeypatch, worker_nc
):
    importer.skip_on_error = "episode"

    def import_item(item):
        raise ImportError("Episode has no frames")

    monkeypatch.setattr(importer, "import_item", import_item)
    error_queue = MagicMock()

    importer._step(ImportItem(index=4), 0, 0, 1, error_queue)

    worker_nc.cancel_recording.assert_not_called()
    assert error_queue.put.call_args.args[0].item_index == 4


def test_a_finished_episode_is_not_cancelled_by_the_next_failure(
    importer, monkeypatch, worker_nc
):
    worker_nc.get_cloud_recording_id.return_value = "recording-1"
    importer.skip_on_error = "episode"
    importer._start_recording(ImportItem(index=1), 0.0)
    importer._stop_recording(1.0)

    def import_item(item):
        raise ImportError("Episode has no frames")

    monkeypatch.setattr(importer, "import_item", import_item)

    importer._step(ImportItem(index=2), 0, 0, 1, MagicMock())

    worker_nc.cancel_recording.assert_not_called()
