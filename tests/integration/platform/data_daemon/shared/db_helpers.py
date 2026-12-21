"""SQLite query primitives and polling helpers.

Provides the low-level building blocks used by :mod:`assertions` and
by test files that need to inspect the daemon's state DB or wait for
asynchronous events.

Contents:

- **DB store helpers** — :class:`DaemonDbStore` centralises SQLite
    connections and common ``SELECT`` patterns used across the test helpers.
- **DB query primitives** — thin wrappers around common ``SELECT`` patterns
    (:func:`fetch_all_rows`, :func:`fetch_recording`,
    :func:`fetch_all_traces`) used by both verification assertions and
    DB-readiness polls.
- **High-level DB fetchers** — :func:`fetch_trace_registration_stats`,
  :func:`fetch_expected_trace_count_reported`,
  :func:`fetch_recording_online_verification_stats`,
  :func:`fetch_recording_trace_upload_stats`.
- **Wait helpers** — :func:`wait_for_dataset_ready`,
  :func:`wait_for_offline_db_ready`, :func:`wait_for_all_traces_written`,
"""

from __future__ import annotations

import dataclasses
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from tests.integration.platform.data_daemon.shared.test_case.context_spec import (
        ContextResult,
    )

from neuracore_types import RecordingTagSource

import neuracore as nc
from neuracore.data_daemon.helpers import get_daemon_db_path
from tests.integration.platform.data_daemon.shared.db_constants import (
    COLUMN_DATASET_INDEX,
    COLUMN_EXPECTED_TRACE_COUNT,
    COLUMN_EXPECTED_TRACE_COUNT_REPORTED,
    COLUMN_LAST_UPDATED,
    COLUMN_PROGRESS_REPORTED,
    COLUMN_RECORDING_ID,
    COLUMN_RECORDING_INDEX,
    COLUMN_REGISTRATION_STATUS,
    COLUMN_ROBOT_INDEX,
    COLUMN_ROBOT_INSTANCE,
    COLUMN_STOPPED_AT,
    COLUMN_TRACE_ID,
    COLUMN_UPLOAD_STATUS,
    COLUMN_WRITE_STATUS,
    DATASETS_TABLE,
    RECORDING_PROGRESS_REPORTED,
    RECORDINGS_TABLE,
    ROBOTS_TABLE,
    ROW_PENDING,
    STAT_EXPECTED_TRACE_COUNT,
    STAT_EXPECTED_TRACE_COUNT_REPORTED,
    STAT_NON_PENDING_REGISTRATION_TRACES,
    STAT_PROGRESS_REPORTED,
    STAT_REGISTERED_TRACES,
    STAT_TOTAL_TRACES,
    STAT_UPLOAD_PROGRESS_TRACES,
    STAT_UPLOADED_TRACES,
    TRACE_REGISTRATION_PENDING,
    TRACE_REGISTRATION_REGISTERED,
    TRACE_UPLOAD_DETAIL_COLUMNS,
    TRACE_UPLOAD_INTEGER_COLUMNS,
    TRACE_UPLOAD_PROGRESS_STATUSES,
    TRACE_UPLOAD_STAT_REGISTRATION_STATUS_COUNTS,
    TRACE_UPLOAD_STAT_TRACE_ROWS,
    TRACE_UPLOAD_STAT_UPLOAD_STATUS_COUNTS,
    TRACE_UPLOAD_STAT_WRITE_STATUS_COUNTS,
    TRACE_UPLOAD_UPLOADED,
    TRACE_WRITE_DETAIL_COLUMNS,
    TRACE_WRITE_WRITTEN,
    TRACES_TABLE,
)
from tests.integration.platform.data_daemon.shared.disk_helpers import (
    list_recording_indexes_on_disk,
    normalize_recording_indexes,
)
from tests.integration.platform.data_daemon.shared.process_control import Timer
from tests.integration.platform.data_daemon.shared.reporting import (
    record_performance_event,
)
from tests.integration.platform.data_daemon.shared.test_case.constants import (
    MAX_TIME_TO_START_S,
)

logger = logging.getLogger(__name__)


class DaemonDbStore:
    """Encapsulate SQLite access patterns for daemon integration tests."""

    def __init__(self, db_path_provider: Callable[[], Any] = get_daemon_db_path):
        self._db_path_provider = db_path_provider

    @staticmethod
    def _table_name(table: str) -> str:
        return str(table)

    def connect(self) -> sqlite3.Connection:
        """Return a read-write SQLite connection to the active daemon state DB."""
        conn = sqlite3.connect(str(self._db_path_provider()))
        conn.row_factory = sqlite3.Row
        return conn

    def connect_read_only(self) -> sqlite3.Connection:
        """Return a read-only URI-mode connection to the active daemon state DB."""
        conn = sqlite3.connect(
            f"file:{self._db_path_provider()}?mode=ro",
            uri=True,
        )
        conn.row_factory = sqlite3.Row
        return conn

    def fetch_all_rows(self, table: str) -> list[dict[str, Any]]:
        """Return every row from the named table in the daemon state DB."""
        table_name = self._table_name(table)
        with closing(self.connect()) as conn:
            rows = conn.execute(f"SELECT * FROM {table_name}").fetchall()  # noqa: S608
        return [dict(row) for row in rows]

    def list_tables(self) -> set[str]:
        """Return the names of all user tables currently present in the daemon DB."""
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        return {str(row[0]) for row in rows}

    def table_exists(
        self,
        conn: sqlite3.Connection,
        table: str,
    ) -> bool:
        """Return ``True`` when ``table`` exists in the SQLite database."""
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
            (self._table_name(table),),
        ).fetchone()
        return row is not None

    def table_columns(
        self,
        conn: sqlite3.Connection,
        table: str,
    ) -> set[str]:
        """Return the column names for the given SQLite table."""
        table_name = self._table_name(table)
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()  # noqa: S608
        return {str(row[1]) for row in rows}

    def fetch_row_by_index(
        self, table: str, index_column: str, index: int
    ) -> dict[str, Any] | None:
        """Return the ``table`` row whose ``index_column`` is ``index``, if any."""
        table_name = self._table_name(table)
        with closing(self.connect()) as conn:
            row = conn.execute(
                f"SELECT * FROM {table_name} WHERE {index_column} = ?",  # noqa: S608
                (index,),
            ).fetchone()
        return dict(row) if row is not None else None

    def fetch_recording(self, recording_key: int | str) -> dict[str, Any] | None:
        """Return the recording row for ``recording_key`` if it exists.

        ``recording_key`` is the daemon's correlation key: the local INTEGER
        ``recording_index``.
        """
        correlation_column = COLUMN_RECORDING_INDEX
        with closing(self.connect()) as conn:
            row = conn.execute(
                f"SELECT * FROM {RECORDINGS_TABLE} WHERE {correlation_column} = ?",
                (recording_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def fetch_recordings_for_source(
        self,
        robot_index: int,
        robot_instance: int,
    ) -> list[dict[str, Any]]:
        """Return recording rows for one source ordered by ``recording_index``.

        Source identity is ``(robot_index, robot_instance)``: the robot's row in
        the daemon, which labels its logged data. This mirrors the daemon's own
        source lookup (``idx_recordings_robot_row``) and is how tests correlate
        a worker's recordings to daemon-minted ``recording_index`` values
        without seeing the local handle.
        """
        with closing(self.connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM {RECORDINGS_TABLE} "
                f"WHERE {COLUMN_ROBOT_INDEX} = ? AND {COLUMN_ROBOT_INSTANCE} = ? "
                f"ORDER BY {COLUMN_RECORDING_INDEX}",
                (robot_index, robot_instance),
            ).fetchall()
        return [dict(row) for row in rows]

    def fetch_all_traces(
        self,
        recording_key: int | str,
        *,
        columns: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return trace rows for one recording, limited to available columns.

        Traces join to recordings on the correlation column, the integer
        ``recording_index``.
        """
        correlation_column = COLUMN_RECORDING_INDEX
        with closing(self.connect_read_only()) as conn:
            if not self.table_exists(conn, TRACES_TABLE):
                return []

            trace_columns = self.table_columns(conn, TRACES_TABLE)
            if correlation_column not in trace_columns:
                return []

            if columns is None:
                selected_columns = sorted(trace_columns)
            else:
                selected_columns = [col for col in columns if col in trace_columns]

            if not selected_columns:
                return []

            order_by_columns = [
                col
                for col in (COLUMN_LAST_UPDATED, COLUMN_TRACE_ID)
                if col in selected_columns
            ]
            order_by_clause = (
                f" ORDER BY {', '.join(order_by_columns)}" if order_by_columns else ""
            )
            rows = conn.execute(
                f"SELECT {', '.join(selected_columns)} "
                f"FROM {TRACES_TABLE} "
                f"WHERE {correlation_column} = ?{order_by_clause}",
                (recording_key,),
            ).fetchall()

        return [{column: row[column] for column in selected_columns} for row in rows]


_TEST_STORE = DaemonDbStore()


def connect_daemon_db() -> sqlite3.Connection:
    """Return a read-write SQLite connection to the active daemon state DB."""
    return _TEST_STORE.connect()


def connect_daemon_db_read_only() -> sqlite3.Connection:
    """Return a read-only URI-mode connection to the active daemon state DB."""
    return _TEST_STORE.connect_read_only()


def fetch_all_rows(table: str) -> list[dict[str, Any]]:
    """Return every row from the named table in the daemon state DB."""
    return _TEST_STORE.fetch_all_rows(table)


def list_tables() -> set[str]:
    """Return the names of all user tables currently present in the daemon DB."""
    return _TEST_STORE.list_tables()


def sqlite_table_exists(conn: sqlite3.Connection, table: str) -> bool:
    """Return ``True`` when ``table`` exists in the SQLite database."""
    return _TEST_STORE.table_exists(conn, table)


def sqlite_table_columns(
    conn: sqlite3.Connection,
    table: str,
) -> set[str]:
    """Return the column names for the given SQLite table."""
    return _TEST_STORE.table_columns(conn, table)


def fetch_recording(recording_key: int | str) -> dict[str, Any] | None:
    """Return the recording row for the ``recording_index`` key, if present."""
    return _TEST_STORE.fetch_recording(recording_key)


def fetch_recordings_for_source(
    robot_index: int,
    robot_instance: int,
) -> list[dict[str, Any]]:
    """Return recording rows for one source ordered by ``recording_index``."""
    return _TEST_STORE.fetch_recordings_for_source(robot_index, robot_instance)


def fetch_all_traces(
    recording_key: int | str,
    *,
    columns: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return trace rows for one recording, limited to available columns."""
    return _TEST_STORE.fetch_all_traces(recording_key, columns=columns)


def wait_for_recording_index_for_source(
    robot_index: int,
    robot_instance: int,
    *,
    after_index: int = 0,
    timeout_s: float = 30.0,
    poll_interval_s: float = 0.1,
) -> int:
    """Block until the daemon assigns a recording with index > ``after_index``.

    Returns the highest ``recording_index`` for ``(robot_index, robot_instance)``
    once it exceeds ``after_index`` — i.e. the recording just started. The daemon
    assigns ``recording_index`` the moment it sees ``StartRecording``, so a short
    poll covers the window between the producer's ``start_recording`` call and the
    daemon persisting the row.

    Gating on a *new, higher* index rather than a raw row count keeps this robust
    to the recording reaper, which deletes a recording's row once it is fully
    uploaded: the just-started recording is always the highest-indexed row for the
    source and is never reaped before the next recording starts, but older
    fully-uploaded rows can vanish mid-session, so the row *count* is not
    monotonic. Pass the previously-resolved index as ``after_index`` (``0`` for
    the first recording of a source).

    Raises:
        TimeoutError: If no recording with index > ``after_index`` appears in time.
    """
    deadline = time.monotonic() + timeout_s
    newest: int | None = None
    while True:
        try:
            rows = fetch_recordings_for_source(robot_index, robot_instance)
        except sqlite3.OperationalError:
            # Daemon has created the DB file but not yet the schema; retry.
            rows = []
        indices = [int(row[COLUMN_RECORDING_INDEX]) for row in rows]
        newest = max(indices) if indices else None
        if newest is not None and newest > after_index:
            return newest
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Daemon did not assign a new recording_index for source "
                f"({robot_index}, {robot_instance}); expected an index greater than "
                f"{after_index}, newest seen {newest} after {timeout_s}s."
            )
        time.sleep(poll_interval_s)


def assert_offline_recordings_pending(results: list[ContextResult]) -> None:
    """Assert offline recordings exist by ``recording_index`` with cloud id NULL.

    In offline mode the daemon assigns ``recording_index`` immediately but the
    cloud ``recording_id`` stays NULL until the daemon is online and
    ``/recording/start`` lands. This confirms that contract per
    ``recording_index`` captured by each worker.

    Raises:
        AssertionError: If a recording row is missing or already has a cloud id.
    """
    for result in results:
        rows_by_index = {
            row[COLUMN_RECORDING_INDEX]: row
            for row in fetch_recordings_for_source(result.source[0], result.source[1])
        }
        for recording_index in result.recording_indexes:
            row = rows_by_index.get(recording_index)
            assert row is not None, (
                f"Offline recording_index {recording_index} for source "
                f"{result.source} has no recordings row"
            )
            assert row.get(COLUMN_RECORDING_ID) is None, (
                f"Offline recording_index {recording_index} unexpectedly already "
                f"has cloud recording_id={row.get(COLUMN_RECORDING_ID)!r}"
            )


def resolve_cloud_recording_ids(
    results: list[ContextResult],
    *,
    timeout_s: float = 60.0,
    observed: ObservedRecordingUploads | None = None,
) -> list[ContextResult]:
    """Return copies of *results* with cloud ``recording_ids`` resolved.

    The cloud ``recording_id`` is populated asynchronously by the
    start-notifier once the daemon is online, so the captured ids may have been
    NULL at record time; observed ids from :func:`latching_upload_observer`
    are preferred since the reaper can delete a row before this reads it.

    Resolving from the DB rather than ``nc.get_cloud_recording_id`` is required
    here: recordings are made in worker subprocesses, so the verifying process
    has no active recording context to resolve against — only the daemon-assigned
    ``recording_index`` values carried on each result.

    Raises:
        AssertionError: If any recording's cloud id is not populated in time.
    """
    resolved: list[ContextResult] = []
    for result in results:
        cloud_ids: list[str] = []
        for recording_index in result.recording_indexes:
            cloud_id = observed.get_cloud_id(recording_index) if observed else None
            if not cloud_id:
                cloud_id = _wait_for_cloud_recording_id(
                    recording_index, timeout_s=timeout_s
                )
            assert cloud_id, (
                f"Cloud recording_id never populated for recording_index "
                f"{recording_index} (robot {result.robot_name!r}) within "
                f"{timeout_s}s"
            )
            cloud_ids.append(cloud_id)
        resolved.append(dataclasses.replace(result, recording_ids=cloud_ids))
    return resolved


def _wait_for_cloud_recording_id(
    recording_index: int,
    *,
    timeout_s: float,
    poll_interval_s: float = 0.5,
) -> str | None:
    """Poll the daemon DB until ``recording_index`` has a cloud id, or time out."""
    deadline = time.monotonic() + timeout_s
    while True:
        row = fetch_recording(recording_index)
        if row is not None and row.get(COLUMN_RECORDING_ID):
            return str(row[COLUMN_RECORDING_ID])
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_interval_s)


# ---------------------------------------------------------------------------
# High-level DB fetchers
# ---------------------------------------------------------------------------


def fetch_trace_registration_stats(recording_key: int | str) -> tuple[int, int]:
    """Return ``(total_traces, non_pending_traces)`` for a recording.

    Queries the ``traces`` table and counts all rows for ``recording_key``
    plus the subset whose ``registration_status`` is not ``"pending"``.

    Args:
        recording_key: The ``recording_index`` correlation key to query.

    Returns:
        A two-tuple of ``(total_trace_count, non_pending_registration_count)``.
    """
    traces = fetch_all_traces(
        recording_key,
        columns=[COLUMN_REGISTRATION_STATUS],
    )
    non_pending = sum(
        1
        for trace in traces
        if trace.get(COLUMN_REGISTRATION_STATUS) != TRACE_REGISTRATION_PENDING
    )
    return len(traces), non_pending


def fetch_expected_trace_count_reported(recording_key: int | str) -> int | None:
    """Return the ``expected_trace_count_reported`` value for a recording row.

    Args:
        recording_key: The ``recording_index`` correlation key to look up.

    Returns:
        The integer value of ``expected_trace_count_reported``, or ``None``
        when the recording row is not found.
    """
    row = fetch_recording(recording_key)
    if row is None or row.get(COLUMN_EXPECTED_TRACE_COUNT_REPORTED) is None:
        return None
    return int(row[COLUMN_EXPECTED_TRACE_COUNT_REPORTED])


def fetch_recording_online_verification_stats(
    recording_key: int | str,
) -> dict[str, int | str | None]:
    """Fetch a comprehensive set of online-verification stats for one recording.

    Queries both the ``recordings`` and ``traces`` tables with column-existence
    guards so the function works even on older DB schemas that may be missing
    some columns.  Handles missing DB files gracefully by returning a zeroed-out
    default dict.

    Args:
        recording_key: The ``recording_index`` correlation key to inspect.

    Returns:
        A dict with the following keys:

        - ``expected_trace_count`` — value from the recordings row, or
          ``None`` when absent.
        - ``expected_trace_count_reported`` — ``int`` from the recordings row.
        - ``progress_reported`` — string status from the recordings row.
        - ``total_traces`` — total number of trace rows for this recording.
        - ``non_pending_registration_traces`` — traces with
          ``registration_status != 'pending'``.
        - ``registered_traces`` — traces with
          ``registration_status == 'registered'``.
        - ``upload_progress_traces`` — traces with ``upload_status`` in
          ``{'queued', 'uploading', 'uploaded'}``.
        - ``uploaded_traces`` — traces with ``upload_status == 'uploaded'``.
    """
    default_stats: dict[str, int | str | None] = {
        STAT_EXPECTED_TRACE_COUNT: None,
        STAT_EXPECTED_TRACE_COUNT_REPORTED: None,
        STAT_PROGRESS_REPORTED: None,
        STAT_TOTAL_TRACES: 0,
        STAT_NON_PENDING_REGISTRATION_TRACES: 0,
        STAT_REGISTERED_TRACES: 0,
        STAT_UPLOAD_PROGRESS_TRACES: 0,
        STAT_UPLOADED_TRACES: 0,
    }

    try:
        recording_row = fetch_recording(recording_key)
        traces = fetch_all_traces(
            recording_key,
            columns=[COLUMN_REGISTRATION_STATUS, COLUMN_UPLOAD_STATUS],
        )
    except sqlite3.OperationalError:
        return default_stats

    expected_trace_count = _optional_int(
        recording_row,
        COLUMN_EXPECTED_TRACE_COUNT,
    )
    expected_trace_count_reported = _optional_int(
        recording_row,
        COLUMN_EXPECTED_TRACE_COUNT_REPORTED,
    )
    progress_reported = _optional_str(
        recording_row,
        COLUMN_PROGRESS_REPORTED,
    )
    non_pending_registration_traces = sum(
        1
        for trace in traces
        if trace.get(COLUMN_REGISTRATION_STATUS)
        not in {None, TRACE_REGISTRATION_PENDING}
    )
    registered_traces = sum(
        1
        for trace in traces
        if trace.get(COLUMN_REGISTRATION_STATUS) == TRACE_REGISTRATION_REGISTERED
    )
    upload_progress_traces = sum(
        1
        for trace in traces
        if trace.get(COLUMN_UPLOAD_STATUS) in TRACE_UPLOAD_PROGRESS_STATUSES
    )
    uploaded_traces = sum(
        1
        for trace in traces
        if trace.get(COLUMN_UPLOAD_STATUS) == TRACE_UPLOAD_UPLOADED
    )

    return {
        STAT_EXPECTED_TRACE_COUNT: expected_trace_count,
        STAT_EXPECTED_TRACE_COUNT_REPORTED: expected_trace_count_reported,
        STAT_PROGRESS_REPORTED: progress_reported,
        STAT_TOTAL_TRACES: len(traces),
        STAT_NON_PENDING_REGISTRATION_TRACES: non_pending_registration_traces,
        STAT_REGISTERED_TRACES: registered_traces,
        STAT_UPLOAD_PROGRESS_TRACES: upload_progress_traces,
        STAT_UPLOADED_TRACES: uploaded_traces,
    }


def fetch_recording_trace_upload_stats(
    recording_key: int | str,
) -> dict[str, object]:
    """Fetch per-trace upload and registration status counts for a recording.

    Returns aggregate counts broken down by ``write_status``,
    ``registration_status``, and ``upload_status``, plus a full list of
    per-trace row snapshots.  Handles missing tables and columns gracefully.

    Args:
        recording_key: The ``recording_index`` correlation key to inspect.

    Returns:
        A dict containing:

        - ``write_status_counts`` — ``{status: count}`` for ``write_status``.
        - ``registration_status_counts`` — ``{status: count}`` for
          ``registration_status``.
        - ``upload_status_counts`` — ``{status: count}`` for ``upload_status``.
        - ``trace_rows`` — list of per-trace dicts with selected columns.
    """
    default_result: dict[str, object] = {
        TRACE_UPLOAD_STAT_WRITE_STATUS_COUNTS: {},
        TRACE_UPLOAD_STAT_REGISTRATION_STATUS_COUNTS: {},
        TRACE_UPLOAD_STAT_UPLOAD_STATUS_COUNTS: {},
        TRACE_UPLOAD_STAT_TRACE_ROWS: [],
    }

    selected_columns = list(TRACE_UPLOAD_DETAIL_COLUMNS)

    try:
        rows = fetch_all_traces(recording_key, columns=selected_columns)
    except sqlite3.OperationalError:
        return default_result

    write_status_counts: dict[str, int] = {}
    registration_status_counts: dict[str, int] = {}
    upload_status_counts: dict[str, int] = {}
    trace_rows: list[dict[str, object]] = []

    for row in rows:
        trace_row: dict[str, object] = {}
        for col in selected_columns:
            if col not in row:
                continue

            value = row[col]
            if col in TRACE_UPLOAD_INTEGER_COLUMNS:
                trace_row[col] = int(value) if value is not None else None
            else:
                trace_row[col] = value
        trace_rows.append(trace_row)

        if COLUMN_WRITE_STATUS in trace_row:
            status = str(trace_row[COLUMN_WRITE_STATUS])
            write_status_counts[status] = write_status_counts.get(status, 0) + 1
        if COLUMN_REGISTRATION_STATUS in trace_row:
            status = str(trace_row[COLUMN_REGISTRATION_STATUS])
            registration_status_counts[status] = (
                registration_status_counts.get(status, 0) + 1
            )
        if COLUMN_UPLOAD_STATUS in trace_row:
            status = str(trace_row[COLUMN_UPLOAD_STATUS])
            upload_status_counts[status] = upload_status_counts.get(status, 0) + 1

    return {
        TRACE_UPLOAD_STAT_WRITE_STATUS_COUNTS: write_status_counts,
        TRACE_UPLOAD_STAT_REGISTRATION_STATUS_COUNTS: registration_status_counts,
        TRACE_UPLOAD_STAT_UPLOAD_STATUS_COUNTS: upload_status_counts,
        TRACE_UPLOAD_STAT_TRACE_ROWS: trace_rows,
    }


# ---------------------------------------------------------------------------
# Wait helpers
# ---------------------------------------------------------------------------


def poll_until_condition(
    condition: Callable[[], bool],
    *,
    timeout_s: float,
    poll_interval_s: float,
    timeout_message: str,
) -> None:
    """Poll ``condition`` until it returns ``True`` or timeout elapses.

    Args:
        condition: Callable returning ``True`` once the target condition is met.
        timeout_s: Maximum time in seconds to keep polling.
        poll_interval_s: Delay between polls in seconds.
        timeout_message: Message used when the timeout is reached.

    Raises:
        TimeoutError: If the condition is not met before ``timeout_s``.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(poll_interval_s)
    raise TimeoutError(timeout_message)


def wait_for_dataset_ready(
    dataset_name: str,
    expected_recording_count: int = 1,
    timeout_s: float = 120.0,
    poll_interval_s: float = 1.5,
) -> None:
    """Block until the named dataset contains the expected number of recordings.

    Polls :func:`neuracore.get_dataset` until ``len(dataset) ==
    expected_recording_count``. Does not verify DB upload state or cloud
    finalization — those are separate concerns.

    Args:
        dataset_name: Name of the dataset to poll.
        expected_recording_count: Exact number of recordings to wait for.
        timeout_s: Maximum time to wait in seconds before raising.
        poll_interval_s: Seconds between successive polls.

    Raises:
        TimeoutError: If the dataset does not have ``expected_recording_count``
            recordings within ``timeout_s`` seconds.
    """
    wait_start = time.perf_counter()
    last_error: Exception | None = None
    recording_count: int | None = None
    poll_count = 0
    record_performance_event(
        "backend_dataset_visibility",
        "started",
        details={"expected_recording_count": expected_recording_count},
    )
    while True:
        poll_count += 1
        poll_started = time.perf_counter()
        try:
            dataset = nc.get_dataset(dataset_name)
            recording_count = len(dataset)
            poll_elapsed_s = time.perf_counter() - poll_started
            record_performance_event(
                "backend_dataset_visibility",
                "poll",
                elapsed_s=poll_elapsed_s,
                details={
                    "poll": poll_count,
                    "recording_count": recording_count,
                    "expected_recording_count": expected_recording_count,
                    "outcome": "ok",
                },
            )
            if recording_count == expected_recording_count:
                record_performance_event(
                    "backend_dataset_visibility",
                    "completed",
                    elapsed_s=time.perf_counter() - wait_start,
                    details={
                        "poll_count": poll_count,
                        "recording_count": recording_count,
                        "outcome": "visible",
                    },
                )
                return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            record_performance_event(
                "backend_dataset_visibility",
                "poll",
                elapsed_s=time.perf_counter() - poll_started,
                details={
                    "poll": poll_count,
                    "outcome": "error",
                    "error_type": type(exc).__name__,
                },
            )

        elapsed_s = time.perf_counter() - wait_start
        if elapsed_s >= timeout_s:
            record_performance_event(
                "backend_dataset_visibility",
                "failed",
                elapsed_s=elapsed_s,
                details={
                    "poll_count": poll_count,
                    "recording_count": recording_count,
                    "outcome": "timeout",
                },
            )
            raise TimeoutError(
                f"Timed out waiting for dataset '{dataset_name}' to have "
                f"{expected_recording_count} recording(s) after {timeout_s}s. "
                f"Has {recording_count if recording_count is not None else 0} "
                f"recording(s)."
            ) from last_error

        time.sleep(min(poll_interval_s, max(0.0, timeout_s - elapsed_s)))


def wait_for_recordings_finalized(
    dataset_name: str,
    recording_ids: set[str],
    *,
    timeout_s: float = 120.0,
    poll_interval_s: float = 2.0,
) -> None:
    """Block until every recording in ``recording_ids`` has a finalized end_time.

    The backend updates a recording's ``end_time`` asynchronously.  This helper
    re-fetches the dataset on each poll and returns once every expected
    recording exists and has a non-null ``end_time``.  Duration correctness is
    checked later by the structural verification pass so failures surface
    immediately instead of polling for a duration value that is already final.

    Args:
        dataset_name: Name of the dataset to poll.
        recording_ids: Set of recording IDs that must all be finalized.
        timeout_s: Maximum time to wait before raising.
        poll_interval_s: Seconds between successive polls.

    Raises:
        TimeoutError: If not all recordings are finalized within ``timeout_s``.
    """
    deadline = time.monotonic() + timeout_s
    last_missing = set(recording_ids)
    last_without_end_time: set[str] = set()

    while time.monotonic() < deadline:
        try:
            dataset = nc.get_dataset(dataset_name)
        except Exception:  # noqa: BLE001
            time.sleep(poll_interval_s)
            continue

        seen: set[str] = set()
        without_end_time: set[str] = set()
        for recording in dataset:
            rec_id = str(recording.id)
            if rec_id not in recording_ids:
                continue
            seen.add(rec_id)
            if recording.end_time is None:
                without_end_time.add(rec_id)

        missing = recording_ids - seen
        if not missing and not without_end_time:
            return

        last_missing = missing
        last_without_end_time = without_end_time
        time.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))

    raise TimeoutError(
        f"Recordings in dataset '{dataset_name}' did not finalize within "
        f"{timeout_s}s. Missing: {sorted(last_missing)}. "
        f"Without end_time: {sorted(last_without_end_time)}"
    )


def assert_no_qa_failures_until(
    dataset_name: str,
    recording_ids: set[str],
    *,
    deadline: float,
    poll_interval_s: float = 5.0,
) -> None:
    """Fail as soon as any recording in ``recording_ids`` gets a QA tag.

    The backend runs QA as an asynchronous task after a recording is saved and
    writes one QA tag per failed check. It marks nothing when QA has finished,
    so this re-fetches the dataset until ``deadline`` and fails on the first
    QA tag seen. The dataset is always read at least once, even when
    ``deadline`` has already passed.

    Args:
        dataset_name: Name of the dataset to poll.
        recording_ids: IDs of the recordings that must not fail QA.
        deadline: ``time.monotonic()`` value at which to stop polling.
        poll_interval_s: Seconds between successive polls.

    Raises:
        AssertionError: If any recording has a QA tag.
    """
    while True:
        dataset = nc.get_dataset(dataset_name)
        failures = {
            str(recording.id): [
                f"{tag.name} ({finding.description}"
                + (
                    f", {finding.trace.data_type.value}/{finding.trace.sensor_name}"
                    if finding.trace is not None
                    else ""
                )
                + ")"
                for tag in recording.tags
                if tag.source == RecordingTagSource.QA
                for finding in tag.findings
            ]
            for recording in dataset
            if str(recording.id) in recording_ids
        }
        failures = {rec_id: found for rec_id, found in failures.items() if found}
        assert not failures, (
            f"{len(failures)} recording(s) in dataset '{dataset_name}' failed QA:\n"
            + "\n".join(
                f"  Recording {rec_id}:\n" + "\n".join(f"    - {f}" for f in found)
                for rec_id, found in failures.items()
            )
        )
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            return
        time.sleep(min(poll_interval_s, remaining_s))


def wait_for_offline_db_ready(
    timeout_s: float = MAX_TIME_TO_START_S,
    *,
    expected_recording_keys: Iterable[int | str] | None = None,
) -> None:
    """Block until the offline daemon's SQLite DB schema is ready for queries.

    The daemon can create the SQLite file before finishing schema
    initialisation, so tests that query ``recordings``/``traces`` immediately
    after startup may race and fail with ``no such table``.  This helper polls
    until both tables exist.

    Args:
        timeout_s: Maximum seconds to wait before raising.
        expected_recording_keys: When supplied, also waits until at least one of
            the expected recording directories exists on disk, preventing a
            false-positive ``ready`` result from an empty-but-initialised DB.
            Keys are ``recording_index`` values.

    Raises:
        AssertionError: If the DB is not ready within ``timeout_s`` seconds.
    """
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    required_tables = {
        RECORDINGS_TABLE,
        TRACES_TABLE,
    }
    target_recording_keys = normalize_recording_indexes(expected_recording_keys)
    list_on_disk = list_recording_indexes_on_disk

    with Timer(timeout_s, label="daemon.offline_db_ready", always_log=True):
        while time.monotonic() < deadline:
            db_path = get_daemon_db_path()
            if not db_path.exists():
                time.sleep(0.1)
                continue

            if not target_recording_keys and not list_on_disk():
                time.sleep(0.1)
                continue

            try:
                existing_tables = list_tables()
            except sqlite3.OperationalError as exc:
                last_error = exc
                time.sleep(0.1)
                continue

            if required_tables.issubset(existing_tables):
                return

            time.sleep(0.1)

    db_path = get_daemon_db_path()
    existing_tables: set[str] = set()
    try:
        if db_path.exists():
            existing_tables = list_tables()
    except sqlite3.OperationalError as exc:
        last_error = exc

    raise AssertionError(
        "Offline daemon DB did not become ready within "
        f"{timeout_s}s. db_path={db_path} exists={db_path.exists()} "
        f"recordings_on_disk={sorted(list_on_disk())} "
        f"tables={sorted(existing_tables)} last_error={last_error!r}"
    )


def wait_for_all_traces_written(
    timeout_s: float = 120.0,
    *,
    results: list,
    observed: ObservedTraceWrites | None = None,
) -> None:
    """Block until every trace for every recording in *results* has been written.

    Recordings are correlated by the daemon-assigned INTEGER
    ``recording_index`` — the on-disk directory name and the traces join key,
    since the cloud ``recording_id`` is nullable / minted async. The
    recordings root directory is the source of truth for which keys to check —
    this catches recordings the daemon started that the client-side results may
    not reflect (e.g. an ``already_started`` race on reconnect).

    Blocks until all of the following are true for every recording in scope:

    - A matching row exists in the DB with ``stopped_at`` set.
    - Every recording has at least one trace row.
    - Every trace row has ``write_status == 'written'``.

    Args:
        timeout_s: Maximum seconds to wait before raising.
        results: List of :class:`~test_case.context_spec.ContextResult` objects
            whose recording keys scope the check.
        observed: Writes latched by :func:`latching_trace_write_observer`; a
            latched recording is dropped from the poll so this survives a reap.

    Raises:
        AssertionError: If the condition is not met within ``timeout_s``.
    """
    min_poll_interval_s = 0.05
    max_poll_interval_s = 1.0

    correlation_column = COLUMN_RECORDING_INDEX
    raw_keys = [key for result in results for key in result.recording_indexes]
    expected_keys = normalize_recording_indexes(raw_keys)
    list_keys_on_disk = list_recording_indexes_on_disk

    deadline = time.monotonic() + timeout_s
    poll_interval_s = min_poll_interval_s
    last_state: tuple[int, int, int, int, int] | None = None

    def _sleep_for_next_poll(*, progress_made: bool) -> None:
        nonlocal poll_interval_s
        now = time.monotonic()
        if now >= deadline:
            return

        if progress_made:
            poll_interval_s = min_poll_interval_s
            return

        sleep_s = min(poll_interval_s, max(0.0, deadline - now))
        if sleep_s > 0:
            time.sleep(sleep_s)
        poll_interval_s = min(max_poll_interval_s, poll_interval_s * 2)

    wait_for_offline_db_ready(
        timeout_s=max(0.0, deadline - time.monotonic()),
        expected_recording_keys=expected_keys,
    )
    while time.monotonic() < deadline:
        all_keys = expected_keys or list_keys_on_disk()
        if not all_keys:
            _sleep_for_next_poll(progress_made=False)
            continue

        # Latched keys are dropped here: reaped rows can never satisfy a poll.
        recording_keys = all_keys - (
            observed.written_keys() if observed is not None else set()
        )
        if not recording_keys:
            return

        try:
            recordings = {
                row[correlation_column]: row
                for row in fetch_all_rows(RECORDINGS_TABLE)
                if row[correlation_column] in recording_keys
            }
            traces = [
                trace
                for trace in fetch_all_rows(TRACES_TABLE)
                if trace[correlation_column] in recording_keys
            ]
        except sqlite3.OperationalError:
            _sleep_for_next_poll(progress_made=False)
            continue

        traces_by_recording: dict[Any, list[dict[str, Any]]] = {}
        for trace in traces:
            traces_by_recording.setdefault(trace[correlation_column], []).append(trace)

        stopped_count = sum(
            1 for row in recordings.values() if row[COLUMN_STOPPED_AT] is not None
        )
        written_count = sum(
            1 for trace in traces if trace[COLUMN_WRITE_STATUS] == TRACE_WRITE_WRITTEN
        )
        current_state = (
            len(recording_keys),
            len(recordings),
            stopped_count,
            len(traces),
            written_count,
        )
        progress_made = current_state != last_state
        last_state = current_state

        if len(recordings) < len(recording_keys):
            _sleep_for_next_poll(progress_made=progress_made)
            continue

        if stopped_count < len(recordings):
            _sleep_for_next_poll(progress_made=progress_made)
            continue

        # Intentionally weakened to "every recording has >= 1 trace row": the
        # Rust schema dropped the `trace_count` column, so we can no longer
        # assert an exact per-recording trace count here.
        all_have_traces = all(
            len(traces_by_recording.get(recording_key, [])) > 0
            for recording_key in recording_keys
        )
        if not all_have_traces:
            _sleep_for_next_poll(progress_made=progress_made)
            continue

        if written_count == len(traces):
            return
        _sleep_for_next_poll(progress_made=progress_made)

    latched_keys = observed.written_keys() if observed is not None else set()
    recording_keys = (expected_keys or list_keys_on_disk()) - latched_keys
    try:
        recordings = fetch_all_rows(RECORDINGS_TABLE)
        traces = fetch_all_rows(TRACES_TABLE)
    except sqlite3.OperationalError as exc:
        raise AssertionError(
            f"Daemon DB was still not queryable after waiting {timeout_s}s: {exc}"
        ) from exc
    unfinished = [
        {
            correlation_column: t[correlation_column],
            **{column: t.get(column) for column in TRACE_WRITE_DETAIL_COLUMNS},
        }
        for t in traces
        if t[correlation_column] in recording_keys
        and t[COLUMN_WRITE_STATUS] != TRACE_WRITE_WRITTEN
    ]
    missing_in_db = sorted(
        recording_keys - {row[correlation_column] for row in recordings}
    )
    not_stopped = sorted(
        row[correlation_column]
        for row in recordings
        if row[correlation_column] in recording_keys and row[COLUMN_STOPPED_AT] is None
    )
    recordings_without_traces = sorted(
        recording_key
        for recording_key in recording_keys
        if not any(trace[correlation_column] == recording_key for trace in traces)
    )
    duplicate_keys = sorted({key for key in raw_keys if raw_keys.count(key) > 1})
    raise AssertionError(
        f"Daemon did not finish writing all traces within {timeout_s}s.\n"
        f"  Latched as written during the run (not awaited):"
        f" {len(latched_keys)}\n"
        f"  Still awaited: {sorted(recording_keys)}\n"
        f"  Duplicate recording keys across contexts: {duplicate_keys}\n"
        f"  Recording keys on disk with no DB row: {missing_in_db}\n"
        f"  Recordings not yet stopped (stopped_at is NULL): {not_stopped}\n"
        f"  Recordings with no trace rows: {recordings_without_traces}\n"
        f"  Traces still in non-written state ({len(unfinished)}):\n"
        + "\n".join(f"    {t}" for t in unfinished)
    )


def assert_recording_db_statuses(
    recording_index: int,
    *,
    check_cloud_statuses: bool = False,
) -> None:
    """Assert that all DB trace statuses for a recording are in terminal states.

    The shared core checks that every trace has ``write_status == 'written'``.
    When ``check_cloud_statuses=True`` the function additionally asserts that
    every trace has ``registration_status == 'registered'`` and
    ``upload_status == 'uploaded'``, which are only reachable after a full
    online upload cycle.

    Args:
        recording_index: The local ``recording_index`` to inspect.
        check_cloud_statuses: When ``True``, also assert registration and
            upload statuses in addition to write status.  Pass this for cloud
            (online) test cases only.

    Raises:
        AssertionError: When any trace has an unexpected status value.
    """
    try:
        traces = fetch_all_traces(
            recording_index,
            columns=[
                COLUMN_TRACE_ID,
                COLUMN_WRITE_STATUS,
                COLUMN_REGISTRATION_STATUS,
                COLUMN_UPLOAD_STATUS,
            ],
        )
    except sqlite3.OperationalError as exc:
        raise AssertionError(
            f"Cannot query traces for recording_index {recording_index}: {exc}"
        ) from exc

    assert traces, f"No trace rows found in DB for recording_index {recording_index}"

    non_written = [
        {
            COLUMN_TRACE_ID: t[COLUMN_TRACE_ID],
            COLUMN_WRITE_STATUS: t[COLUMN_WRITE_STATUS],
        }
        for t in traces
        if t.get(COLUMN_WRITE_STATUS) != TRACE_WRITE_WRITTEN
    ]
    assert not non_written, (
        f"Recording {recording_index}: traces not in 'written' state "
        f"({len(non_written)}/{len(traces)}):\n"
        + "\n".join(f"  {t}" for t in non_written)
    )

    if not check_cloud_statuses:
        return

    non_registered = [
        {
            COLUMN_TRACE_ID: t[COLUMN_TRACE_ID],
            COLUMN_REGISTRATION_STATUS: t[COLUMN_REGISTRATION_STATUS],
        }
        for t in traces
        if t.get(COLUMN_REGISTRATION_STATUS) != TRACE_REGISTRATION_REGISTERED
    ]
    assert not non_registered, (
        f"Recording {recording_index}: traces not in 'registered' state "
        f"({len(non_registered)}/{len(traces)}):\n"
        + "\n".join(f"  {t}" for t in non_registered)
    )

    non_uploaded = [
        {
            COLUMN_TRACE_ID: t[COLUMN_TRACE_ID],
            COLUMN_UPLOAD_STATUS: t[COLUMN_UPLOAD_STATUS],
        }
        for t in traces
        if t.get(COLUMN_UPLOAD_STATUS) != TRACE_UPLOAD_UPLOADED
    ]
    assert not non_uploaded, (
        f"Recording {recording_index}: traces not in 'uploaded' state "
        f"({len(non_uploaded)}/{len(traces)}):\n"
        + "\n".join(f"  {t}" for t in non_uploaded)
    )


class ObservedRecordingUploads:
    """Terminal upload states latched while the daemon still held the rows."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._completed: set[int | str] = set()
        self._cloud_ids: dict[int | str, str] = {}

    def record_complete(self, recording_key: int | str) -> None:
        """Latch ``recording_key`` as having reached upload completion."""
        with self._lock:
            self._completed.add(recording_key)

    def record_cloud_id(self, recording_key: int | str, cloud_id: str) -> None:
        """Latch the cloud ``recording_id`` seen for ``recording_key``."""
        with self._lock:
            self._cloud_ids[recording_key] = cloud_id

    def is_complete(self, recording_key: int | str) -> bool:
        """Return ``True`` when upload completion was observed for this key."""
        with self._lock:
            return recording_key in self._completed

    def get_cloud_id(self, recording_key: int | str) -> str | None:
        """Return the cloud ``recording_id`` observed for this key, if any."""
        with self._lock:
            return self._cloud_ids.get(recording_key)

    def wait_for_all_complete(
        self,
        recording_keys: Iterable[int | str],
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.05,
    ) -> None:
        """Block until every key in *recording_keys* has latched as complete."""
        deadline = time.monotonic() + timeout_s
        pending = set(recording_keys)
        while True:
            with self._lock:
                pending -= self._completed
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise AssertionError(
                    "Upload completion not observed for recording_index(es) "
                    f"{sorted(pending, key=str)} within {timeout_s}s"
                )
            time.sleep(poll_interval_s)


@contextmanager
def latching_upload_observer(
    poll_interval_s: float = 0.5,
) -> Generator[ObservedRecordingUploads]:
    """Latch each recording's terminal upload state as it happens.

    Samples live, since a reclaimed recording's rows are gone by the time
    verification would otherwise check them.

    Args:
        poll_interval_s: A recording whose uploaded-to-reaped window is
            shorter than one tick is missed.

    Yields:
        The :class:`ObservedRecordingUploads` being populated.
    """
    observed = ObservedRecordingUploads()
    stop_observing = threading.Event()
    correlation_column = COLUMN_RECORDING_INDEX

    def _observe() -> None:
        while not stop_observing.is_set():
            try:
                recording_rows = fetch_all_rows(RECORDINGS_TABLE)
                for row in recording_rows:
                    recording_key = row[correlation_column]
                    cloud_id = row.get(COLUMN_RECORDING_ID)
                    if cloud_id:
                        observed.record_cloud_id(recording_key, str(cloud_id))
                    if observed.is_complete(recording_key):
                        continue
                    if _is_online_upload_complete(
                        fetch_recording_online_verification_stats(recording_key)
                    ):
                        observed.record_complete(recording_key)
            except sqlite3.OperationalError:
                # Daemon has not created the DB file or schema yet; retry.
                pass
            stop_observing.wait(poll_interval_s)

    thread = threading.Thread(
        target=_observe, name="upload-completion-observer", daemon=True
    )
    thread.start()
    try:
        yield observed
    finally:
        stop_observing.set()
        thread.join(timeout=5.0)


class ObservedTraceWrites:
    """Recordings latched as finished writing while the daemon still held them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._written: set[int] = set()

    def record_written(self, recording_key: int) -> None:
        """Latch ``recording_key`` as having finished writing every trace."""
        with self._lock:
            self._written.add(recording_key)

    def is_written(self, recording_key: int) -> bool:
        """Return ``True`` when this key was observed with all traces written."""
        with self._lock:
            return recording_key in self._written

    def written_keys(self) -> set[int]:
        """Return a snapshot of every key latched so far."""
        with self._lock:
            return set(self._written)


def _recording_traces_all_written(
    recording_row: dict[str, Any] | None,
    trace_rows: list[dict[str, Any]],
) -> bool:
    """Whether one recording has finished writing, per the daemon's own rows.

    The three conditions :func:`wait_for_all_traces_written` blocks on, applied
    to a single recording so the observer thread and the post-run wait cannot
    drift apart on what "written" means.
    """
    if recording_row is None or recording_row[COLUMN_STOPPED_AT] is None:
        return False
    if not trace_rows:
        return False
    return all(
        trace[COLUMN_WRITE_STATUS] == TRACE_WRITE_WRITTEN for trace in trace_rows
    )


def _recording_trace_set_is_final(
    recording_row: dict[str, Any],
    trace_rows: list[dict[str, Any]],
) -> bool:
    """Whether the daemon has certified this recording's trace set as complete.

    ``expected_trace_count`` is the daemon's own settling point: the progress
    reporter sets it only once every trace is terminal, and the reaper won't
    reclaim until it matches the trace row count — so it always lands before
    the reap it guards against.
    """
    expected = recording_row.get(COLUMN_EXPECTED_TRACE_COUNT)
    return isinstance(expected, int) and expected == len(trace_rows)


@contextmanager
def latching_trace_write_observer(
    poll_interval_s: float = 0.5,
) -> Generator[ObservedTraceWrites]:
    """Latch each recording's finished-writing state while its rows still exist.

    The reaper drops a reclaimed recording's ``recordings`` and ``traces``
    rows in one transaction, so "wrote everything and was reclaimed" and
    "never wrote anything" are the same observation afterwards — only live
    sampling can tell them apart.

    Args:
        poll_interval_s: Seconds between sweeps of the recordings and traces
            tables.

    Yields:
        The :class:`ObservedTraceWrites` being populated.
    """
    observed = ObservedTraceWrites()
    stop_observing = threading.Event()
    correlation_column = COLUMN_RECORDING_INDEX

    def _observe() -> None:
        while not stop_observing.is_set():
            try:
                recordings = {
                    row[correlation_column]: row
                    for row in fetch_all_rows(RECORDINGS_TABLE)
                }
                traces_by_recording: dict[Any, list[dict[str, Any]]] = {}
                for trace in fetch_all_rows(TRACES_TABLE):
                    traces_by_recording.setdefault(
                        trace[correlation_column], []
                    ).append(trace)
                for recording_key, row in recordings.items():
                    if observed.is_written(recording_key):
                        continue
                    trace_rows = traces_by_recording.get(recording_key, [])
                    if _recording_traces_all_written(
                        row, trace_rows
                    ) and _recording_trace_set_is_final(row, trace_rows):
                        observed.record_written(recording_key)
            except sqlite3.OperationalError:
                # Daemon has not created the DB file or schema yet; retry.
                pass
            stop_observing.wait(poll_interval_s)

    thread = threading.Thread(target=_observe, name="trace-write-observer", daemon=True)
    thread.start()
    try:
        yield observed
    finally:
        stop_observing.set()
        thread.join(timeout=5.0)


def wait_for_upload_complete_in_db(
    recording_key: int | str,
    timeout_s: float = 90.0,
) -> None:
    """Block until all known traces for a recording are uploaded per the daemon DB.

    Polls :func:`fetch_recording_online_verification_stats` and returns once
    the daemon's local SQLite state shows upload complete. This helper adapts
    to slow but advancing uploads:

    - Poll interval uses exponential backoff while no progress is observed.
    - Poll interval resets immediately when progress is observed.
    - Timeout is exponentially extended on progress, up to a capped multiplier.

    Completion is defined as DB-local state only — either every trace row has
    ``upload_status == 'uploaded'``, or ``progress_reported == 'reported'``
    (traces already deleted by daemon after acknowledgement). This does NOT
    verify that data is present in the cloud.

    Args:
        recording_key: The ``recording_index`` correlation key to wait on.
        timeout_s: Base no-progress timeout in seconds.

    Raises:
        pytest failure: If upload completion is not observed before timeout.
    """
    min_poll_interval_s = 0.1
    max_poll_interval_s = 2.0
    max_timeout_backoff_factor = 8.0

    poll_interval_s = min_poll_interval_s
    progress_timeout_s = timeout_s
    deadline = time.monotonic() + progress_timeout_s
    last_state: tuple[int | str | None, ...] | None = None

    while time.monotonic() < deadline:
        stats = fetch_recording_online_verification_stats(recording_key)
        if _is_online_upload_complete(stats):
            return

        current_state: tuple[int | str | None, ...] = (
            stats[STAT_EXPECTED_TRACE_COUNT],
            stats[STAT_TOTAL_TRACES],
            stats[STAT_NON_PENDING_REGISTRATION_TRACES],
            stats[STAT_REGISTERED_TRACES],
            stats[STAT_UPLOAD_PROGRESS_TRACES],
            stats[STAT_UPLOADED_TRACES],
            stats[STAT_PROGRESS_REPORTED],
        )

        progress_made = last_state is not None and current_state != last_state
        last_state = current_state

        if progress_made:
            progress_timeout_s = min(
                timeout_s * max_timeout_backoff_factor,
                progress_timeout_s * 2,
            )
            deadline = time.monotonic() + progress_timeout_s
            poll_interval_s = min_poll_interval_s
            continue

        now = time.monotonic()
        sleep_s = min(poll_interval_s, max(0.0, deadline - now))
        if sleep_s > 0:
            time.sleep(sleep_s)
        poll_interval_s = min(max_poll_interval_s, poll_interval_s * 2)

    stats = fetch_recording_online_verification_stats(recording_key)
    trace_upload_stats = fetch_recording_trace_upload_stats(recording_key)
    pytest.fail(
        "Online upload did not complete for recording "
        f"{recording_key!r} within {progress_timeout_s:.1f}s of last progress; "
        f"stats={stats}; trace_upload_stats={trace_upload_stats}"
    )


def _optional_int(
    row: dict[str, Any] | None,
    key: str,
) -> int | None:
    """Return ``row[key]`` coerced to ``int`` when present."""
    if row is None or row.get(key) is None:
        return None
    return int(row[key])


def _optional_str(
    row: dict[str, Any] | None,
    key: str,
) -> str | None:
    """Return ``row[key]`` coerced to ``str`` when present."""
    if row is None or row.get(key) is None:
        return None
    return str(row[key])


def _is_online_upload_complete(stats: dict[str, int | str | None]) -> bool:
    """Return ``True`` once all DB traces are in the uploaded state.

    Two terminal states are recognised:

    1. Traces still present: ``total_traces > 0`` and every trace has
       ``upload_status == 'uploaded'``.
    2. Traces already deleted: the daemon deletes trace rows after the progress
       report is acknowledged by the backend, so ``total_traces == 0`` combined
       with ``progress_reported == 'reported'`` is an equally valid completion
       signal.
    """
    progress_reported = stats[STAT_PROGRESS_REPORTED]
    if progress_reported == RECORDING_PROGRESS_REPORTED:
        return True

    total_traces = stats[STAT_TOTAL_TRACES]
    uploaded_traces = stats[STAT_UPLOADED_TRACES]
    return (
        isinstance(total_traces, int)
        and total_traces > 0
        and isinstance(uploaded_traces, int)
        and uploaded_traces == total_traces
    )


def fetch_robot_row(robot_index: int) -> dict[str, Any] | None:
    """Return the daemon's ``robots`` row for ``robot_index``, if any."""
    return _TEST_STORE.fetch_row_by_index(ROBOTS_TABLE, COLUMN_ROBOT_INDEX, robot_index)


def fetch_dataset_row(dataset_index: int) -> dict[str, Any] | None:
    """Return the daemon's ``datasets`` row for ``dataset_index``, if any."""
    return _TEST_STORE.fetch_row_by_index(
        DATASETS_TABLE, COLUMN_DATASET_INDEX, dataset_index
    )


def assert_recordings_wait_on_unconfirmed_rows(results: list[ContextResult]) -> None:
    """Assert offline recordings point at robot and dataset rows not yet confirmed.

    Each process labels its data with its robot row, so a recording's source
    key is the row's index; the rows hold the names the daemon registers them
    by once online, with no server ids yet.

    Raises:
        AssertionError: If a row is missing, already confirmed, or misnamed.
    """
    for result in results:
        rows_by_index = {
            row[COLUMN_RECORDING_INDEX]: row
            for row in fetch_recordings_for_source(result.source[0], result.source[1])
        }
        for recording_index in result.recording_indexes:
            row = rows_by_index.get(recording_index)
            assert row is not None, (
                f"Offline recording_index {recording_index} for source "
                f"{result.source} has no recordings row"
            )
            assert row[COLUMN_ROBOT_INDEX] == result.source[0], row
            robot = fetch_robot_row(row[COLUMN_ROBOT_INDEX])
            dataset = fetch_dataset_row(row[COLUMN_DATASET_INDEX])
            assert robot is not None and dataset is not None, row
            assert (robot["name"], robot["status"], robot["cloud_robot_id"]) == (
                result.robot_name,
                ROW_PENDING,
                None,
            ), robot
            assert (
                dataset["name"],
                dataset["status"],
                dataset["cloud_dataset_id"],
            ) == (result.dataset_name, ROW_PENDING, None), dataset
