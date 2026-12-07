"""Dataset management with lazy-loading generator."""

import logging
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterator
from typing import Final, Literal, Optional, Union

import requests
from neuracore_types import CrossEmbodimentUnion
from neuracore_types import Dataset as DatasetModel
from neuracore_types import DatasetUpdateRequest, DataType, EmbodimentDescription
from neuracore_types import Recording as RecordingModel
from neuracore_types import (
    SynchronizationDetails,
    SynchronizationProgress,
    SynchronizeDatasetRequest,
)
from neuracore_types import SynchronizedDataset as SynchronizedDatasetModel
from tqdm import tqdm

from neuracore.core.config.get_current_org import get_current_org, get_registry_org
from neuracore.core.daemon_rows import wait_by_default, wait_for_dataset_id
from neuracore.core.data.prefetch import DEFAULT_CONCURRENT_PREFETCH_REQUESTS
from neuracore.core.data.recording import Recording
from neuracore.core.data.synced_dataset import SynchronizedDataset
from neuracore.data_daemon import bridge

from ..auth import Auth, get_auth
from ..const import API_URL, DEFAULT_RECORDING_CACHE_DIR
from ..exceptions import AuthenticationError, DatasetError
from ..organizations import list_my_orgs
from ..utils.http_errors import extract_error_detail
from ..utils.http_session import thread_local_session

# Cursor pagination is inherently sequential (each page needs the previous
# page's cursor), so a larger page size would mean fewer serial round-trips
# The backend clamps `limit` to MAX_PAGE_SIZE (30) in the backend.
PAGE_SIZE = 30
# The backend validates `direction` against a case-sensitive enum, so this
# exact casing is the wire contract; lowercase yields HTTP 422. Kept private
# rather than imported so the SDK's neuracore_types floor stays unchanged.
_BACKWARD_DIRECTION: Final = "BACKWARD"
SYNC_PROGRESS_POLL_INTERVAL_S = 5.0

logger = logging.getLogger(__name__)


class Dataset:
    """Class representing a dataset in Neuracore."""

    deleted = False
    _id: str | None
    _dataset_index: int | None

    def __init__(
        self,
        id: str | None,
        org_id: str,
        name: str,
        size_bytes: int,
        tags: list[str],
        data_types: list[DataType],
        is_shared: bool,
        description: str | None = None,
        recordings: list[dict] | list[Recording] | None = None,
        dataset_index: int | None = None,
    ):
        """Initialize a Dataset instance.

        Args:
            id: Unique identifier for the dataset.
            org_id: Organization ID of the user not for the org owner of the dataset
            name: Human-readable name for the dataset.
            size_bytes: Total size of the dataset in bytes.
            tags: List of tags associated with the dataset.
            data_types: List of data types present in the dataset.
            is_shared: Whether the dataset is shared.
            description: Description of the dataset.
            recordings: List of recording dictionaries.
            If not provided, the dataset will be fetched from the Neuracore API.
            dataset_index: The data daemon's row for the dataset, when it was
                selected through the daemon. ``id`` is then ``None`` until the
                server confirms it, and is fetched when first needed.

        Attributes:
            cache_dir: Directory path for caching dataset recordings.
            _recordings_cache: Internal list of cached recordings.
            _num_recordings: Number of recordings in the dataset,
            or None if not fetched from the Neuracore API.
            _start_after: Internal dictionary for tracking
            the start of the next page of recordings.
        """
        self._dataset_index = dataset_index
        self.id = id
        self.org_id = org_id
        self.name = name
        self.size_bytes = size_bytes
        self.tags = tags
        self.is_shared = is_shared
        self.description = description
        self.data_types = data_types or []
        self.cache_dir = DEFAULT_RECORDING_CACHE_DIR
        self._recordings_cache: list[Recording] = (
            [
                self._wrap_raw_recording(r) if isinstance(r, dict) else r
                for r in recordings
            ]
            if recordings
            else []
        )
        self._num_recordings: int | None = len(recordings) if recordings else None
        self._seen_recording_ids: set[str] = {r.id for r in self._recordings_cache}
        self._start_after: dict | None = None
        # Protects concurrent page fetches: _start_after and _recordings_cache are
        # shared mutable state, and SynchronizedDataset prefetches recordings
        # from multiple threads.
        self._page_lock = threading.Lock()
        self._robot_ids: list[str] | None = None
        self._robot_names: dict[str, str] | None = None

    @property
    def id(self) -> str:
        """The server's id for the dataset.

        A dataset selected through the data daemon gets it once the server
        confirms it; reading it before then waits for that, as ``wait=True``
        does.

        Raises:
            ServerUnreachableError: If the last login could not reach the
                server and the id is not known yet.
            DatasetError: If the server refused the dataset, or did not confirm
                it in time.
        """
        if self._id is None and self._dataset_index is not None:
            self._id = wait_for_dataset_id(self._dataset_index, self.name)
            # The details the server holds, now that it can be asked.
            self._refresh_dataset_metadata()
        if self._id is None:
            raise DatasetError(f"Dataset '{self.name}' has no id.")
        return self._id

    @id.setter
    def id(self, value: str | None) -> None:
        self._id = value

    @property
    def dataset_index(self) -> int | None:
        """The data daemon's row for the dataset, if it was selected through it."""
        return self._dataset_index

    @dataset_index.setter
    def dataset_index(self, value: int) -> None:
        self._dataset_index = value

    def __getstate__(self) -> dict:
        """Return picklable state, dropping the unpicklable page lock.

        A threading.Lock cannot be pickled or deep-copied, and a copy or
        child process must get its own lock anyway. train.py deep-copies the
        dataset for batch-size validation/autotuning and spawn subprocesses
        pickle it, so the lock is excluded here and recreated in
        __setstate__.
        """
        with self._page_lock:
            state = self.__dict__.copy()
            state["_recordings_cache"] = list(self._recordings_cache)
            state["_seen_recording_ids"] = set(self._seen_recording_ids)
        state["_page_lock"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore state and create a fresh page lock for this instance."""
        self.__dict__.update(state)
        self._page_lock = threading.Lock()

    def _wrap_raw_recording(self, raw_recording: dict) -> Recording:
        """Wrap a raw recording dict into a Recording object.

        Args:
            raw_recording: A dict containing the raw recording data

        Returns:
            A Recording object
        """
        recording_model = RecordingModel.model_validate(raw_recording)
        return Recording(
            dataset=self,
            recording_id=recording_model.id,
            total_bytes=recording_model.total_bytes,
            robot_id=recording_model.robot_id,
            instance=recording_model.instance,
            start_time=recording_model.start_time,
            end_time=recording_model.end_time,
            metadata=recording_model.metadata,
            data_types=recording_model.data_types,
            encoding=recording_model.encoding,
            sensor_manifest=recording_model.sensor_manifest,
            deleted=recording_model.deleted,
            start_timestamp_us=recording_model.start_timestamp_us,
            end_timestamp_us=recording_model.end_timestamp_us,
        )

    def _initialize_num_recordings(self) -> None:
        """Fetch total number of recordings without loading them."""
        try:
            session = thread_local_session()
            response = session.post(
                f"{API_URL}/org/{self.org_id}/recording/by-dataset/{self.id}",
                headers=get_auth().get_headers(),
                params={"limit": 1, "is_shared": self.is_shared},
                json=None,
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()
            self._num_recordings = data.get("total", 0)
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to fetch recording count for Dataset {self.id}: {e}")
            self._num_recordings = 0

    def _request_recordings_page(
        self,
        cursor: dict | None,
        *,
        direction: Literal["BACKWARD"] | None = None,
    ) -> dict:
        """POST a single recordings page request and return the decoded body.

        Shared by forward and backward loading; only backward adds `direction`.

        Args:
            cursor: Raw recording dict to continue from, or None for the
                first page in this direction. Sent as the whole request body,
                which the backend binds as a single unwrapped cursor.
            direction: `BACKWARD` to start from the oldest recording and page
                toward newer ones. Omitted starts from the newest recording
                and pages toward older ones — the backend defaults an absent
                direction to FORWARD.

        Returns:
            The decoded JSON response body.
        """
        params: dict[str, int | bool | str] = {
            "limit": PAGE_SIZE,
            "is_shared": self.is_shared,
        }
        if direction is not None:
            params["direction"] = direction

        session = thread_local_session()
        response = session.post(
            f"{API_URL}/org/{self.org_id}/recording/by-dataset/{self.id}",
            headers=get_auth().get_headers(),
            params=params,
            json=cursor,
        )
        response.raise_for_status()
        return response.json()

    def _check_page_progress(
        self,
        *,
        batch: list[dict],
        sent_cursor: dict | None,
        next_cursor: dict,
        already_seen_ids: set[str],
    ) -> None:
        """Raise if a fetched page repeats recordings or its cursor stalled.

        Args:
            batch: Raw recording dicts from the page just fetched.
            sent_cursor: The cursor sent with this request, or None for the
                first page in this direction.
            next_cursor: The raw recording that would become the next cursor.
            already_seen_ids: Recording IDs already loaded before this page.

        Raises:
            DatasetError: If the page duplicates known recordings or the
                cursor failed to advance.
        """
        batch_ids = [item["id"] for item in batch]
        if len(set(batch_ids)) != len(batch_ids):
            raise DatasetError(
                f"Dataset {self.id} pagination returned a page containing "
                "duplicate recording IDs."
            )
        if not already_seen_ids.isdisjoint(batch_ids):
            raise DatasetError(
                f"Dataset {self.id} pagination stalled: the server returned "
                "recordings that were already loaded."
            )
        if sent_cursor is not None and next_cursor.get("id") == sent_cursor.get("id"):
            raise DatasetError(
                f"Dataset {self.id} pagination stalled: the cursor did not "
                "advance between requests."
            )

    def _fetch_next_page(self, required_len: int | None = None) -> list[Recording]:
        """Fetch the next page of recordings and append to cache (lazy).

        Thread-safe: concurrent callers are serialized so each page is
        fetched exactly once. A caller that waited on the lock re-checks the
        cache size and may find its data already fetched by another thread.

        Args:
            required_len: If given, the caller only needs the cache to reach
                this length. A caller that waited on the lock and finds the
                cache already long enough returns immediately instead of
                firing a redundant page fetch (avoids a thundering-herd of
                over-fetches when many threads block on the lock at once).
        """
        with self._page_lock:
            # Another thread may have loaded what we need while we waited.
            if required_len is not None and len(self._recordings_cache) >= required_len:
                return []

            if (
                self._num_recordings is not None
                and len(self._recordings_cache) >= self._num_recordings
            ):
                return []

            sent_cursor = self._start_after or None
            data = self._request_recordings_page(sent_cursor)

            batch = data.get("data", [])
            if not batch:
                return []

            next_cursor = batch[-1]
            self._check_page_progress(
                batch=batch,
                sent_cursor=sent_cursor,
                next_cursor=next_cursor,
                already_seen_ids=self._seen_recording_ids,
            )

            self._start_after = next_cursor
            self._num_recordings = data.get("total", self._num_recordings)

            wrapped = [self._wrap_raw_recording(r) for r in batch]
            self._recordings_cache.extend(wrapped)
            self._seen_recording_ids.update(r.id for r in wrapped)
            return wrapped

    def _find_recordings_by_name(
        self, recording_name: str, limit: int = 2
    ) -> list[Recording]:
        """Return recordings whose name exactly matches."""
        session = thread_local_session()
        query_params: dict[str, str | int] = {
            "limit": limit,
            "is_shared": self.is_shared,
            "recording_name": recording_name,
        }
        response = session.post(
            f"{API_URL}/org/{self.org_id}/recording/by-dataset/{self.id}",
            headers=get_auth().get_headers(),
            params=query_params,
            json=None,
        )
        response.raise_for_status()
        return [
            self._wrap_raw_recording(raw) for raw in response.json().get("data", [])
        ]

    def _recordings_generator(self) -> Generator[Recording, None, None]:
        """A generator yielding Recordings for this dataset.

        This generator handles four cases:
        1. All recordings are pre-loaded into the cache.
        2. Not all recordings are in the cache and no pagination state.
        3. Partially fetched with pagination state.
        4. Fetch remaining recordings from API.

        In case 1, the generator yields all recordings from the cache.
        In case 2, the generator resets the cache and fetches recordings from start.
        In case 3, the generator yields the remaining recordings from the
            cache and then fetches the next page of recordings.
        In case 4, the generator fetches the next page of recordings
            from API and yields them.
        The generator stops when all recordings have been yielded or an error occurs.

        Returns:
            A generator yielding Recording objects.
        """
        if self._num_recordings is None:
            self._initialize_num_recordings()

        assert self._num_recordings is not None

        # Case 0: Explicitly known to have zero recordings
        if self._num_recordings == 0:
            return

        if self._recordings_cache:

            # Case 1: All recordings pre-loaded, yield from cache only
            if len(self._recordings_cache) >= self._num_recordings:
                yield from self._recordings_cache
                return

            # Case 2: Not all recordings in cache and no pagination state
            if self._start_after is None:
                # Reset unreliable cache ready for fetching from API
                self._recordings_cache = []

            # Case 3: Partially fetched with pagination state
            else:
                yield from self._recordings_cache

        # Case 4: Fetch remaining recordings from API (from beginning or next page)
        while True:
            recordings = self._fetch_next_page()
            if not recordings:
                return
            yield from recordings

    def _reversed_recordings_generator(self) -> Generator[Recording, None, None]:
        """Yield recordings oldest-to-newest by walking the backend backward.

        Cursor and seen-ID state stay local to this call, so it never touches
        `_recordings_cache`/`_start_after` and can run interleaved with
        forward traversal. Each backend page is newest-to-oldest, so pages
        are reversed before yielding.
        """
        total = len(self)
        if total == 0:
            return

        cursor: dict | None = None
        seen_ids: set[str] = set()
        loaded = 0
        while loaded < total:
            data = self._request_recordings_page(cursor, direction=_BACKWARD_DIRECTION)
            batch = data.get("data", [])
            if not batch:
                return

            next_cursor = batch[0]
            self._check_page_progress(
                batch=batch,
                sent_cursor=cursor,
                next_cursor=next_cursor,
                already_seen_ids=seen_ids,
            )

            seen_ids.update(item["id"] for item in batch)
            cursor = next_cursor
            loaded += len(batch)

            for raw in reversed(batch):
                yield self._wrap_raw_recording(raw)

    @staticmethod
    def get_by_id(id: str, non_exist_ok: bool = False) -> Optional["Dataset"]:
        """Retrieve an existing dataset by ID.

        Args:
            id: Unique identifier of the dataset to retrieve.
            non_exist_ok: If True, returns None when dataset is not found
                instead of raising an exception.

        Returns:
            The Dataset instance if found, or None if non_exist_ok is True
            and the dataset doesn't exist.

        Raises:
            DatasetError: If the dataset is not found and non_exist_ok is False.
        """
        auth: Auth = get_auth()
        org_id = get_current_org()
        session = thread_local_session()
        req = session.get(
            f"{API_URL}/org/{org_id}/datasets/{id}",
            headers=auth.get_headers(),
        )
        if req.status_code != 200:
            if non_exist_ok:
                return None
            raise DatasetError(f"Dataset with ID '{id}' not found.")
        dataset_model = DatasetModel.model_validate(req.json())

        return Dataset(
            id=dataset_model.id,
            org_id=org_id,
            name=dataset_model.name,
            size_bytes=dataset_model.size_bytes,
            tags=dataset_model.tags,
            is_shared=dataset_model.is_shared,
            description=dataset_model.description,
            data_types=list(dataset_model.all_data_types.keys()),
        )

    @staticmethod
    def get_by_name(name: str, non_exist_ok: bool = False) -> Optional["Dataset"]:
        """Retrieve an existing dataset by name.

        Args:
            name: Name of the dataset to retrieve.
            non_exist_ok: If True, returns None when dataset is not found
                or when connection fails, instead of raising an exception.

        Returns:
            The Dataset instance if found, or None if non_exist_ok is True
            and the dataset doesn't exist or connection failed.

        Raises:
            DatasetError: If the dataset is not found and non_exist_ok is False,
                or if connection fails and non_exist_ok is False.
        """
        auth: Auth = get_auth()
        org_id = get_current_org()
        try:
            session = thread_local_session()
            response = session.get(
                f"{API_URL}/org/{org_id}/datasets/search/by-name",
                params={"name": name},
                headers=auth.get_headers(),
            )
            if response.status_code != 200:
                if non_exist_ok:
                    return None
                org_name = next(
                    (org.name for org in list_my_orgs() if org.id == org_id),
                    "the current organization",
                )
                raise DatasetError(f"Dataset '{name}' not found in {org_name}.")
            dataset_model = DatasetModel.model_validate(response.json())
            return Dataset(
                id=dataset_model.id,
                org_id=org_id,
                name=dataset_model.name,
                size_bytes=dataset_model.size_bytes,
                tags=dataset_model.tags,
                is_shared=dataset_model.is_shared,
                description=dataset_model.description,
                data_types=list(dataset_model.all_data_types.keys()),
            )
        except requests.exceptions.ConnectionError:
            if non_exist_ok:
                return None
            raise DatasetError("Failed to connect to server to retrieve dataset.")

    @staticmethod
    def create(
        name: str,
        description: str | None = None,
        tags: list[str] | None = None,
        shared: bool = False,
    ) -> "Dataset":
        """Create a new dataset or return an existing one in the same namespace.

        Creates a new dataset with the specified parameters. If a dataset
        with the same name already exists in the same namespace (private or
        shared), returns the existing dataset instead of creating a duplicate.
        If a dataset exists in the other namespace, a new dataset is created.

        Args:
            name: Unique name for the dataset.
            description: Optional description of the dataset contents and purpose.
            tags: Optional list of tags for organizing and searching datasets.
            shared: Whether the dataset should be shared/open-source.
                Note that setting shared=True is only available to specific
                members allocated by the Neuracore team.

        Returns:
            The newly created Dataset instance, or the existing dataset if one
            already exists in the same namespace.
        """
        ds = Dataset.get_by_name(name, non_exist_ok=True)
        if ds is None:
            ds = Dataset._create_dataset(name, description, tags, shared=shared)
        elif shared != ds.is_shared:
            existing_namespace = "shared" if ds.is_shared else "private"
            requested_namespace = "shared" if shared else "private"
            logger.info(
                f"Dataset '{name}' already exists as a {existing_namespace} "
                f"dataset; creating a new {requested_namespace} dataset."
            )
            ds = Dataset._create_dataset(name, description, tags, shared=shared)
        else:
            logger.info(f"Dataset '{name}' already exist.")
        return ds

    @staticmethod
    def select(
        name: str,
        description: str | None = None,
        tags: list[str] | None = None,
        shared: bool = False,
        wait: bool | None = False,
    ) -> "Dataset":
        """Select a dataset to record into through the data daemon.

        The daemon keeps a row for the dataset and has the server find it, or
        create it if it has none of that name, in the background, online or
        offline. The returned dataset's ``id`` is ``None`` until the server
        confirms it, unless ``wait``.

        Args:
            name: The dataset's name.
            description: The description to create the dataset with.
            tags: The tags to create the dataset with.
            shared: Whether the dataset is shared.
            wait: Wait for the server to confirm the dataset before returning.
                ``None`` waits unless the last login or the daemon is offline.

        Returns:
            The dataset.

        Raises:
            ServerUnreachableError: If ``wait`` and the last login could not
                reach the server.
            DatasetError: If ``wait`` and the server refused the dataset, or did
                not confirm it in time.
            OrganizationError: If offline and no organization is saved.
        """
        org_id = get_registry_org()
        dataset_index = bridge.select_dataset_row(
            org_id=org_id,
            name=name,
            shared=shared,
            description=description,
            tags=list(tags or []),
        )
        dataset = Dataset(
            id=None,
            org_id=org_id,
            name=name,
            size_bytes=0,
            tags=list(tags or []),
            data_types=[],
            is_shared=shared,
            description=description,
            dataset_index=dataset_index,
        )
        if wait_by_default(wait, lambda: bridge.dataset_row_state(dataset_index)):
            dataset.id  # noqa: B018 - reading it waits for the server
        return dataset

    @staticmethod
    def _create_dataset(
        name: str,
        description: str | None = None,
        tags: list[str] | None = None,
        shared: bool = False,
    ) -> "Dataset":
        """Create a new dataset via API call.

        Args:
            name: Unique name for the dataset.
            description: Optional description of the dataset.
            tags: Optional list of tags for the dataset.
            shared: Whether the dataset should be shared.
                Note that setting shared=True is only available to specific
                members allocated by the Neuracore team.

        Returns:
            The newly created Dataset instance.

        Raises:
            DatasetError: If the API request fails.
        """
        auth: Auth = get_auth()
        org_id = get_current_org()
        session = thread_local_session()
        response = session.post(
            f"{API_URL}/org/{org_id}/datasets",
            headers=auth.get_headers(),
            json={
                "name": name,
                "description": description,
                "tags": tags,
                "is_shared": shared,
            },
        )
        if not response.ok:
            detail = extract_error_detail(response)
            error_message = detail or f"{response.status_code} {response.reason}"
            raise DatasetError(f"Failed to create dataset: {error_message}")

        dataset_model = DatasetModel.model_validate(response.json())
        return Dataset(
            id=dataset_model.id,
            org_id=org_id,
            name=dataset_model.name,
            size_bytes=dataset_model.size_bytes,
            tags=dataset_model.tags,
            is_shared=dataset_model.is_shared,
            description=dataset_model.description,
            data_types=list(dataset_model.all_data_types.keys()),
        )

    def delete(self) -> None:
        """Delete this dataset from Neuracore and invalidate this object.

        After a successful delete the recording cache is released and the
        object is turned into a tombstone, so any further attribute or method
        access raises DatasetError.
        """
        session = thread_local_session()
        response = session.delete(
            f"{API_URL}/org/{self.org_id}/datasets/{self.id}",
            headers=get_auth().get_headers(),
        )
        response.raise_for_status()
        self.__dict__.clear()
        self.__class__ = _DeletedDataset

    def delete_recording(
        self,
        recording_name: str | None = None,
        recording_id: str | None = None,
    ) -> None:
        """Delete a recording from this dataset by its name or ID.

        Args:
            recording_name: The recording's human-readable name.
            recording_id: The recording's unique ID.

        Raises:
            ValueError: If neither or both identifiers are supplied.
            DatasetError: If no recording has the supplied identifier, or if the name
                matches more than one recording.
            requests.HTTPError: If the API request fails.
        """
        # The user must provide either a name or an ID, but not both.
        if (recording_name is None) == (recording_id is None):
            raise ValueError(
                "Exactly one of recording_name or recording_id must be provided."
            )

        if recording_id is not None:
            # An ID can be sent to the API without loading the dataset first.
            resolved_recording_id = recording_id
        else:
            # Ask the API for at most two exact matches. Two are enough to detect
            # an ambiguous name without downloading the whole dataset.
            assert recording_name is not None
            matches = self._find_recordings_by_name(recording_name)
            if not matches:
                raise DatasetError(
                    f"Recording {recording_name!r} not found in dataset {self.name!r}."
                )
            # Names can be the same, so use an ID when more than one name matches.
            if len(matches) > 1:
                raise DatasetError(
                    f"Multiple recordings named {recording_name!r} exist in dataset "
                    f"{self.name!r}; delete the recording by ID instead."
                )
            resolved_recording_id = matches[0].id

        # Delete the recording from this dataset.
        session = thread_local_session()
        response = session.delete(
            f"{API_URL}/org/{self.org_id}/datasets/{self.id}/recording/"
            f"{resolved_recording_id}",
            headers=get_auth().get_headers(),
        )
        if response.status_code in (400, 404):
            raise DatasetError(
                f"Recording {recording_name or recording_id!r} not found in dataset "
                f"{self.name!r}."
            )
        response.raise_for_status()

        # Clear saved recordings so the next read gets fresh data.
        with self._page_lock:
            self._recordings_cache = []
            self._seen_recording_ids = set()
            self._start_after = None
            self._num_recordings = None
            self._robot_ids = None
            self._robot_names = None

        # Update fields such as size and data types after the recording is deleted.
        try:
            self._refresh_dataset_metadata()
        except Exception as e:
            # The delete worked, so do not report it as failed if this update fails.
            logger.warning(
                "Deleted recording %s, but failed to refresh dataset %s: %s",
                resolved_recording_id,
                self.id,
                e,
            )

    def _synchronize(
        self,
        frequency: int = 0,
        max_delay_s: float = sys.float_info.max,
        allow_duplicates: bool = True,
        trim_start_end: bool = True,
        trim_no_movement_at_start_threshold: float | None = None,
        cross_embodiment_union: CrossEmbodimentUnion | None = None,
        synthesize_done_tail_s: float | None = None,
    ) -> SynchronizedDatasetModel:
        """Synchronize the dataset with specified frequency and data types.

        Args:
            frequency: Frequency at which to synchronize the dataset.
                If 0, uses the default frequency.
            cross_embodiment_union: Dict specifying robot name to
                data types and their names to include in synchronization.
                If None, will use all available data types from the dataset.
            max_delay_s: Maximum allowed delay for synchronization.
            allow_duplicates: Whether duplicate points are allowed when syncing.
            trim_start_end: Whether to trim start/end during synchronization.
            trim_no_movement_at_start_threshold: If set, drop frames at the
                start of each episode while every joint position stays within
                this threshold of its value in the first frame. None keeps
                every frame.
            synthesize_done_tail_s: If set, recordings that never logged DONE
                get a done flag made up by the server before synchronization:
                done for their last this many seconds, not done before.
                Recordings that logged DONE are unchanged.

        Returns:
            SynchronizedDataset instance containing synchronized data.

        Raises:
            requests.HTTPError: If the API request fails.
            DatasetError: If frequency is not greater than 0.
        """
        session = thread_local_session()
        response = session.post(
            f"{API_URL}/org/{self.org_id}/synchronize/synchronize-dataset",
            headers=get_auth().get_headers(),
            json=SynchronizeDatasetRequest(
                dataset_id=self.id,
                synchronization_details=SynchronizationDetails(
                    frequency=frequency,
                    max_delay_s=max_delay_s,
                    allow_duplicates=allow_duplicates,
                    trim_start_end=trim_start_end,
                    trim_no_movement_at_start_threshold=(
                        trim_no_movement_at_start_threshold
                    ),
                    synthesize_done_tail_s=synthesize_done_tail_s,
                    cross_embodiment_union=cross_embodiment_union,
                ),
            ).model_dump(mode="json"),
        )
        response.raise_for_status()
        return SynchronizedDatasetModel.model_validate(response.json())

    def _get_synchronization_progress(
        self, synchronized_dataset_id: str
    ) -> SynchronizationProgress:
        """Get synchronization progress for this dataset.

        Returns:
            Synchronization progress for the dataset.
        """
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{self.org_id}/synchronize/synchronization-progress/{synchronized_dataset_id}",
            headers=get_auth().get_headers(),
        )
        if not response.ok:
            raise DatasetError(
                extract_error_detail(response) or "Synchronization failed."
            )
        return SynchronizationProgress.model_validate(response.json())

    def synchronize(
        self,
        cross_embodiment_union: CrossEmbodimentUnion | None = None,
        frequency: int = 0,
        prefetch_videos: bool = False,
        max_prefetch_decode_workers: int = 4,
        num_concurrent_prefetch_requests: int = DEFAULT_CONCURRENT_PREFETCH_REQUESTS,
        max_delay_s: float = sys.float_info.max,
        allow_duplicates: bool = True,
        trim_start_end: bool = True,
        trim_no_movement_at_start_threshold: float | None = None,
        synthesize_done_tail_s: float | None = None,
        synchronization_progress_reporter: Callable[[int, int], None] | None = None,
        download_progress_reporter: Callable[[int, int], None] | None = None,
    ) -> SynchronizedDataset:
        """Synchronize the dataset with specified frequency and data types.

        Args:
            frequency: Frequency at which to synchronize the dataset.
                If 0, uses the default frequency.
            cross_embodiment_union: Dict specifying robot IDs to data types and
                their names to include in synchronization.
            prefetch_videos: Whether to prefetch video data for the synchronized data.
            max_prefetch_decode_workers: Threads used to decode prefetched videos.
            num_concurrent_prefetch_requests: Network requests the prefetch keeps
                outstanding at once, from a single thread.
            max_delay_s: Maximum allowed delay for synchronization.
            allow_duplicates: Whether duplicate points are allowed when syncing.
            trim_start_end: Whether to trim start/end during synchronization.
            trim_no_movement_at_start_threshold: If set, drop frames at the
                start of each episode while every joint position stays within
                this threshold of its value in the first frame. None keeps
                every frame.
            synthesize_done_tail_s: If set, recordings that never logged DONE
                get a done flag made up by the server before synchronization:
                done for their last this many seconds, not done before.
                Recordings that logged DONE are unchanged.
            synchronization_progress_reporter: Optional callback ``(done, total)``
                invoked while waiting for recordings to synchronize.
            download_progress_reporter: Optional callback ``(done, total)``
                forwarded to the video prefetcher while downloading recordings.

        Returns:
            SynchronizedDataset instance containing synchronized data.

        Raises:
            requests.HTTPError: If the API request fails.
            DatasetError: If frequency is not greater than 0.
        """
        synced_dataset = self._synchronize(
            frequency=frequency,
            max_delay_s=max_delay_s,
            allow_duplicates=allow_duplicates,
            trim_start_end=trim_start_end,
            trim_no_movement_at_start_threshold=trim_no_movement_at_start_threshold,
            synthesize_done_tail_s=synthesize_done_tail_s,
            cross_embodiment_union=cross_embodiment_union,
        )

        total = synced_dataset.num_demonstrations
        synchronization_progress = self._get_synchronization_progress(synced_dataset.id)
        processed = synchronization_progress.num_synchronized_demonstrations
        if total != processed:
            pbar = tqdm(total=total, desc="Synchronizing dataset", unit="recording")
            pbar.n = processed
            pbar.refresh()
            if synchronization_progress_reporter is not None:
                synchronization_progress_reporter(processed, total)
            while processed < total:
                time.sleep(SYNC_PROGRESS_POLL_INTERVAL_S)
                synchronization_progress = self._get_synchronization_progress(
                    synced_dataset.id
                )
                new_processed = synchronization_progress.num_synchronized_demonstrations
                if new_processed > processed:
                    pbar.update(new_processed - processed)
                    processed = new_processed
                    if synchronization_progress_reporter is not None:
                        synchronization_progress_reporter(processed, total)
            pbar.close()
            logger.info("Dataset synchronization complete.")
            if synchronization_progress_reporter is not None:
                synchronization_progress_reporter(total, total)
        else:
            logger.info("Dataset is already synchronized.")
            if synchronization_progress_reporter is not None:
                synchronization_progress_reporter(total, total)

        return SynchronizedDataset(
            id=synced_dataset.id,
            dataset=self,
            frequency=frequency,
            cross_embodiment_union=cross_embodiment_union,
            prefetch_videos=prefetch_videos,
            max_prefetch_decode_workers=max_prefetch_decode_workers,
            num_concurrent_prefetch_requests=num_concurrent_prefetch_requests,
            max_delay_s=max_delay_s,
            allow_duplicates=allow_duplicates,
            trim_start_end=trim_start_end,
            trim_no_movement_at_start_threshold=trim_no_movement_at_start_threshold,
            synthesize_done_tail_s=synthesize_done_tail_s,
            download_progress_reporter=download_progress_reporter,
        )

    def get_full_embodiment_description(self, robot_id: str) -> EmbodimentDescription:
        """Get full embodiment description for a given robot ID in the dataset.

        Args:
            robot_id: The robot ID to get the embodiment description for.

        Returns:
            An EmbodimentDescription object containing the data for the robot.
        """
        # Best-effort resolution without additional network calls.
        # If we can resolve a robot_name to an ID, do so; otherwise delegate to server.
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{self.org_id}/datasets/{self.id}/full-embodiment-description/{robot_id}",
            headers=get_auth().get_headers(),
        )
        response.raise_for_status()
        raw_description = response.json()
        return {
            DataType(data_type): {
                int(index): name for index, name in indexed_names.items()
            }
            for data_type, indexed_names in raw_description.items()
        }

    @property
    def robot_ids(self) -> list[str]:
        """Get robot IDs present in the synchronized dataset.

        Returns:
            List of robot IDs in the synchronized dataset.
        """
        if self._robot_ids is None:
            session = thread_local_session()
            response = session.get(
                f"{API_URL}/org/{self.org_id}/datasets/{self.id}/robot_ids",
                headers=get_auth().get_headers(),
            )
            response.raise_for_status()
            self._robot_ids = response.json()
        return self._robot_ids

    def get_robot_names(self) -> dict[str, str]:
        """Get robot names keyed by robot ID for this dataset."""
        if self._robot_names is None:
            session = thread_local_session()
            response = session.get(
                f"{API_URL}/org/{self.org_id}/datasets/{self.id}/robots",
                headers=get_auth().get_headers(),
            )
            response.raise_for_status()
            robots = response.json()
            self._robot_names = {robot["id"]: robot["name"] for robot in robots}
            self._robot_ids = list(self._robot_names)
        return self._robot_names

    def __iter__(self) -> Iterator[Recording]:
        """Yield recordings one by one, fetching pages lazily."""
        return self._recordings_generator()

    def __reversed__(self) -> Iterator[Recording]:
        """Yield recordings oldest-to-newest, paging the backend backward.

        Overrides Python's default reversed() fallback, which would drain
        __len__/__getitem__ and load every forward page before yielding
        anything.
        """
        return self._reversed_recordings_generator()

    def __getitem__(self, index: int | slice) -> Union[Recording, "Dataset"]:
        """Support for indexing and slicing dataset episodes.

        Args:
            index: Integer index or slice object for accessing episodes.

        Returns:
            Recording object for a single episode or
            Dataset object for a slice of episodes.

        Raises:
            IndexError: If the index is out of range.
            TypeError: If the index is not an integer or slice.
        """
        if isinstance(index, int):
            if index < 0:
                index += len(self)
            if index < 0 or index >= len(self):
                raise IndexError("Dataset index out of range")

            # Load pages until index is available in cache
            while index >= len(self._recordings_cache):
                fetched = self._fetch_next_page(required_len=index + 1)
                # An empty fetch can mean another thread loaded our page
                # while we waited on the lock, so re-check the cache.
                if not fetched and index >= len(self._recordings_cache):
                    raise IndexError("Dataset index out of range")
            return self._recordings_cache[index]

        elif isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            # Load pages until stop index is available
            while stop > len(self._recordings_cache):
                if not self._fetch_next_page():
                    break
            return Dataset(
                org_id=self.org_id,
                id=self.id,
                name=self.name,
                tags=self.tags,
                size_bytes=self.size_bytes,
                is_shared=self.is_shared,
                description=self.description,
                data_types=self.data_types,
                recordings=self._recordings_cache[start:stop:step],
            )

        else:
            raise TypeError("Dataset indices must be int or slice")

    def __len__(self) -> int:
        """Return the number of recordings in the dataset.

        Returns:
            int: The number of recordings in the dataset.

        Raises:
            DatasetError: If the number of recordings is not available.
        """
        if self._num_recordings is None:
            self._initialize_num_recordings()
        return self._num_recordings or 0

    def _refresh_dataset_metadata(self) -> None:
        """Refresh the dataset metadata from the cloud.

        Ideally we should implement If-Match & Etag header.
        """
        auth = get_auth()
        org_id = self.org_id
        try:
            session = thread_local_session()
            req = session.get(
                f"{API_URL}/org/{org_id}/datasets/{self.id}",
                headers=auth.get_headers(),
            )
            req.raise_for_status()
            dataset_model = DatasetModel.model_validate(req.json())
            assert dataset_model.id == self.id

            self.name = dataset_model.name
            self.size_bytes = dataset_model.size_bytes
            self.tags = dataset_model.tags
            self.description = dataset_model.description
            self.is_shared = dataset_model.is_shared
            self.data_types = list(dataset_model.all_data_types.keys())

        except AuthenticationError:
            raise
        except Exception as e:
            raise RuntimeError(f"Error fetching dataset metadata: {e}")

    def _update_metadata(self, dataset_metadata: DatasetUpdateRequest) -> None:
        """Update the metadata of a dataset.

        Args:
            dataset_metadata: The metadata to update the dataset with

        Raises:
            RuntimeError: Rases if there is an error updating the metadata in the cloud.
            ConfigError: If there is an error trying to get the config
            AuthenticationError: If there is an error with authentication
        """
        auth = get_auth()
        org_id = get_current_org()
        try:
            session = thread_local_session()
            response = session.put(
                f"{API_URL}/org/{org_id}/datasets/{self.id}",
                headers=auth.get_headers(),
                json=dataset_metadata.model_dump(mode="json"),
            )
            response.raise_for_status()
            if dataset_metadata.name is not None:
                self.name = dataset_metadata.name
            if dataset_metadata.description is not None:
                self.description = dataset_metadata.description
            if dataset_metadata.tags is not None:
                self.tags = dataset_metadata.tags

        except AuthenticationError:
            raise
        except Exception as e:
            raise RuntimeError(f"Error updating recording metadata: {e}")

    def set_name(self, name: str) -> None:
        """Update a dataset name programmatically.

        This call is blocking.

        Args:
            name: The name to update the dataset with.

        Raises:
            RuntimeError: Rases if there is an error updating the metadata in the cloud.
            ConfigError: If there is an error trying to get the config
            AuthenticationError: If there is an error with authentication
        """
        self._refresh_dataset_metadata()
        self._update_metadata(
            DatasetUpdateRequest(
                name=name, description=self.description, tags=self.tags
            )
        )

    def set_description(self, description: str) -> None:
        """Update a dataset description programmatically.

        This call is blocking.

        Args:
            description: The description to update the dataset with.

        Raises:
            RuntimeError: Rases if there is an error updating the metadata in the cloud.
            ConfigError: If there is an error trying to get the config
            AuthenticationError: If there is an error with authentication
        """
        self._refresh_dataset_metadata()
        self._update_metadata(
            DatasetUpdateRequest(
                name=self.name, description=description, tags=self.tags
            )
        )

    def set_tags(self, tags: list[str]) -> None:
        """Update a dataset tags programmatically.

        This call is blocking.

        Args:
            tags: The tags to update the dataset with.

        Raises:
            RuntimeError: Rases if there is an error updating the metadata in the cloud.
            ConfigError: If there is an error trying to get the config
            AuthenticationError: If there is an error with authentication
        """
        self._refresh_dataset_metadata()
        self._update_metadata(
            DatasetUpdateRequest(
                name=self.name, description=self.description, tags=tags
            )
        )

    def add_tag(self, tag: str) -> None:
        """Add a tag to a dataset programmatically.

        This call is blocking.

        Args:
            tag: The tag to add to the dataset.

        Raises:
            RuntimeError: Rases if there is an error updating the metadata in the cloud.
            ConfigError: If there is an error trying to get the config
            AuthenticationError: If there is an error with authentication
        """
        self._refresh_dataset_metadata()
        self._update_metadata(
            DatasetUpdateRequest(
                name=self.name, description=self.description, tags=self.tags + [tag]
            )
        )


class _DeletedDataset(Dataset):
    """Tombstone for a deleted Dataset. Any attribute access raises."""

    def __getattribute__(self, name: str) -> object:
        """Raise on every access except the deleted flag."""
        if name == "deleted":
            return True
        raise DatasetError("Dataset has been deleted and can no longer be used.")
