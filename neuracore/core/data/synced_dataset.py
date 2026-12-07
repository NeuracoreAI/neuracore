"""SynchronizedDataset class for managing synchronized datasets."""

import logging
import sys
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Union, cast

import requests
from neuracore_types import (
    CalculateDatasetStatisticsRequest,
    CrossEmbodimentDescription,
    CrossEmbodimentUnion,
    DatasetStatisticsJob,
    DatasetStatisticsJobStatus,
    SynchronizationDetails,
    SynchronizedDatasetStatistics,
)
from tqdm import tqdm

from neuracore.core.auth import get_auth
from neuracore.core.const import API_URL
from neuracore.core.data.prefetch import (
    DEFAULT_CONCURRENT_PREFETCH_REQUESTS,
    CameraDataPrefetcher,
)
from neuracore.core.data.recording import Recording
from neuracore.core.data.synced_recording import SynchronizedRecording
from neuracore.core.exceptions import DatasetError
from neuracore.core.utils.http_errors import extract_error_detail
from neuracore.core.utils.http_session import thread_local_session

if TYPE_CHECKING:
    from neuracore.core.data.dataset import Dataset


logger = logging.getLogger(__name__)

DATASET_STATISTICS_POLL_INTERVAL_S = 5.0
DATASET_STATISTICS_TIMEOUT_S = 1800.0
DATASET_STATISTICS_RESULT_TIMEOUT_S = (5.0, 120.0)
_FATAL_PROGRESS_STATUS_CODES = frozenset({400, 401, 403, 404, 409, 422})


class SynchronizedDataset:
    """Class for managing synchronized datasets."""

    def __init__(
        self,
        id: str,
        dataset: "Dataset",
        frequency: int,
        cross_embodiment_union: CrossEmbodimentUnion | None = None,
        prefetch_videos: bool = False,
        max_prefetch_decode_workers: int = 1,
        num_concurrent_prefetch_requests: int = DEFAULT_CONCURRENT_PREFETCH_REQUESTS,
        max_delay_s: float = sys.float_info.max,
        allow_duplicates: bool = True,
        trim_start_end: bool = True,
        trim_no_movement_at_start_threshold: float | None = None,
        synthesize_done_tail_s: float | None = None,
        synced_recording_cache: dict[int, SynchronizedRecording] | None = None,
        download_progress_reporter: Callable[[int, int], None] | None = None,
    ):
        """Initialize a dataset from server response data.

        Args:
            id: Identifier for the synchronized dataset.
            dataset: Dataset object containing recordings.
            frequency: Frequency of the dataset in Hz.
            cross_embodiment_union: Cross-embodiment union for synchronization.
            prefetch_videos: Whether to prefetch camera data to cache on initialization.
            max_prefetch_decode_workers: Threads used to cache prefetched camera data.
                Downloading does not use these threads.
            num_concurrent_prefetch_requests: Network requests the prefetch keeps
                outstanding at once, from a single thread.
            max_delay_s: Maximum allowed delay the dataset was synchronized with.
            allow_duplicates: Whether the dataset was synchronized allowing
                duplicate points.
            trim_start_end: Whether the dataset was synchronized with its start
                and end trimmed.
            trim_no_movement_at_start_threshold: The joint movement threshold
                the dataset was synchronized with, below which leading frames
                were dropped, or None if no such trimming was applied.
            synthesize_done_tail_s: The done tail the dataset was synchronized
                with for recordings that never logged DONE, or None if the done
                flag was not synthesized.
            synced_recording_cache: Already-fetched synced recordings keyed by
                index, used when slicing to avoid re-fetching data the parent
                dataset already loaded.
            download_progress_reporter: Optional callback forwarded only to the
                initial ``CameraDataPrefetcher`` run. Not retained on this instance.
        """
        self.id = id
        self.dataset = dataset
        self.frequency = frequency
        self.cross_embodiment_union = cross_embodiment_union
        self.synchronization_details = SynchronizationDetails(
            frequency=frequency,
            cross_embodiment_union=cross_embodiment_union,
            max_delay_s=max_delay_s,
            allow_duplicates=allow_duplicates,
            trim_start_end=trim_start_end,
            trim_no_movement_at_start_threshold=(trim_no_movement_at_start_threshold),
            synthesize_done_tail_s=synthesize_done_tail_s,
        )
        self._prefetch_videos = prefetch_videos
        self._max_prefetch_decode_workers = max_prefetch_decode_workers
        self._num_concurrent_prefetch_requests = num_concurrent_prefetch_requests
        self._recording_idx = 0
        self._synced_recording_cache: dict[int, SynchronizedRecording] = (
            dict(synced_recording_cache) if synced_recording_cache else {}
        )

        if not self._is_synced_recording_cache_complete():
            self._perform_synced_data_prefetch(
                download_progress_reporter=download_progress_reporter
            )

    def _is_synced_recording_cache_complete(self) -> bool:
        """Check whether every recording is already in the synced cache."""
        return all(
            idx in self._synced_recording_cache for idx in range(len(self.dataset))
        )

    def _perform_synced_data_prefetch(
        self,
        download_progress_reporter: Callable[[int, int], None] | None = None,
    ) -> None:
        """Fetch synced metadata, and optionally camera data, for every recording.

        ``CameraDataPrefetcher`` issues the requests concurrently from one thread and
        caches camera frames in a thread pool. The metadata it returns is handed to
        each ``SynchronizedRecording`` so none of them requests it again.

        Args:
            download_progress_reporter: Optional callback ``(done, total)`` while
                prefetching recordings onto the machine. Not stored on this
                dataset — only forwarded to ``CameraDataPrefetcher``.
        """
        # Indexing the last recording pages in all metadata up front, so the
        # prefetch below reads cache instead of paging concurrently.
        num_recordings = len(self.dataset)
        if num_recordings == 0:
            return
        self.dataset[num_recordings - 1]

        recordings = [
            cast(Recording, self.dataset[idx]) for idx in range(num_recordings)
        ]
        prefetcher = CameraDataPrefetcher(
            dataset=self.dataset,
            recordings=recordings,
            synchronization_details=self.synchronization_details,
            inflight_requests=self._num_concurrent_prefetch_requests,
            decode_workers=self._max_prefetch_decode_workers,
            download_camera_data=self._prefetch_videos,
            download_progress_reporter=download_progress_reporter,
        )
        episodes = prefetcher.run()

        # Videos are cached by now, so this only picks up what the prefetch
        # does not cover: point clouds, and any camera it failed on.
        for idx, recording in enumerate(recordings):
            if idx in self._synced_recording_cache:
                continue
            self._synced_recording_cache[idx] = SynchronizedRecording(
                recording_id=recording.id,
                recording_name=recording.name,
                dataset=self.dataset,
                robot_id=recording.robot_id,
                instance=recording.instance,
                synchronization_details=self.synchronization_details,
                prefetch_videos=self._prefetch_videos,
                synced_episode=episodes.get(idx),
            )

    def __iter__(self) -> "SynchronizedDataset":
        """Initialize iterator over episodes in the dataset.

        Returns:
            Self for iteration over episodes.
        """
        self._recording_idx = 0
        return self

    def __len__(self) -> int:
        """Get the number of episodes in the dataset.

        Returns:
            Number of demonstration episodes in the dataset.
        """
        return len(self.dataset)

    def __getitem__(
        self, idx: int | slice
    ) -> Union["SynchronizedRecording", "SynchronizedDataset"]:
        """Support for indexing and slicing dataset episodes.

        Args:
            idx: Integer index or slice object for accessing episodes.

        Returns:
            SynchronizedRecording for a single episode or
            SynchronizedDataset for a slice of episodes.

        Raises:
            IndexError: If the index is out of range.
            TypeError: If the index is not an integer or slice.
        """
        if isinstance(idx, slice):
            # Handle slice
            dataset = self.dataset[idx.start : idx.stop : idx.step]
            # Hand already-fetched recordings to the slice (re-indexed) so it
            # does not prefetch data this instance already loaded.
            start, stop, step = idx.indices(len(self.dataset))
            sliced_cache = {
                new_idx: self._synced_recording_cache[old_idx]
                for new_idx, old_idx in enumerate(range(start, stop, step))
                if old_idx in self._synced_recording_cache
            }
            return SynchronizedDataset(
                id=self.id,
                dataset=cast("Dataset", dataset),
                frequency=self.frequency,
                cross_embodiment_union=self.cross_embodiment_union,
                prefetch_videos=False,  # Avoid prefetching again
                max_prefetch_decode_workers=self._max_prefetch_decode_workers,
                num_concurrent_prefetch_requests=self._num_concurrent_prefetch_requests,
                max_delay_s=self.synchronization_details.max_delay_s,
                allow_duplicates=self.synchronization_details.allow_duplicates,
                trim_start_end=self.synchronization_details.trim_start_end,
                trim_no_movement_at_start_threshold=(
                    self.synchronization_details.trim_no_movement_at_start_threshold
                ),
                synthesize_done_tail_s=(
                    self.synchronization_details.synthesize_done_tail_s
                ),
                synced_recording_cache=sliced_cache,
            )
        else:
            # Handle single index
            if isinstance(idx, int):
                if idx < 0:  # Handle negative indices
                    idx += len(self.dataset)
                if not 0 <= idx < len(self.dataset):
                    raise IndexError("Dataset index out of range")
                if idx not in self._synced_recording_cache:
                    rec = cast(Recording, self.dataset[idx])
                    synced_recording = SynchronizedRecording(
                        recording_id=rec.id,
                        recording_name=rec.name,
                        dataset=self.dataset,
                        robot_id=rec.robot_id,
                        instance=rec.instance,
                        synchronization_details=self.synchronization_details,
                        prefetch_videos=self._prefetch_videos,
                    )
                    self._synced_recording_cache[idx] = synced_recording
                return self._synced_recording_cache[idx]
            raise TypeError(
                f"Dataset indices must be integers or slices, not {type(idx)}"
            )

    def __next__(self) -> SynchronizedRecording:
        """Get the next episode in the dataset iteration.

        Returns:
            SynchronizedRecording for the next episode.

        Raises:
            StopIteration: When all episodes have been processed.
        """
        if self._recording_idx >= len(self.dataset):
            raise StopIteration

        if self._recording_idx not in self._synced_recording_cache:
            recording: Recording = cast(Recording, self.dataset[self._recording_idx])
            if self._recording_idx not in self._synced_recording_cache:
                s = SynchronizedRecording(
                    recording_id=recording.id,
                    recording_name=recording.name,
                    dataset=self.dataset,
                    robot_id=recording.robot_id,
                    instance=recording.instance,
                    synchronization_details=self.synchronization_details,
                    prefetch_videos=self._prefetch_videos,
                )
                self._synced_recording_cache[self._recording_idx] = s

        to_return = self._synced_recording_cache[self._recording_idx]
        self._recording_idx += 1
        return to_return

    def calculate_statistics(
        self,
        input_cross_embodiment_description: CrossEmbodimentDescription,
        output_cross_embodiment_description: CrossEmbodimentDescription,
    ) -> SynchronizedDatasetStatistics:
        """Calculate statistics for each data type in the synchronized dataset.

        The calculation runs server-side, so this starts it and then blocks,
        reporting progress, until it finishes. Repeat calls for the same
        recordings and cross-embodiment descriptions join the running calculation
        or reuse its result, so an interrupted call resumes rather than restarts.

        Args:
            input_cross_embodiment_description: Cross-embodiment
            description for input data types.
            output_cross_embodiment_description: Cross-embodiment
            description for output data types.

        Returns:
            SynchronizedDatasetStatistics containing the calculated statistics.
        """
        job = self._start_statistics_job(
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
        )
        job = self._await_statistics_job(job)
        return self._fetch_statistics_result(job.job_id)

    def _start_statistics_job(
        self,
        input_cross_embodiment_description: CrossEmbodimentDescription,
        output_cross_embodiment_description: CrossEmbodimentDescription,
    ) -> DatasetStatisticsJob:
        """Start or join the statistics calculation for this dataset and spec.

        Args:
            input_cross_embodiment_description: Cross-embodiment
            description for input data types.
            output_cross_embodiment_description: Cross-embodiment
            description for output data types.

        Returns:
            The calculation's initial state.

        Raises:
            DatasetError: If the calculation could not be started.
        """
        # The server derives the job from the request, so retrying is safe.
        session = thread_local_session(retry_transient=True)
        response = session.post(
            f"{API_URL}/org/{self.dataset.org_id}/synchronized-dataset/calculate-dataset-statistics",
            json=CalculateDatasetStatisticsRequest(
                synchronized_dataset_id=self.id,
                input_cross_embodiment_description=input_cross_embodiment_description,
                output_cross_embodiment_description=output_cross_embodiment_description,
            ).model_dump(mode="json"),
            headers=get_auth().get_headers(),
        )
        if not response.ok:
            raise DatasetError(
                extract_error_detail(response)
                or "Failed to start calculating dataset statistics."
            )
        return DatasetStatisticsJob.model_validate(response.json())

    def _poll_statistics_job(self, job_id: str) -> DatasetStatisticsJob | None:
        """Read a statistics calculation's state, tolerating transient failures.

        Args:
            job_id: The statistics job to poll.

        Returns:
            The calculation's state, or None when this read should simply be
            retried on the next poll.

        Raises:
            DatasetError: If the calculation failed, or the read failed in a way
                that further polling cannot resolve.
        """
        session = thread_local_session(retry_transient=True, retry_read_timeout=True)
        try:
            response = session.get(
                f"{API_URL}/org/{self.dataset.org_id}/synchronized-dataset"
                f"/dataset-statistics-progress/{job_id}",
                headers=get_auth().get_headers(),
            )
        except requests.RequestException as exc:
            logger.debug(f"Dataset statistics progress poll failed: {exc}")
            return None

        if not response.ok:
            if response.status_code in _FATAL_PROGRESS_STATUS_CODES:
                raise DatasetError(
                    extract_error_detail(response)
                    or "Calculating dataset statistics failed."
                )
            logger.debug(
                "Dataset statistics progress returned "
                f"{response.status_code}; retrying."
            )
            return None

        job = DatasetStatisticsJob.model_validate(response.json())
        if job.status is DatasetStatisticsJobStatus.FAILED:
            raise DatasetError(job.error or "Calculating dataset statistics failed.")
        return job

    def _await_statistics_job(self, job: DatasetStatisticsJob) -> DatasetStatisticsJob:
        """Block until a statistics calculation completes, reporting progress.

        Args:
            job: The calculation's current state.

        Returns:
            The calculation's completed state.

        Raises:
            DatasetError: If the calculation fails or exceeds the deadline.
        """
        if job.status is DatasetStatisticsJobStatus.COMPLETE:
            logger.debug(f"Dataset statistics already calculated (job {job.job_id}).")
            return job

        deadline = time.monotonic() + DATASET_STATISTICS_TIMEOUT_S
        pbar = tqdm(
            total=job.num_recordings,
            desc="Calculating dataset statistics",
            unit="recording",
        )
        try:
            pbar.n = min(job.num_completed_recordings, job.num_recordings)
            pbar.refresh()
            aggregating = False
            while job.status is not DatasetStatisticsJobStatus.COMPLETE:
                if time.monotonic() >= deadline:
                    raise DatasetError(
                        f"Timed out after {DATASET_STATISTICS_TIMEOUT_S:.0f}s "
                        f"waiting for dataset statistics (job {job.job_id}, "
                        f"status {job.status.value}, "
                        f"{job.num_completed_recordings}/{job.num_recordings} "
                        "recordings). The calculation is still running; "
                        "calculating again resumes it rather than starting over."
                    )
                time.sleep(DATASET_STATISTICS_POLL_INTERVAL_S)
                polled = self._poll_statistics_job(job.job_id)
                if polled is None:
                    continue

                job = polled
                completed = min(job.num_completed_recordings, job.num_recordings)
                if completed > pbar.n:
                    pbar.update(completed - pbar.n)
                if (
                    job.status is DatasetStatisticsJobStatus.AGGREGATING
                    and not aggregating
                ):
                    aggregating = True
                    pbar.set_description("Aggregating dataset statistics")
                # Keep the elapsed clock moving so aggregating does not look
                # like a hang once the recording count stops changing.
                pbar.refresh()
        finally:
            pbar.close()
        return job

    def _fetch_statistics_result(self, job_id: str) -> SynchronizedDatasetStatistics:
        """Fetch a completed statistics calculation's result.

        Args:
            job_id: The completed statistics job.

        Returns:
            SynchronizedDatasetStatistics containing the calculated statistics.

        Raises:
            DatasetError: If the result could not be fetched.
        """
        session = thread_local_session(retry_transient=True, retry_read_timeout=True)
        response = session.get(
            f"{API_URL}/org/{self.dataset.org_id}/synchronized-dataset"
            f"/dataset-statistics/{job_id}",
            headers=get_auth().get_headers(),
            timeout=DATASET_STATISTICS_RESULT_TIMEOUT_S,
        )
        if not response.ok:
            raise DatasetError(
                extract_error_detail(response) or "Failed to fetch dataset statistics."
            )
        return SynchronizedDatasetStatistics.model_validate(response.json())
