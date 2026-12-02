"""Arrival-order observation cache for input observation horizons."""

from __future__ import annotations

import copy
import threading
from collections import deque
from collections.abc import Sequence

from neuracore_types import ModelInitDescription, SynchronizedPoint

DEFAULT_OBSERVATION_FREQUENCY_HZ = 10.0

SINGLE_POINT_HORIZON_ERROR = (
    "This model uses input_observation_horizon={horizon}, so each prediction "
    "needs {horizon} SynchronizedPoints (oldest first). To keep calling "
    "predict with one SynchronizedPoint, construct the policy with "
    "cache_observation_history=True; each call is then cached and the window is "
    "assembled from recent frames."
)


def observation_horizon_from_description(
    description: ModelInitDescription | None,
) -> tuple[int, float]:
    """Return ``(H_obs, frequency_hz)`` from a model init description.

    Missing fields on old archives mean ``H_obs=1`` and 10 Hz.
    """
    if description is None:
        return 1, DEFAULT_OBSERVATION_FREQUENCY_HZ
    horizon = getattr(description, "input_observation_horizon", 1) or 1
    frequency = getattr(description, "frequency", DEFAULT_OBSERVATION_FREQUENCY_HZ)
    if frequency is None or float(frequency) <= 0:
        frequency = DEFAULT_OBSERVATION_FREQUENCY_HZ
    return max(int(horizon), 1), float(frequency)


class ObservationHistory:
    """Ring of the most recent fused observations, in arrival order."""

    def __init__(self, horizon: int) -> None:
        """Initialize the cache.

        Args:
            horizon: ``H_obs`` policy steps in a window.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.horizon = int(horizon)
        self._lock = threading.Lock()
        self._points: deque[SynchronizedPoint] = deque(maxlen=self.horizon)
        self._has_observation = threading.Event()

    def reset(self) -> None:
        """Drop every cached observation."""
        with self._lock:
            self._points.clear()
            self._has_observation.clear()

    @property
    def ready(self) -> bool:
        """Whether at least one observation has been appended."""
        return self._has_observation.is_set()

    def wait_until_ready(self, timeout: float | None = None) -> bool:
        """Block until at least one observation has been appended."""
        return self._has_observation.wait(timeout)

    def append(self, obs: SynchronizedPoint) -> None:
        """Deepcopy ``obs`` and append it in arrival order.

        Args:
            obs: Fused observation to cache.
        """
        copied = copy.deepcopy(obs)
        with self._lock:
            self._points.append(copied)
            self._has_observation.set()

    def window(self) -> list[SynchronizedPoint]:
        """Return a copy of the last ``H_obs`` points, oldest first.

        Fewer than ``H_obs`` cached points are padded by repeating the oldest
        frame.

        Raises:
            ValueError: If the cache is empty.
        """
        with self._lock:
            if not self._points:
                raise ValueError(
                    "ObservationHistory is empty. Call predict with a sync_point first."
                )
            points = list(self._points)
        padded = left_repeat_to_horizon(points, self.horizon)
        return [copy.deepcopy(point) for point in padded]


def left_repeat_to_horizon(
    points: Sequence[SynchronizedPoint], horizon: int
) -> list[SynchronizedPoint]:
    """Repeat the first frame on the left until ``len == horizon``."""
    if not points:
        raise ValueError("Cannot pad an empty observation window.")
    window = list(points)
    if len(window) > horizon:
        window = window[-horizon:]
    while len(window) < horizon:
        window.insert(0, window[0])
    return window
