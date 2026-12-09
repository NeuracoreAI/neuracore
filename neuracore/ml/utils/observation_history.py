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


def observation_offsets(horizon: int, stride: int) -> list[int]:
    """Tick offsets from the current frame, oldest first.

    Horizon 3 and stride 2 yield ``[-4, -2, 0]``.
    """
    horizon = int(horizon)
    stride = int(stride)
    return [-(horizon - 1 - index) * stride for index in range(horizon)]


def observation_span(horizon: int, stride: int) -> int:
    """Raw ticks a window covers, including frames the stride skips."""
    return (int(horizon) - 1) * int(stride) + 1


def observation_horizon_from_description(
    description: ModelInitDescription | None,
) -> tuple[int, int, float]:
    """Return ``(H_obs, stride, frequency_hz)`` from a model init description.

    Missing fields on old archives mean ``H_obs=1``, stride 1, and 10 Hz.
    """
    if description is None:
        return 1, 1, DEFAULT_OBSERVATION_FREQUENCY_HZ
    horizon = getattr(description, "input_observation_horizon", 1) or 1
    stride = getattr(description, "input_observation_stride", 1) or 1
    frequency = getattr(description, "frequency", DEFAULT_OBSERVATION_FREQUENCY_HZ)
    if frequency is None or float(frequency) <= 0:
        frequency = DEFAULT_OBSERVATION_FREQUENCY_HZ
    return max(int(horizon), 1), max(int(stride), 1), float(frequency)


class ObservationHistory:
    """Ring of the most recent fused observations, in arrival order."""

    def __init__(self, horizon: int, stride: int = 1) -> None:
        """Initialize the cache.

        Args:
            horizon: ``H_obs`` frames returned in a window.
            stride: Ticks between neighboring frames. 1 keeps every arrival.
        """
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.horizon = int(horizon)
        self.stride = int(stride)
        self._lock = threading.Lock()
        self._points: deque[SynchronizedPoint] = deque(
            maxlen=observation_span(self.horizon, self.stride)
        )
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
        """Return ``H_obs`` frames ending at the newest arrival, oldest first.

        Frames are ``stride`` ticks apart. An offset that falls before the
        buffer repeats the oldest cached frame.

        Raises:
            ValueError: If the cache is empty.
        """
        with self._lock:
            if not self._points:
                raise ValueError(
                    "ObservationHistory is empty. Call predict with a sync_point first."
                )
            points = list(self._points)
        sampled = _sample_strided_window(points, self.horizon, self.stride)
        return [copy.deepcopy(point) for point in sampled]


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


def _sample_strided_window(
    points: Sequence[SynchronizedPoint], horizon: int, stride: int
) -> list[SynchronizedPoint]:
    """Pick ``horizon`` frames ending at the last point, ``stride`` ticks apart."""
    if not points:
        raise ValueError("Cannot sample an empty observation window.")
    last = len(points) - 1
    sampled: list[SynchronizedPoint] = []
    for offset in observation_offsets(horizon, stride):
        index = last + offset
        sampled.append(points[0] if index < 0 else points[index])
    return sampled
