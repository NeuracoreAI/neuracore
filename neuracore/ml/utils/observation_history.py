"""Helpers for input observation windows and the live arrival-order cache."""

from __future__ import annotations

import copy
import threading
from collections import deque
from collections.abc import Sequence
from typing import TypeVar

import torch
from neuracore_types import ModelInitDescription, SynchronizedPoint

DEFAULT_OBSERVATION_FREQUENCY_HZ = 10.0


class ObservationWindowError(ValueError):
    """The observation window length does not match the model's ``H_obs``."""


SINGLE_POINT_HORIZON_ERROR = (
    "This model uses input_observation_horizon={horizon}, so each prediction "
    "needs {horizon} SynchronizedPoints (oldest first). To keep calling "
    "predict with one SynchronizedPoint, construct the policy with "
    "cache_observation_history=True; each call is then cached and the window is "
    "assembled from recent frames."
)

_T = TypeVar("_T")


def observation_offsets(horizon: int, stride: int) -> list[int]:
    """Tick offsets from the current frame, oldest first.

    Horizon 3 and stride 2 yield ``[-4, -2, 0]``.
    """
    horizon = int(horizon)
    stride = int(stride)
    return [-(horizon - 1 - index) * stride for index in range(horizon)]


def broadcast_observation_mask(
    mask: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """Apply a per-sensor mask to a single frame or a time-major window.

    Args:
        mask: ``(features,)`` or ``(batch, features)``.
        values: ``(batch, features)`` or ``(batch, time, features)``.

    Returns:
        torch.Tensor: Masked values, same shape as ``values``.
    """
    while mask.dim() < values.dim():
        mask = mask.unsqueeze(1)
    return values * mask


def latest_frame(values: torch.Tensor) -> torch.Tensor:
    """Return the current frame of an observation.

    A 2D tensor is already one frame. A 3D tensor is ``(batch, time,
    features)``, oldest frame first, so the current frame is the last step.
    A flat time-major vector is not handled here.

    Args:
        values: Observation tensor.

    Returns:
        torch.Tensor: Current frame, shape ``(batch, features)``.
    """
    if values.dim() < 3:
        return values
    return values[:, -1]


def collapse_singleton_time(values: torch.Tensor) -> torch.Tensor:
    """Drop a time axis of length 1 so a one-frame window stays 2D.

    Args:
        values: ``(batch, time, features)`` or ``(batch, features)``.

    Returns:
        torch.Tensor: ``(batch, features)`` when time is 1, otherwise unchanged.
    """
    if values.dim() >= 3 and values.shape[1] == 1:
        return values.squeeze(1)
    return values


def flatten_token_time(
    tokens: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay token frames out in time order along the sequence axis.

    A 2D token tensor is already one frame. A 3D tensor is ``(batch, time,
    length)`` and becomes ``(batch, time * length)``, oldest frame first.
    One frame is the same sequence the last-step slice used to return.

    Args:
        tokens: Token ids.
        mask: Attention mask with the same shape as ``tokens``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Flattened tokens and mask.
    """
    if tokens.dim() == 2:
        return tokens, mask
    batch, time, length = tokens.shape
    return tokens.reshape(batch, time * length), mask.reshape(batch, time * length)


def current_views(views: Sequence[_T], num_cameras: int) -> list[_T]:
    """Pick the current frame of each camera from a camera-major window.

    ``views`` is ordered ``[cam0_t0, cam0_t1, ..., cam0_tH, cam1_t0, ...]``,
    oldest frame first inside each camera. The current frame is the last step
    of that camera's block, not a suffix of the flattened list. A one-frame
    window is every view.

    Args:
        views: One entry per camera per frame.
        num_cameras: Cameras in the window, not cameras times frames.

    Returns:
        list: The current frame of each camera, in camera order.

    Raises:
        ValueError: If ``num_cameras`` is not positive or does not divide
        ``len(views)``.
    """
    if num_cameras <= 0:
        raise ValueError(f"num_cameras must be positive, got {num_cameras}.")
    count = len(views)
    if count % num_cameras != 0:
        raise ValueError(
            f"Expected a multiple of {num_cameras} camera views, got {count}."
        )
    time_steps = count // num_cameras
    if time_steps == 1:
        return list(views)
    return [
        views[camera * time_steps + time_steps - 1] for camera in range(num_cameras)
    ]


def current_frame_token_mask(
    image_mask: torch.Tensor,
    *,
    num_cameras: int,
    time_steps: int,
    tokens_per_frame: int,
) -> torch.Tensor:
    """Keep the current frame of each camera in an image-token mask.

    Image tokens are a prefix laid out camera-major and time-minor, with
    ``tokens_per_frame`` tokens per view. The current frame is the last step
    of each camera's block. With more than one camera that is not a suffix of
    the flattened token span. A one-frame window leaves the mask unchanged.

    Args:
        image_mask: Boolean mask of image tokens, shape ``(batch, length)``.
        num_cameras: Cameras in the window.
        time_steps: Frames in the window, oldest first.
        tokens_per_frame: Tokens that belong to one camera frame.

    Returns:
        torch.Tensor: Mask of the same shape, true only on current-frame
        image tokens. A one-frame window returns ``image_mask``.

    Raises:
        ValueError: If a longer window is given non-positive layout sizes.
    """
    if time_steps == 1:
        return image_mask
    if num_cameras <= 0 or time_steps <= 0 or tokens_per_frame <= 0:
        raise ValueError(
            "num_cameras, time_steps, and tokens_per_frame must be positive, "
            f"got {num_cameras}, {time_steps}, {tokens_per_frame}."
        )
    span = num_cameras * time_steps * tokens_per_frame
    positions = torch.arange(image_mask.shape[-1], device=image_mask.device)
    view = torch.div(positions, tokens_per_frame, rounding_mode="floor")
    # Step within the camera block. Positions past the image prefix stay out.
    current = (positions < span) & (view % time_steps == time_steps - 1)
    return image_mask & current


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
