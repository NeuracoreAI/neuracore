"""Offsets for frames inside an input observation window."""

from __future__ import annotations

import torch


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
