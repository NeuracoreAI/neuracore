"""Offsets for frames inside an input observation window."""

from __future__ import annotations


def observation_offsets(horizon: int, stride: int) -> list[int]:
    """Tick offsets from the current frame, oldest first.

    Horizon 3 and stride 2 yield ``[-4, -2, 0]``.
    """
    horizon = int(horizon)
    stride = int(stride)
    return [-(horizon - 1 - index) * stride for index in range(horizon)]
