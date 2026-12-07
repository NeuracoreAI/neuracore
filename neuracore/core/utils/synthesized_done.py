"""Support for a done flag made up for recordings that never logged one.

When synchronization is asked for ``synthesize_done_tail_s``, the server gives
every recording that never logged ``DataType.DONE`` a done flag before it
synchronizes: done for the recording's last ``synthesize_done_tail_s`` seconds
and not done before. These helpers let the client treat that flag as present
in the dataset, under the same sensor name a logged done flag uses.
"""

from neuracore_types import DataType, EmbodimentDescription

SYNTHESIZED_DONE_SENSOR_NAME = "done"
"""Sensor name of a synthesized done flag, the name a logged one uses too."""

MIN_SYNTHESIZED_DONE_FRAMES = 2
"""Fewest synchronized frames a done tail must cover.

A synchronized frame takes the done sample nearest to it, and training never
uses an episode's last frame as the current step, so a tail of one frame or
less may leave nothing to learn done from.
"""


def with_synthesized_done(
    embodiment_description: EmbodimentDescription,
) -> EmbodimentDescription:
    """Return the embodiment description with a done flag, if it has none.

    Args:
        embodiment_description: A robot's embodiment description.

    Returns:
        The description, with DONE under the synthesized sensor name when the
        robot never logged DONE.
    """
    if DataType.DONE in embodiment_description:
        return embodiment_description
    return {
        **embodiment_description,
        DataType.DONE: {0: SYNTHESIZED_DONE_SENSOR_NAME},
    }


def validate_synthesize_done_tail_s(tail_s: float | None, frequency: float) -> None:
    """Check a done tail is long enough to give done frames to train on.

    Args:
        tail_s: Requested done tail in seconds, or None when not synthesized.
        frequency: Synchronization frequency in Hz, or 0 for the densest
            stream, whose step is not known in advance.

    Raises:
        ValueError: If the tail is not positive, or covers fewer than
            MIN_SYNTHESIZED_DONE_FRAMES synchronized frames.
    """
    if tail_s is None:
        return
    if tail_s <= 0:
        raise ValueError(
            f"synthesize_done_tail_s must be a positive number of seconds, "
            f"got {tail_s}."
        )
    if frequency > 0 and tail_s * frequency < MIN_SYNTHESIZED_DONE_FRAMES:
        min_tail_s = MIN_SYNTHESIZED_DONE_FRAMES / frequency
        raise ValueError(
            f"synthesize_done_tail_s={tail_s} covers fewer than "
            f"{MIN_SYNTHESIZED_DONE_FRAMES} frames at {frequency} Hz. "
            f"Use at least {min_tail_s:g} seconds."
        )
