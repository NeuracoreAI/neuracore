"""Estimate how long a cloud training run has left.

The estimate covers the time from the end of config resolution in train.py to
the job's end time. It was fitted on cloud runs on V100 GPUs: ACT, CNNMLP and
DiffusionPolicy, 36 to 500 recordings, 1 to 4 cameras (RGB and depth), 1 to 4
GPUs, observation horizons 1 and 4, 10 to 40 Hz and 5 to 50 epochs, with the
batch size tuned automatically. Leaving each run out of the fit, estimates on
real camera footage were within 4.3% on average and 9.6% at worst. Simulated
footage caches faster than real footage, so those runs typically finish 5-20%
sooner than estimated. Treat other GPU types as rough.

The coefficients come from run_time_fit_tools.py. See
docs/training_time_model.md for the model and docs/training_time_refit.md to
refit it.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class _AlgorithmCosts:
    # Batch size tuning fills GPU memory: 1 / batch size = a + b * images.
    batch_size_a: float
    batch_size_b: float
    tuning_s: float  # batch size tuning
    batch_s: float  # one training batch, before its images
    batch_s_per_extra_gpu: float  # added to each batch by each GPU beyond one
    batch_s_per_image: float  # added to each batch by each image in it
    checkpoint_s: float  # per epoch
    rollouts_s: float  # per rollout pass


_ALGORITHMS = {
    "ACT": _AlgorithmCosts(0.00262, 0.00398, 51.1, 0.222, 0.0012, 0.00076, 2.61, 0.78),
    "CNNMLP": _AlgorithmCosts(
        0.00185, 0.00244, 66.0, 0.164, 0.0107, 0.00051, 1.73, 0.47
    ),
    "DiffusionPolicy": _AlgorithmCosts(
        0.00194, 0.00256, 69.7, 0.332, 0.0090, 0.00016, 3.37, 1.84
    ),
}

_SAMPLES_PER_RECORDED_SECOND_PER_HZ = 0.99
_TRAIN_SHARE = 0.9
_RGB_FPS = 30
# Each extra frame in the observation window takes this many cameras' memory.
_IMAGES_PER_EXTRA_FRAME = 1.3
_ROLLOUT_EVERY_EPOCHS = 5
# Sync wait, upload waits, untimed steps and the wait for the backend to mark
# the job finished.
_FIXED_S = 0.3 + 15.6 + 1.0 + 40.7


def estimate_remaining_seconds(
    algorithm: str,
    num_gpus: int,
    epochs: int,
    frequency_hz: float,
    num_recordings: int,
    dataset_duration_s: float,
    rgb_cameras: int,
    depth_cameras: int = 0,
    observation_horizon: int = 1,
    batch_size: int | None = None,
) -> float | None:
    """Estimate the seconds left in a run, once its config is resolved.

    Assumes real camera footage.

    Args:
        algorithm: Algorithm class name, e.g. ``"ACT"``.
        num_gpus: GPUs the run trains on.
        epochs: Epochs to train.
        frequency_hz: Synchronization frequency.
        num_recordings: Recordings in the dataset.
        dataset_duration_s: Combined length of the dataset's recordings.
        rgb_cameras: RGB cameras the run uses.
        depth_cameras: Depth cameras the run uses.
        observation_horizon: Frames per camera in each input sample.
        batch_size: Batch size per GPU, or None when it is tuned automatically.

    Returns:
        The estimate in seconds, or None for an algorithm without a fit.
    """
    costs = _ALGORITHMS.get(algorithm)
    if costs is None:
        return None
    extra_gpus = num_gpus - 1
    cameras = rgb_cameras + depth_cameras
    memory_images = cameras * (1 + _IMAGES_PER_EXTRA_FRAME * (observation_horizon - 1))
    samples = _SAMPLES_PER_RECORDED_SECOND_PER_HZ * dataset_duration_s * frequency_hz
    train_samples = _TRAIN_SHARE * samples
    val_samples = samples - train_samples
    tuned = batch_size is None
    if batch_size is None:
        batch_size = round(
            1 / (costs.batch_size_a + costs.batch_size_b * memory_images)
        )
    batches = math.ceil(math.ceil(train_samples / num_gpus) / batch_size)
    images_per_batch = batch_size * cameras * observation_horizon

    # Every RGB frame is cached as a PNG; bigger multi-GPU nodes are faster.
    rgb_frames = _RGB_FPS * dataset_duration_s * rgb_cameras
    prefetch = 0.00529 * rgb_frames / num_gpus**0.853
    # Assumes the statistics are not cached yet.
    statistics = min(0.306 * num_recordings * cameras, 96.0)
    tuning = costs.tuning_s if tuned else 0.0
    setup = 3.6 if num_gpus == 1 else 3.1 + 6.55 * num_gpus
    batch_s = (
        costs.batch_s
        + costs.batch_s_per_extra_gpu * extra_gpus
        + costs.batch_s_per_image * images_per_batch
    )
    later_epoch = (
        batches * batch_s
        + 2.46
        + 0.000632 * val_samples * memory_images / num_gpus
        + costs.checkpoint_s
    )
    # The first epoch also loads the cached frames, alongside training.
    cache_fill = (
        37.4
        + samples
        * (0.00247 + 0.000170 * frequency_hz + 0.00250 * cameras)
        / num_gpus**0.8
    )
    first_epoch = max(later_epoch, cache_fill)
    rollouts = (epochs // _ROLLOUT_EVERY_EPOCHS) * costs.rollouts_s

    return (
        _FIXED_S
        + prefetch
        + statistics
        + tuning
        + setup
        + first_epoch
        + (epochs - 1) * later_epoch
        + rollouts
    )
