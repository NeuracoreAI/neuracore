"""Refit the training run-time estimator from the timing logs of finished runs.

The estimator in ``run_time_estimator.py`` predicts how long a cloud training
run has left once train.py has resolved its config. Its coefficients come from
this module. See docs/training_time_model.md for the math and
docs/training_time_refit.md for the step-by-step procedure.

Commands (run from the repo root, logged in to the org that ran the jobs):

    # 1. Download each job's details, dataset and logs into RUN_DIR.
    python -m neuracore.ml.utils.run_time_fit_tools pull RUN_DIR JOB_ID [JOB_ID ...]
    python -m neuracore.ml.utils.run_time_fit_tools pull RUN_DIR --all-completed

    # 2. Fit the coefficients and check them by leaving each run out.
    python -m neuracore.ml.utils.run_time_fit_tools fit RUN_DIR \
        [--simulated-dataset NAME_PREFIX ...] [--since YYYY-MM-DD]

    # 3. After copying the new values into run_time_estimator.py, check that it
    #    matches the fit.
    python -m neuracore.ml.utils.run_time_fit_tools check-sdk RUN_DIR \
        [--simulated-dataset NAME_PREFIX ...] [--since YYYY-MM-DD]

    # Any time: compare each stage's measured time with a fit's estimate, and
    # the estimate each run logged with its actual time. Use it to find which
    # term a pipeline change has broken.
    python -m neuracore.ml.utils.run_time_fit_tools stages RUN_DIR \
        [--coefficients FILE] [--simulated-dataset NAME_PREFIX ...]

RUN_DIR holds one folder per job: job.json, dataset.json and logs.jsonl. Keep it
outside the repo; it holds org data.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# cspell:ignore lstsq rcond

# ---------------------------------------------------------------------------
# Constants. Each one is a fact about the pipeline, not a fitted value.
# ---------------------------------------------------------------------------

# Algorithms whose batch size tuning and per-batch costs are fitted.
ALGORITHMS = ("ACT", "CNNMLP", "DiffusionPolicy")
# Default GPU type; every run in one fit must share a GPU type.
DEFAULT_GPU_TYPE = "NVIDIA_TESLA_V100"
# Rollouts run every this many epochs (validation_rollout_frequency default).
ROLLOUT_EVERY_EPOCHS = 5
# Recording rates. RGB is what real datasets record at; the estimator has no
# per-dataset rate, so it assumes this one. Depth frames are subtracted from the
# logged frame count to leave the RGB frames.
RGB_FPS = 30
DEPTH_FPS = 25
# Epoch 1 is "paced by the cache fill" when it takes this much longer than a
# later epoch. Only those runs fit the cache-fill term.
PACED_EPOCH_RATIO = 1.25
# Search grids for the non-linear parameters.
HORIZON_WEIGHT_GRID = np.linspace(0.5, 3.0, 26)
STATISTICS_CAP_GRID = np.linspace(40, 200, 161)
FILL_GPU_EXPONENT_GRID = np.linspace(0.5, 1.0, 26)
# A refit ships only if leave-one-out errors on real footage are within these.
MAX_MEAN_ERROR = 0.05
MAX_WORST_ERROR = 0.10
# The SDK estimator must agree with the fit within this on every run.
MAX_SDK_DIFFERENCE = 0.01

# The main/* laps before the estimate is logged; they are not part of it.
LAPS_BEFORE_ESTIMATE = (
    "install_requirements_and_resolve_config",
    "login_and_setup",
    "get_dataset",
    "resolve_full_config",
)
LATER_EPOCH_LAPS = ("train", "validate", "checkpoint_and_artifacts", "progress_update")

# Log lines read from each run.
TIMING_LINE = re.compile(r"\[timing\] (?P<scope>[\w/]+): (?P<seconds>-?[\d.]+)s\b")
BATCH_SIZE_LINE = re.compile(r"Optimal batch size per GPU: (\d+)")
CACHED_FRAMES_LINE = re.compile(r"Cached \d+ camera data files \((\d+) frames\)")
DATA_LOADERS_LINE = re.compile(
    r"Created data loaders with (\d+) training samples and (\d+) validation"
)
STATISTICS_LINE = re.compile(r"\[cache\] dataset_statistics: (\w+)")
LOGGED_ESTIMATE_LINE = re.compile(r"main/estimated_finish: \S+ \((\d+)s from now\)")


# ---------------------------------------------------------------------------
# pull: download jobs from the API
# ---------------------------------------------------------------------------


def pull(run_dir: Path, job_ids: list[str], all_completed: bool) -> None:
    """Save each job's details, dataset and logs under run_dir/<job id>/.

    Uses the logged-in user and current org (NEURACORE_ORG_ID overrides it).
    Requests run one at a time so a large pull does not load the API.
    """
    import neuracore as nc
    from neuracore.core.auth import get_auth
    from neuracore.core.config.get_current_org import get_current_org
    from neuracore.core.const import API_URL
    from neuracore.core.utils.http_session import thread_local_session

    nc.login()
    org_id = get_current_org()
    session, headers = thread_local_session(), get_auth().get_headers()

    def get(path: str) -> Any:
        response = session.get(
            f"{API_URL}/org/{org_id}/{path}", headers=headers, timeout=300
        )
        response.raise_for_status()
        return response.json()

    if all_completed:
        job_ids += [
            job["id"]
            for job in get("training/jobs")
            if job["status"] == "COMPLETED" and job["algorithm"] in ALGORITHMS
        ]
    datasets: dict[str, Any] = {}
    for number, job_id in enumerate(dict.fromkeys(job_ids), 1):
        job = get(f"training/jobs/{job_id}")
        dataset_id = job["dataset_id"]
        if dataset_id not in datasets:
            datasets[dataset_id] = get(f"datasets/{dataset_id}")
        logs = get(f"training/jobs/{job_id}/logs").get("logs") or []
        logs.sort(key=lambda entry: entry.get("timestamp") or 0)

        folder = run_dir / job_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "job.json").write_text(json.dumps(job, indent=1))
        (folder / "dataset.json").write_text(json.dumps(datasets[dataset_id], indent=1))
        with open(folder / "logs.jsonl", "w") as f:
            for entry in logs:
                line = {k: entry.get(k) for k in ("timestamp", "severity", "message")}
                f.write(json.dumps(line) + "\n")
        print(f"{number}/{len(job_ids)} {job.get('name') or job_id}: {len(logs)} lines")


# ---------------------------------------------------------------------------
# Reading a pulled run
# ---------------------------------------------------------------------------


@dataclass
class Run:
    """What one job tells the fit.

    Inputs are known when the estimate is logged. Measurements come from the
    timing logs; they are None for a run that did not reach that stage.
    """

    job_id: str
    name: str
    launched: float
    gpu_type: str
    # Inputs
    algorithm: str
    gpus: int
    epochs: int
    frequency_hz: float
    recordings: int
    duration_s: float
    rgb_cameras: int
    depth_cameras: int
    horizon: int
    dataset_name: str
    real_footage: bool = True
    # Measurements
    batch_size: int = 0  # 0 until the tuning line is read
    timed: bool = False  # has the timing laps the stage terms need
    complete: bool = False  # ran to the end, so whole-run terms can use it
    statistics_cached: bool = False
    rgb_frames: float = 0.0
    train_samples: int = 0
    val_samples: int = 0
    stage: dict[str, float] = field(default_factory=dict)
    remaining_s: float | None = None  # what the estimate predicts
    logged_estimate_s: float | None = None  # the estimate train.py logged

    @property
    def cameras(self) -> int:
        """RGB plus depth cameras."""
        return self.rgb_cameras + self.depth_cameras

    @property
    def samples(self) -> int:
        """Train plus validation samples."""
        return self.train_samples + self.val_samples

    @property
    def batches(self) -> int:
        """Training batches per epoch on each GPU."""
        assert self.batch_size
        return math.ceil(math.ceil(self.train_samples / self.gpus) / self.batch_size)


def camera_count(job: dict, data_type: str) -> int:
    """Distinct cameras of one type across the job's inputs and outputs."""
    names: set[str] = set()
    for side in (
        "input_cross_embodiment_description",
        "output_cross_embodiment_description",
    ):
        for robot in (job.get(side) or {}).values():
            names |= set((robot.get(data_type) or {}).values())
    return len(names)


def read_run(folder: Path, simulated_prefixes: tuple[str, ...]) -> Run:
    """Build a Run from a folder written by pull."""
    job = json.loads((folder / "job.json").read_text())
    dataset = json.loads((folder / "dataset.json").read_text())
    config = job.get("algorithm_config") or {}
    run = Run(
        job_id=job["id"],
        name=job.get("name") or job["id"],
        launched=job.get("launch_time") or 0.0,
        gpu_type=job.get("gpu_type") or "",
        algorithm=job["algorithm"],
        gpus=job["num_gpus"],
        epochs=config.get("epochs") or 0,
        frequency_hz=(job.get("synchronization_details") or {}).get("frequency") or 0,
        recordings=dataset.get("num_demonstrations") or 0,
        duration_s=dataset.get("total_duration_seconds") or 0.0,
        rgb_cameras=camera_count(job, "RGB_IMAGES"),
        depth_cameras=camera_count(job, "DEPTH_IMAGES"),
        horizon=config.get("input_observation_horizon") or 1,
        dataset_name=dataset.get("name") or "",
    )
    run.real_footage = not run.dataset_name.startswith(simulated_prefixes)
    if str(config.get("batch_size", "")).lower() != "auto":
        return run  # a fixed batch size says nothing about tuning

    main: dict[str, float] = {}
    train: dict[str, float] = {}
    epochs: dict[int, dict[str, float]] = {}
    estimate_logged_at = main_ended_at = None
    frames = None
    statistics_status = None
    for line in open(folder / "logs.jsonl"):
        entry = json.loads(line)
        message, timestamp = entry.get("message") or "", entry.get("timestamp")
        if match := BATCH_SIZE_LINE.search(message):
            run.batch_size = int(match[1])
        elif match := CACHED_FRAMES_LINE.search(message):
            frames = int(match[1])
        elif (match := DATA_LOADERS_LINE.search(message)) and not run.train_samples:
            run.train_samples, run.val_samples = int(match[1]), int(match[2])
        elif match := LOGGED_ESTIMATE_LINE.search(message):
            run.logged_estimate_s = float(match[1])
        elif (match := STATISTICS_LINE.search(message)) and statistics_status is None:
            statistics_status = match[1]
        elif match := TIMING_LINE.search(message):
            parts, seconds = match["scope"].split("/"), float(match["seconds"])
            if parts[0] == "main" and len(parts) == 2:
                main[parts[1]] = seconds
                if parts[1] == "resolve_full_config":
                    estimate_logged_at = timestamp
                elif parts[1] == "total":
                    main_ended_at = timestamp
            elif parts[0] == "rank0" and len(parts) == 3 and parts[1] == "train":
                train[parts[2]] = seconds
            elif (
                parts[0] == "rank0" and len(parts) == 3 and parts[1].startswith("epoch")
            ):
                epochs.setdefault(int(parts[1][5:]), {})[parts[2]] = seconds

    later = [n for n in epochs if n > 1 and "total" in epochs[n]]
    needed = ("prefetch_recordings", "build_dataset_and_stats", "batch_size_selection")
    run.timed = bool(
        estimate_logged_at
        and frames
        and run.batch_size
        and run.train_samples
        and 1 in epochs
        and "total" in epochs[1]
        and later
        and all(lap in main for lap in needed)
    )
    if not run.timed:
        return run
    assert frames is not None and estimate_logged_at is not None

    # Statistics are cached when an earlier run used the same data, cameras
    # and frequency. A run without the line is treated as not cached.
    run.statistics_cached = statistics_status == "complete"
    run.rgb_frames = frames - DEPTH_FPS * run.duration_s * run.depth_cameras
    later_epoch_parts = {
        lap: statistics.mean(epochs[n].get(lap, 0.0) for n in later)
        for lap in LATER_EPOCH_LAPS
    }
    rollout_passes = max(max(epochs) // ROLLOUT_EVERY_EPOCHS, 1)
    s = run.stage
    s["sync"] = main.get("wait_for_backend_sync", 0.0)
    s["prefetch"] = main["prefetch_recordings"]
    s["statistics"] = main["build_dataset_and_stats"]
    s["tuning"] = main["batch_size_selection"]
    s["later_epoch"] = sum(later_epoch_parts.values())
    s["later_epoch_train"] = later_epoch_parts["train"]
    s["later_epoch_validate"] = later_epoch_parts["validate"]
    s["later_epoch_checkpoint"] = later_epoch_parts["checkpoint_and_artifacts"]
    s["first_epoch"] = epochs[1]["total"] - epochs[1].get("rollouts", 0.0)
    s["rollout"] = sum(e.get("rollouts", 0.0) for e in epochs.values()) / rollout_passes

    run.complete = bool(
        "run_training" in main
        and "total" in main
        and "epochs" in train
        and job.get("end_time")
        and main_ended_at
    )
    if run.complete:
        s["waits"] = sum(v for lap, v in train.items() if lap.startswith("wait_"))
        s["setup"] = main["run_training"] - train["epochs"] - s["waits"]
        s["tail"] = job["end_time"] - main_ended_at
        modelled = (
            s["sync"]
            + s["prefetch"]
            + s["statistics"]
            + s["tuning"]
            + s["setup"]
            + s["waits"]
            + s["first_epoch"]
            + (run.epochs - 1) * s["later_epoch"]
            + (run.epochs // ROLLOUT_EVERY_EPOCHS) * s["rollout"]
        )
        after_estimate = main["total"] - sum(main[lap] for lap in LAPS_BEFORE_ESTIMATE)
        s["glue"] = after_estimate - modelled
        run.remaining_s = job["end_time"] - estimate_logged_at
    return run


def read_runs(
    run_dir: Path, simulated_prefixes: tuple[str, ...], gpu_type: str, since: float
) -> tuple[list[Run], list[Run]]:
    """Return (timed runs, runs with a tuned batch size) that suit the fit."""
    timed, tuned = [], []
    for folder in sorted(p for p in run_dir.iterdir() if (p / "job.json").exists()):
        run = read_run(folder, simulated_prefixes)
        if run.gpu_type != gpu_type or run.launched < since:
            continue
        if run.algorithm not in ALGORITHMS or not run.batch_size:
            continue
        tuned.append(run)
        if run.timed:
            timed.append(run)
    return timed, tuned


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


def memory_images(cameras: int, horizon: int, horizon_weight: float) -> float:
    """Images per sample, weighted by the GPU memory each takes.

    Extra frames in the observation window cost horizon_weight cameras each.
    """
    return cameras * (1 + horizon_weight * (horizon - 1))


def least_squares(
    rows: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[float]:
    """Ordinary least squares."""
    solution = np.linalg.lstsq(
        np.array(rows, float), np.array(targets, float), rcond=None
    )
    return solution[0].tolist()


def relative_least_squares(
    rows: Sequence[Sequence[float]], targets: Sequence[float]
) -> list[float]:
    """Least squares on relative error, so long and short runs count equally."""
    return least_squares(
        [[x / y for x in row] for row, y in zip(rows, targets)], [1.0] * len(targets)
    )


def fit_batch_size(runs: list[Run]) -> dict:
    """Per algorithm, 1 / batch size = alpha + beta * memory images.

    The horizon weight is shared by all algorithms and picked by grid search
    on the log error of the batch size.
    """
    best: tuple[float, float, dict] | None = None
    for weight in HORIZON_WEIGHT_GRID:
        error, per_algorithm = 0.0, {}
        for algorithm in sorted({r.algorithm for r in runs}):
            group = [r for r in runs if r.algorithm == algorithm]
            images = [memory_images(r.cameras, r.horizon, weight) for r in group]
            alpha, beta = least_squares(
                [[1, k] for k in images], [1 / r.batch_size for r in group]
            )
            per_algorithm[algorithm] = {"alpha": alpha, "beta": beta}
            error += sum(
                (math.log(alpha + beta * k) + math.log(r.batch_size)) ** 2
                for k, r in zip(images, group)
            )
        if best is None or error < best[0]:
            best = (error, float(weight), per_algorithm)
    assert best is not None
    return {"horizon_weight": best[1], "per_algorithm": best[2]}


def predict_batch_size(c: dict, algorithm: str, cameras: int, horizon: int) -> int:
    """The batch size tuning is expected to pick."""
    p = c["batch_size"]["per_algorithm"][algorithm]
    images = memory_images(cameras, horizon, c["batch_size"]["horizon_weight"])
    return max(1, round(1 / (p["alpha"] + p["beta"] * images)))


def fit(runs: list[Run], tuned: list[Run]) -> dict:
    """Fit every coefficient. See docs/training_time_model.md for each term.

    Args:
        runs: Timed runs. Stage terms use all of them; whole-run terms
            (setup, waits, glue, tail) only those that completed.
        tuned: Runs with an autotuned batch size, for the memory model.
    """
    done = [r for r in runs if r.complete]
    real = [r for r in runs if r.real_footage]
    if not done or not real:
        sys.exit("Need at least one completed run and one run on real footage.")
    algorithms = sorted({r.algorithm for r in runs})
    c: dict[str, Any] = {}

    # Samples per recorded second per Hz, and the train share of samples.
    c["samples_per_second_per_hz"] = statistics.mean(
        r.samples / (r.duration_s * r.frequency_hz) for r in real
    )
    c["train_share"] = statistics.mean(r.train_samples / r.samples for r in runs)
    c["batch_size"] = fit_batch_size(tuned)

    # Prefetch: every RGB frame is cached as a PNG, at a per-frame cost that
    # depends on the footage, spread over G^gamma. gamma comes from the same
    # frames cached on 1 GPU and on more.
    by_data: dict[tuple, dict[int, list[float]]] = {}
    for r in runs:
        key = (round(r.rgb_frames), r.real_footage)
        by_data.setdefault(key, {}).setdefault(r.gpus, []).append(r.stage["prefetch"])
    exponents = [
        math.log(statistics.mean(times[1]) / statistics.mean(t)) / math.log(gpus)
        for times in by_data.values()
        if 1 in times
        for gpus, t in times.items()
        if gpus > 1
    ]
    if not exponents:
        sys.exit("Prefetch needs the same data and cameras run on 1 GPU and on more.")
    gamma = statistics.mean(exponents)
    c["prefetch"] = {"gpu_exponent": gamma}
    for label, footage in (("s_per_real_frame", True), ("s_per_sim_frame", False)):
        ratios = [
            r.stage["prefetch"] * r.gpus**gamma / r.rgb_frames
            for r in runs
            if r.real_footage == footage
        ]
        c["prefetch"][label] = statistics.mean(ratios) if ratios else None

    # Statistics when not cached: min(k * recordings * cameras, cap). Grid
    # over the cap; k is the median rate of runs under it.
    uncached = [r for r in runs if not r.statistics_cached]
    best_cap: tuple[float, float, float] | None = None
    for cap in STATISTICS_CAP_GRID:
        under = [r for r in uncached if r.stage["statistics"] < cap]
        if not under:
            continue
        k = statistics.median(
            r.stage["statistics"] / (r.recordings * r.cameras) for r in under
        )
        error = sum(
            (min(k * r.recordings * r.cameras, cap) - r.stage["statistics"]) ** 2
            for r in uncached
        )
        if best_cap is None or error < best_cap[0]:
            best_cap = (error, k, float(cap))
    assert best_cap is not None, "Statistics need at least one run without a cache."
    cached = [r.stage["statistics"] for r in runs if r.statistics_cached]
    c["statistics"] = {
        "s_per_recording_camera": best_cap[1],
        "cap_s": best_cap[2],
        "cached_s": statistics.mean(cached) if cached else None,
    }

    # Constant stages.
    c["sync_s"] = statistics.median(r.stage["sync"] for r in runs)
    c["tuning_s"] = {
        a: statistics.mean(r.stage["tuning"] for r in runs if r.algorithm == a)
        for a in algorithms
    }
    one_gpu = [r.stage["setup"] for r in done if r.gpus == 1]
    multi_gpu = [r for r in done if r.gpus > 1]
    c["setup"] = {"one_gpu_s": statistics.mean(one_gpu)}
    c["setup"]["multi_gpu_s"], c["setup"]["multi_gpu_s_per_gpu"] = least_squares(
        [[1, r.gpus] for r in multi_gpu], [r.stage["setup"] for r in multi_gpu]
    )

    # Later epochs. Training: batches x (per batch + per extra GPU + per image
    # in the batch), per algorithm.
    c["batch"] = {}
    for a in algorithms:
        group = [r for r in runs if r.algorithm == a]
        rows = [
            [
                r.batches,
                r.batches * (r.gpus - 1),
                r.batches * r.batch_size * r.cameras * r.horizon,
            ]
            for r in group
        ]
        coefficients = relative_least_squares(
            rows, [r.stage["later_epoch_train"] for r in group]
        )
        c["batch"][a] = dict(
            zip(("s_per_batch", "s_per_extra_gpu", "s_per_image"), coefficients)
        )
    weight = c["batch_size"]["horizon_weight"]
    c["validation"] = dict(
        zip(
            ("s", "s_per_image"),
            least_squares(
                [
                    [
                        1,
                        r.val_samples
                        * memory_images(r.cameras, r.horizon, weight)
                        / r.gpus,
                    ]
                    for r in runs
                ],
                [r.stage["later_epoch_validate"] for r in runs],
            ),
        )
    )
    c["checkpoint_s"] = {
        a: statistics.mean(
            r.stage["later_epoch_checkpoint"] for r in runs if r.algorithm == a
        )
        for a in algorithms
    }
    c["rollout_s"] = {
        a: statistics.mean(r.stage["rollout"] for r in runs if r.algorithm == a)
        for a in algorithms
    }

    # Epoch 1 = max(later epoch, cache fill). The fill is fitted on the runs
    # it paced: a + N * (b + c*Hz + cameras * per-image cost) / G^delta, with
    # delta by grid search.
    paced = [
        r
        for r in runs
        if r.stage["first_epoch"] > PACED_EPOCH_RATIO * r.stage["later_epoch"]
    ]
    best_fill: tuple[float, float, list[float]] | None = None
    for delta in FILL_GPU_EXPONENT_GRID:
        rows = [
            [
                1,
                r.samples / r.gpus**delta,
                r.samples * r.frequency_hz / r.gpus**delta,
                r.samples * r.cameras * r.real_footage / r.gpus**delta,
                r.samples * r.cameras * (not r.real_footage) / r.gpus**delta,
            ]
            for r in paced
        ]
        targets = [r.stage["first_epoch"] for r in paced]
        coefficients = relative_least_squares(rows, targets)
        error = sum(
            (np.dot(coefficients, row) / y - 1) ** 2 for row, y in zip(rows, targets)
        )
        if best_fill is None or error < best_fill[0]:
            best_fill = (error, float(delta), coefficients)
    assert best_fill is not None
    c["cache_fill"] = dict(
        zip(
            (
                "s",
                "s_per_sample",
                "s_per_sample_hz",
                "s_per_real_image",
                "s_per_sim_image",
            ),
            best_fill[2],
        ),
        gpu_exponent=best_fill[1],
        paced_runs=len(paced),
    )

    # Whole-run terms, from completed runs.
    c["waits_s"] = statistics.median(r.stage["waits"] for r in done)
    c["glue_s"] = statistics.median(r.stage["glue"] for r in done)
    c["tail_s"] = statistics.mean(r.stage["tail"] for r in done)
    return c


def estimate(
    c: dict,
    run: Run,
    assume_real_footage: bool = True,
    assume_uncached_statistics: bool = False,
) -> dict[str, float]:
    """Seconds per stage for a run, using only what is known at launch.

    With assume_real_footage=False, the run's own footage type, sample ratio
    and frame count are used instead, to test the model apart from what the
    estimator cannot know.
    """
    real = assume_real_footage or run.real_footage
    G, H, cameras = run.gpus, run.horizon, run.cameras
    if assume_real_footage:
        samples = c["samples_per_second_per_hz"] * run.duration_s * run.frequency_hz
        rgb_frames = RGB_FPS * run.duration_s * run.rgb_cameras
    else:
        samples, rgb_frames = run.samples, run.rgb_frames
    train_samples = samples * c["train_share"]
    val_samples = samples - train_samples
    batch_size = predict_batch_size(c, run.algorithm, cameras, H)
    batches = math.ceil(math.ceil(train_samples / G) / batch_size)
    weight = c["batch_size"]["horizon_weight"]
    b, v, p, f, st = (
        c["batch"][run.algorithm],
        c["validation"],
        c["prefetch"],
        c["cache_fill"],
        c["statistics"],
    )

    later_epoch = (
        batches
        * (
            b["s_per_batch"]
            + b["s_per_extra_gpu"] * (G - 1)
            + b["s_per_image"] * batch_size * cameras * H
        )
        + v["s"]
        + v["s_per_image"] * val_samples * memory_images(cameras, H, weight) / G
        + c["checkpoint_s"][run.algorithm]
    )
    cache_fill = (
        f["s"]
        + samples
        * (
            f["s_per_sample"]
            + f["s_per_sample_hz"] * run.frequency_hz
            + cameras * f["s_per_real_image" if real else "s_per_sim_image"]
        )
        / G ** f["gpu_exponent"]
    )
    statistics_cached = run.statistics_cached and not assume_uncached_statistics
    return {
        "sync": c["sync_s"],
        "prefetch": p["s_per_real_frame" if real else "s_per_sim_frame"]
        * rgb_frames
        / G ** p["gpu_exponent"],
        "statistics": (
            st["cached_s"]
            if statistics_cached
            else min(
                st["s_per_recording_camera"] * run.recordings * cameras, st["cap_s"]
            )
        ),
        "tuning": c["tuning_s"][run.algorithm],
        "setup": (
            c["setup"]["one_gpu_s"]
            if G == 1
            else c["setup"]["multi_gpu_s"] + c["setup"]["multi_gpu_s_per_gpu"] * G
        ),
        "first_epoch": max(later_epoch, cache_fill),
        "later_epochs": (run.epochs - 1) * later_epoch,
        "rollouts": (run.epochs // ROLLOUT_EVERY_EPOCHS)
        * c["rollout_s"][run.algorithm],
        "waits": c["waits_s"],
        "glue": c["glue_s"],
        "tail": c["tail_s"],
    }


# ---------------------------------------------------------------------------
# fit: fit, leave one out, report
# ---------------------------------------------------------------------------


def error_summary(errors: list[float]) -> str:
    """Count, mean and worst absolute error."""
    if not errors:
        return "no runs"
    absolute = [abs(e) for e in errors]
    mean, worst = statistics.mean(absolute), max(absolute)
    return f"n={len(errors):2}  mean {mean:5.1%}  worst {worst:5.1%}"


def sdk_values(c: dict) -> list[tuple[str, float]]:
    """Each value run_time_estimator.py hard-codes, named by where it goes."""
    p, st, s, v, f = (
        c["prefetch"],
        c["statistics"],
        c["setup"],
        c["validation"],
        c["cache_fill"],
    )
    values = [
        ("_SAMPLES_PER_RECORDED_SECOND_PER_HZ", c["samples_per_second_per_hz"]),
        ("_TRAIN_SHARE", c["train_share"]),
        ("_IMAGES_PER_EXTRA_FRAME", c["batch_size"]["horizon_weight"]),
        ("_FIXED_S: sync wait", c["sync_s"]),
        ("_FIXED_S: upload waits", c["waits_s"]),
        ("_FIXED_S: untimed steps (glue)", c["glue_s"]),
        ("_FIXED_S: wait for the job to end (tail)", c["tail_s"]),
        ("prefetch: s per RGB frame", p["s_per_real_frame"]),
        ("prefetch: GPU exponent", p["gpu_exponent"]),
        ("statistics: s per recording per camera", st["s_per_recording_camera"]),
        ("statistics: cap", st["cap_s"]),
        ("setup: 1 GPU", s["one_gpu_s"]),
        ("setup: 2+ GPUs, constant", s["multi_gpu_s"]),
        ("setup: 2+ GPUs, per GPU", s["multi_gpu_s_per_gpu"]),
        ("later_epoch: validation constant", v["s"]),
        ("later_epoch: validation per image", v["s_per_image"]),
        ("cache_fill: constant", f["s"]),
        ("cache_fill: per sample", f["s_per_sample"]),
        ("cache_fill: per sample per Hz", f["s_per_sample_hz"]),
        ("cache_fill: per sample per camera", f["s_per_real_image"]),
        ("cache_fill: GPU exponent", f["gpu_exponent"]),
    ]
    for a, b in c["batch"].items():
        memory = c["batch_size"]["per_algorithm"][a]
        values += [
            (f"{a}.batch_size_a", memory["alpha"]),
            (f"{a}.batch_size_b", memory["beta"]),
            (f"{a}.tuning_s", c["tuning_s"][a]),
            (f"{a}.batch_s", b["s_per_batch"]),
            (f"{a}.batch_s_per_extra_gpu", b["s_per_extra_gpu"]),
            (f"{a}.batch_s_per_image", b["s_per_image"]),
            (f"{a}.checkpoint_s", c["checkpoint_s"][a]),
            (f"{a}.rollouts_s", c["rollout_s"][a]),
        ]
    return values


def run_fit(run_dir: Path, runs: list[Run], tuned: list[Run]) -> bool:
    """Fit, write the coefficients, and print the leave-one-out check."""
    c = fit(runs, tuned)
    (run_dir / "coefficients.json").write_text(json.dumps(c, indent=1))
    print(f"Fitted on {len(runs)} timed runs and {len(tuned)} tuned batch sizes.")
    print(f"Coefficients: {run_dir / 'coefficients.json'}\n")
    print("Values for run_time_estimator.py (3 significant figures is enough):")
    for name, value in sdk_values(c):
        print(f"  {name:44} {value:.4g}")

    print("\nLeaving each run out of the fit. Seconds from the estimate to the end;")
    print("'own data' uses the run's footage type, sample count and frames.")
    header = ("actual", "estimate", "error", "own data", "bs", "bs est")
    print(f"{'run':36}" + "".join(f"{h:>10}" for h in header))
    rows = []
    for r in [r for r in runs if r.complete]:
        c_without = fit(
            [x for x in runs if x is not r], [x for x in tuned if x is not r]
        )
        assumed = sum(estimate(c_without, r).values())
        own = sum(estimate(c_without, r, assume_real_footage=False).values())
        assert r.remaining_s is not None
        rows.append((r, assumed / r.remaining_s - 1, own / r.remaining_s - 1))
        footage = "" if r.real_footage else " (sim)"
        predicted_batch_size = predict_batch_size(
            c_without, r.algorithm, r.cameras, r.horizon
        )
        print(
            f"{(r.name + footage)[:36]:36}{r.remaining_s:10.0f}{assumed:10.0f}"
            f"{assumed / r.remaining_s - 1:+10.1%}{own / r.remaining_s - 1:+10.1%}"
            f"{r.batch_size:10}{predicted_batch_size:10}"
        )
    real_errors = [e for r, e, _ in rows if r.real_footage]
    simulated_errors = [e for r, e, _ in rows if not r.real_footage]
    print("\nErrors:")
    print(f"  real footage         {error_summary(real_errors)}")
    print(f"  simulated footage    {error_summary(simulated_errors)}")
    print(f"  all, own data        {error_summary([e for _, _, e in rows])}")

    mean_error = statistics.mean(abs(e) for e in real_errors)
    worst_error = max(abs(e) for e in real_errors)
    passed = mean_error <= MAX_MEAN_ERROR and worst_error <= MAX_WORST_ERROR
    print(
        f"\n{'PASS' if passed else 'FAIL'}: real footage needs mean <= "
        f"{MAX_MEAN_ERROR:.0%} and worst <= {MAX_WORST_ERROR:.0%}."
    )
    with open(run_dir / "leave_one_out.csv", "w") as f:
        f.write("job_id,name,real_footage,actual_s,error_real_assumed,error_own_data\n")
        for r, assumed_error, own_error in rows:
            f.write(
                f"{r.job_id},{r.name},{r.real_footage},{r.remaining_s:.0f},"
                f"{assumed_error:.4f},{own_error:.4f}\n"
            )
    return passed


# ---------------------------------------------------------------------------
# check-sdk: compare run_time_estimator.py with the fit
# ---------------------------------------------------------------------------


def check_sdk(run_dir: Path, runs: list[Run]) -> bool:
    """Compare the SDK estimator with the fit on every timed run.

    Both get only what is known at launch: real footage, statistics not
    cached, batch size tuned. The SDK holds rounded, hand-copied values, so
    small differences are expected; a larger one means a value was copied
    wrongly or the two formulas have drifted apart.
    """
    from neuracore.ml.utils.run_time_estimator import estimate_remaining_seconds

    c = json.loads((run_dir / "coefficients.json").read_text())
    worst = 0.0
    print(f"{'run':36}{'fit':>8}{'sdk':>8}{'diff':>8}")
    for r in runs:
        fitted = sum(estimate(c, r, assume_uncached_statistics=True).values())
        sdk = estimate_remaining_seconds(
            algorithm=r.algorithm,
            num_gpus=r.gpus,
            epochs=r.epochs,
            frequency_hz=r.frequency_hz,
            num_recordings=r.recordings,
            dataset_duration_s=r.duration_s,
            rgb_cameras=r.rgb_cameras,
            depth_cameras=r.depth_cameras,
            observation_horizon=r.horizon,
        )
        if sdk is None:
            print(f"{r.name[:36]:36}  the SDK has no costs for {r.algorithm}")
            worst = math.inf
            continue
        difference = sdk / fitted - 1
        worst = max(worst, abs(difference))
        print(f"{r.name[:36]:36}{fitted:8.0f}{sdk:8.0f}{difference:+8.2%}")
    passed = worst <= MAX_SDK_DIFFERENCE
    print(
        f"\n{'PASS' if passed else 'FAIL'}: largest difference {worst:.2%}, "
        f"allowed {MAX_SDK_DIFFERENCE:.0%}."
    )
    return passed


# ---------------------------------------------------------------------------
# stages: measured against estimated, stage by stage
# ---------------------------------------------------------------------------


def measured_stages(run: Run) -> dict[str, float]:
    """A completed run's measured time per stage, keyed like estimate()."""
    s = run.stage
    return {
        "sync": s["sync"],
        "prefetch": s["prefetch"],
        "statistics": s["statistics"],
        "tuning": s["tuning"],
        "setup": s["setup"],
        "first_epoch": s["first_epoch"],
        "later_epochs": (run.epochs - 1) * s["later_epoch"],
        "rollouts": (run.epochs // ROLLOUT_EVERY_EPOCHS) * s["rollout"],
        "waits": s["waits"],
        "glue": s["glue"],
        "tail": s["tail"],
    }


def compare_stages(runs: list[Run], coefficients: Path) -> bool:
    """Print estimate / measured - 1 per stage, for each completed run.

    Estimates use each run's own footage, sample count, frames and statistics
    cache, so a large error points at the model rather than at what the
    estimator can't know. The last column is the estimate train.py logged,
    against the actual remaining time, where the run logged one.
    """
    c = json.loads(coefficients.read_text())
    columns: tuple[str, ...] = ("prefetch", "statistics", "tuning", "setup")
    columns += ("first_epoch",)
    columns += ("later_epochs", "rollouts", "fixed", "total", "logged")
    print(f"{'run':36}" + "".join(f"{name[:11]:>12}" for name in columns))
    errors: dict[str, list[float]] = {name: [] for name in columns}
    for r in [r for r in runs if r.complete]:
        assert r.remaining_s is not None
        estimated = estimate(c, r, assume_real_footage=False)
        measured = measured_stages(r)
        fixed = ("sync", "waits", "glue", "tail")
        for parts in (estimated, measured):
            parts["fixed"] = sum(parts.pop(name) for name in fixed)
            parts["total"] = sum(parts.values())
        cells = ""
        for name in columns:
            if name == "logged":
                if r.logged_estimate_s is None:
                    cells += f"{'-':>12}"
                    continue
                error = r.logged_estimate_s / r.remaining_s - 1
            elif measured[name] <= 0:
                cells += f"{'-':>12}"
                continue
            else:
                error = estimated[name] / measured[name] - 1
            errors[name].append(abs(error))
            cells += f"{error:+12.0%}"
        print(f"{r.name[:36]:36}{cells}")
    means = "".join(
        f"{statistics.mean(e):12.0%}" if e else f"{'-':>12}" for e in errors.values()
    )
    print(f"{'mean |error|':36}{means}")
    return True


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse the command line and run a command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    pull_parser = commands.add_parser("pull", help="download jobs, datasets and logs")
    pull_parser.add_argument("run_dir", type=Path)
    pull_parser.add_argument("job_ids", nargs="*", help="training job IDs")
    pull_parser.add_argument(
        "--all-completed",
        action="store_true",
        help="also pull every completed ACT, CNNMLP and DiffusionPolicy job in the org",
    )

    for name, help_text in (
        ("fit", "fit the coefficients and check them by leaving each run out"),
        ("check-sdk", "compare run_time_estimator.py with the fitted coefficients"),
        ("stages", "compare each stage's measured time with a fit's estimate"),
    ):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("run_dir", type=Path)
        p.add_argument(
            "--simulated-dataset",
            action="append",
            default=[],
            metavar="NAME_PREFIX",
            help="datasets of rendered footage, by name prefix; repeat for more",
        )
        p.add_argument("--gpu-type", default=DEFAULT_GPU_TYPE)
        p.add_argument(
            "--since",
            default="1970-01-01",
            help="ignore runs launched before this date (UTC), such as before "
            "a pipeline change",
        )
        if name == "stages":
            p.add_argument(
                "--coefficients",
                type=Path,
                help="a fit's coefficients.json (default: RUN_DIR/coefficients.json)",
            )

    args = parser.parse_args()
    if args.command == "pull":
        if not args.job_ids and not args.all_completed:
            parser.error("give job IDs or --all-completed")
        pull(args.run_dir, list(args.job_ids), args.all_completed)
        return

    since = (
        datetime.strptime(args.since, "%Y-%m-%d")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )
    runs, tuned = read_runs(
        args.run_dir, tuple(args.simulated_dataset), args.gpu_type, since
    )
    if not runs:
        sys.exit(f"No timed {args.gpu_type} runs in {args.run_dir}.")
    if args.command == "fit":
        passed = run_fit(args.run_dir, runs, tuned)
    elif args.command == "check-sdk":
        passed = check_sdk(args.run_dir, runs)
    else:
        coefficients = args.coefficients or args.run_dir / "coefficients.json"
        passed = compare_stages(runs, coefficients)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
