# Training Run Time Model

When a cloud training run starts, `train.py` logs how long it expects the run
to take:

```
[timing] main/estimated_finish: 2027-01-01T14:05:00Z (5218s from now)
```

This page explains the model behind that number: what each term means, the
evidence for its form, and how its coefficients are fitted. To refit the
model after a pipeline change, follow
[training_time_refit.md](training_time_refit.md).

> Code:
> - `neuracore/ml/utils/run_time_estimator.py`: the estimator that runs in
>   `train.py`, with its coefficients hard-coded.
> - `neuracore/ml/utils/run_time_fit_tools.py`: pulls finished runs, fits the
>   coefficients and checks them. Its `estimate()` is the reference form of
>   the model.
> - `neuracore/ml/train.py`: `_log_estimated_finish()` calls the estimator.

## Contents

1. [Summary](#summary)
2. [Key terms](#key-terms)
3. [Where a run's time goes](#where-a-runs-time-goes)
4. [The equation](#the-equation)
5. [The terms, one by one](#the-terms-one-by-one)
6. [How the coefficients are fitted](#how-the-coefficients-are-fitted)
7. [Accuracy and limits](#accuracy-and-limits)
8. [Worked example](#worked-example)
9. [Appendix: log lines the model relies on](#appendix-log-lines-the-model-relies-on)

---

## Summary

- The estimate covers the time from the end of config resolution in
  `train.py` (the `main/resolve_full_config` lap) to the job's end time.
  Queueing, node start-up and container start come before it and are not
  included. See [Backend timing](#backend-timing).
- It needs only what is known at that point: algorithm, GPU count, epochs,
  frequency, recording count, total recorded duration, RGB and depth cameras
  used, observation horizon, and batch size (or `auto`).
- It is a sum of stages. Each stage has a simple formula whose shape comes
  from what the code does, with coefficients fitted to timing logs of real
  runs.
- It assumes real camera footage. Simulated (rendered) footage caches faster,
  so those runs usually finish 5–20% sooner than estimated.
- Fitted on V100 runs of ACT, CNNMLP and DiffusionPolicy. When each run is
  left out of the fit and then estimated, runs on real footage come within
  about 4% on average and 10% at worst.
- Algorithms without fitted costs get no estimate. The function returns
  `None` and nothing is logged.

## Key terms

| Term | Meaning |
|---|---|
| **G** | GPUs the run trains on. |
| **E** | Epochs. |
| **Hz** | Synchronization frequency, the samples per second taken from each recording. |
| **D** | Total recorded duration of the dataset, in seconds. |
| **recordings** | Recordings in the dataset. |
| **cameras** | Distinct RGB cameras plus depth cameras that the run uses, across inputs and outputs. |
| **H** | Observation horizon: frames per camera in each input sample. |
| **N** | Samples: `0.99 · D · Hz`. 90% train, 10% validation. |
| **bs** | Batch size per GPU. |
| **batches** | Training batches per epoch on each GPU: `ceil(ceil(N_train / G) / bs)`. |
| **images per batch** | `bs · cameras · H`. Each sample holds H frames from every camera. |
| **memory images** | `cameras · (1 + 1.3 · (H − 1))`. Images per sample, weighted by the GPU memory each takes; extra frames in the observation window take 1.3 cameras' worth each. |
| **prefetch** | Downloading each recording's videos and caching every frame to disk, before training. |
| **cache fill** | Epoch 1 reads the cached frames for the first time and builds each sample, alongside training. |
| **real / simulated footage** | Camera recordings of the physical world, versus frames rendered by a simulator. |
| **paced run** | A run whose epoch 1 took more than 1.25× a later epoch, so the cache fill rather than training set its pace. |

## Where a run's time goes

A cloud run passes through the backend, Kubernetes and then `train.py`:

```
launch ─► backend API ─► worker ─► Kubernetes job ─► pod on a node ─► train.py
            api_start     worker_start     k8s/*                          main/*
                                                                             │
                                          resolve_full_config ◄──────────────┘
                                                │  estimate logged here
                                                ▼
            sync wait, prefetch, statistics, batch size tuning, training setup,
            epoch 1, later epochs, rollouts, upload waits ─► end of main ─► job end
```

### Backend timing

The backend logs `[timing]` lines for the steps before the pod starts. Their
code lives in the **neuracore_backend** repo:

| Scope | What it times | Where |
|---|---|---|
| `job <id>/api_start/*` | Launch request: validation and GPU check, resolving checkpoint and algorithm, creating the DB record, queuing the start task. | `training_service.py` |
| `job <id>/worker_start/*` | Start task: wait from launch to worker, loading the job, GPU check or requeue, dispatching the dataset sync, building the job config, creating the Kubernetes job. | `training_service.py` |
| `<job name>/k8s/*` | At teardown: job created to pod created, wait for a node, volume attach and image pull, init container, container start, run, and the wait to teardown. | `kubernetes_compute.py` |
| `<job name>/sdk_reinstall/*` | Reinstalling the SDK at container start, when the job asks for a branch. | `kubernetes_compute.py` |

These lines go to the backend's own service logs, not to the job's log
endpoint, so the fit doesn't read them. They explain the gap between launch
and the estimate: about 45 s on a warm node, and 3–7 min when a node had to be
brought up. To estimate a finish time before the pod starts, add that gap to
the launch time.

### `train.py` timing

`train.py` and the trainer log each step with `StepTimer`
(`neuracore/ml/utils/step_timer.py`) at DEBUG level, as
`[timing] <scope>/<step>: <seconds>s`. The scopes are:

- `main/*`: the steps in `main()`, in order.
- `rank0/setup/*`: building the data loaders, model and trainer in each
  process.
- `rank0/epoch<n>/*`: train, checkpoint and artifacts, validate, rollouts and
  progress update for each epoch.
- `rank0/train/*`: all epochs, then the waits for rollout saves, uploads and
  progress updates.

The model maps onto these laps as follows:

| Model term | Measured as |
|---|---|
| sync | `main/wait_for_backend_sync` |
| prefetch | `main/prefetch_recordings` |
| statistics | `main/build_dataset_and_stats` |
| tuning | `main/batch_size_selection` |
| setup | `main/run_training` − `rank0/train/epochs` − `rank0/train/wait_*` |
| first epoch | `rank0/epoch1/total` − `rank0/epoch1/rollouts` |
| later epoch | mean over epochs ≥ 2 of `train` + `validate` + `checkpoint_and_artifacts` + `progress_update` |
| rollouts | mean `rank0/epoch<n>/rollouts` per rollout pass |
| waits | sum of `rank0/train/wait_*` |
| glue | the rest of `main/total` after `resolve_full_config` that no term above covers |
| tail | job `end_time` − time of the `main/total` line |

## The equation

```
remaining = fixed
          + prefetch
          + statistics
          + tuning            (only when the batch size is auto)
          + setup
          + max(later_epoch, cache_fill)        # epoch 1
          + (E − 1) · later_epoch
          + floor(E / 5) · rollout
```

`fixed` is the sum of the sync wait, the upload waits, the glue and the tail.
None of them depends on the run.

## The terms, one by one

Each section gives the formula, why it has that shape, and how its
coefficients are fitted. Current values are in `run_time_estimator.py`.

### 1. Samples and batches

```
N        = 0.99 · D · Hz
N_train  = 0.90 · N,   N_val = N − N_train
batches  = ceil(ceil(N_train / G) / bs)
```

- **Why:** each recording yields about one sample per second per Hz. Real
  datasets measure 0.96–1.01 samples per second per Hz. Simulated datasets
  have measured up to 1.4, which is one reason the estimate runs high for
  them. The train share comes from the recording split.
- **Fitted as:** the samples ratio is the mean of `N / (D · Hz)` over runs on
  real footage. The train share is the mean of `N_train / N` over all runs.
  Both come from the `Created data loaders with …` log line.

### 2. Batch size (when `auto`)

```
1 / bs = a_alg + b_alg · memory_images
memory_images = cameras · (1 + w · (H − 1)),   w ≈ 1.3
```

- **Why:** autotuning picks the largest batch that fits in GPU memory (see
  [batch_size_autotuning.md](batch_size_autotuning.md)). Memory per sample
  grows linearly with images per sample, so
  `bs ≈ free memory / (fixed + per image · images)`, whose reciprocal is
  linear. Each extra frame in the observation window measures at about 1.3
  cameras' worth of memory (`w`).
- **Fitted as:** for each algorithm, least squares of `1/bs` on
  `[1, memory_images]`. `w` is shared across algorithms and found by grid
  search over 0.5–3.0, minimizing the squared log error of `bs`. The samples
  are every autotuned run in the pulled set: the `Optimal batch size per GPU`
  line plus the job's cameras and horizon. This needs no timing logs, so older
  runs count too, as long as they used the current autotuner (use `--since`).

### 3. Prefetch

```
prefetch = c_frame · RGB_frames / G^γ
RGB_frames = 30 · D · RGB cameras        (at estimate time)
```

- **Why:** the frame cache
  (`neuracore/core/data/frame_cache.py`) decodes every RGB video and writes
  each frame as a PNG with `ffmpeg … -compression_level 3`. PNG encoding
  dominates, and its cost depends on image content, not on video bitrate. Real
  footage, with sensor noise and texture, makes PNGs about 7× larger than
  rendered footage and caches about 3.5× slower per frame. On real footage,
  decoding alone took 0.3–0.9 ms per frame, against about 2 ms with the PNG
  write. Depth frames are cached in their own compact format at thousands of
  frames per second per worker, which adds nothing measurable. More GPUs come with more CPU workers, so
  the cache runs faster, but not linearly: `γ ≈ 0.85`.
- **Fitted as:** `γ` is the mean of `log(t_1 / t_G) / log(G)`, where `t_G` is
  the prefetch time on G GPUs, over pairs of runs that cached the same frames
  (same data, cameras and footage) on 1 GPU and on G > 1 GPUs. `c_frame` is the mean of
  `prefetch · G^γ / RGB_frames` per footage type. The mean of per-run ratios
  is least squares on relative error. At fit time, `RGB_frames` is the logged
  frame count (`Cached N camera data files (F frames)`) minus depth frames at
  25 fps.
- **Estimator:** uses the real-footage cost and assumes 30 fps, the rate of
  every real dataset measured.

### 4. Statistics

```
statistics = min(k · recordings · cameras, cap)      (not cached)
statistics ≈ 0.5 s                                     (cached)
```

- **Why:** normalization statistics are computed over every recording and
  data stream, so the time grows with recordings × cameras. Measured times
  level off at a cap (about 96 s) rather than growing without limit.
  Statistics are cached per dataset, cameras and frequency, so a second run on
  the same data skips the work.
- **Fitted as:** a grid search over the cap (40–200 s). For each cap, `k` is
  the median of `statistics / (recordings · cameras)` over runs below it. The
  cap with the least squared error wins. Cached or not comes from the first
  `[cache] dataset_statistics: <status>` line: `complete` means cached.
- **Estimator:** assumes not cached, since at config time it can't know.

### 5. Batch size tuning and setup

```
tuning = t_alg                      (only when the batch size is auto)
setup  = s_1                        (G = 1)
setup  = s_a + s_b · G              (G > 1)
```

- **Why:** tuning runs a fixed number of probe batches, so it's roughly
  constant per algorithm. Setup spawns one process per GPU, and on more than
  one GPU also starts distributed communication, which grows with G.
- **Fitted as:** tuning is the mean per algorithm. Single-GPU setup is a mean;
  multi-GPU setup is least squares on `[1, G]`.

### 6. Later epochs

```
later_epoch = batches · (p_alg + q_alg · (G − 1) + r_alg · bs · cameras · H)
            + v_0 + v_1 · N_val · memory_images / G
            + checkpoint_alg
```

- **Why:** after epoch 1, frames come from the local cache and training is
  compute-bound (data wait is 1–2% of the epoch). Time per batch has a fixed
  part (optimizer step, kernel launches), a part per extra GPU (gradient
  synchronization), and a part per image in the batch (image encoding). 2 or
  more cameras measured 15–35% slower per batch than 1. Validation
  runs forward passes over the validation set, shared across GPUs.
  Checkpointing is a fixed save per epoch.
- **Fitted as:** training is fitted per algorithm with least squares on
  relative error, using columns `[batches, batches·(G−1), batches·bs·cameras·H]`.
  Relative error stops the longest runs from dominating. Using plain
  `cameras · H` for the per-image term fitted better than memory images.
  Validation is least squares over all runs, and checkpoint is the mean per
  algorithm.

### 7. Epoch 1 and the cache fill

```
epoch_1    = max(later_epoch, cache_fill)
cache_fill = f_0 + N · (f_1 + f_2 · Hz + f_img · cameras) / G^δ
```

- **Why:** in epoch 1, data loader workers read the cached frames for each
  sample for the first time and build the sample cache, while the GPU trains.
  If workers keep up, epoch 1 costs the same as a later epoch. If they don't,
  the fill sets the pace. Its cost grows with samples, with images per sample
  and with Hz. The per-image cost fits higher for real footage than for
  simulated footage, so it's fitted per footage type. `δ < 1` because the
  workers scale less than linearly with GPUs.
- **Fitted as:** only on paced runs, whose epoch 1 took more than 1.25× a
  later epoch. It uses relative least squares on
  `[1, N/G^δ, N·Hz/G^δ, N·cameras·real/G^δ, N·cameras·simulated/G^δ]`, with
  `δ` from a grid search over 0.5–1.0.
- **Estimator:** uses the real-footage per-image cost.

### 8. Rollouts

```
rollouts = floor(E / 5) · rollout_alg
```

Validation rollouts run every `validation_rollout_frequency` epochs (5 by
default). The cost per pass is the mean per algorithm. Waiting for rollout
saves at the end of training is part of the fixed upload waits.

### 9. Fixed terms

| Term | What it is | Fitted as |
|---|---|---|
| sync | Waiting for the backend to finish syncing the dataset. Usually done before the pod starts. | median |
| waits | Waiting for rollout saves, uploads and progress updates after the last epoch. | median, completed runs |
| glue | Steps after `resolve_full_config` the model doesn't name (preprocessing, algorithm download, status update), plus the rounding of the epoch terms. | median of the residual, completed runs |
| tail | From the end of `main` to the job's end time: log flushing, the container exiting and the backend marking the job done. | mean, completed runs |

Medians are used where a few runs hit one-off delays.

## How the coefficients are fitted

`run_time_fit_tools.py fit` reads every pulled run, splits them into:

- **timed runs:** batch size `auto`, the `resolve_full_config` lap, a frame
  count, the data loader sizes, and epoch 1 plus at least one later epoch.
  They fit the stage terms. Completed runs also fit setup, waits, glue and
  tail.
- **tuned runs:** any run with an autotuned batch size. They fit the memory
  model.

Then it fits each term separately, as described above, in dependency order:
samples, batch size, prefetch, statistics, constant stages, later epochs,
cache fill and fixed terms. Each term is fitted on its own measured stage time,
not on the run's total. An error in one stage can't hide in another, and a
change to one stage needs only that term refitted.

**Relative least squares.** To fit `y ≈ Σ c_j x_j` on relative error, divide
each row by its `y` and solve `Σ c_j (x_j / y) ≈ 1`. A 10 s miss on a 100 s
stage then weighs the same as a 100 s miss on a 1,000 s stage.

**Grid searches.** The horizon weight `w`, the statistics cap and the
cache-fill GPU exponent `δ` enter non-linearly. Each is chosen by trying a
fixed grid and keeping the value with the least error, with the linear
coefficients refitted at each point.

**Leave-one-out check.** For each completed run, the tool refits on all the
other runs and estimates the one left out, using only what the estimator would
know (real footage, the fitted samples ratio, 30 fps). This measures
the error on an unseen run. A second column uses the run's own footage type,
sample count and frame count to separate model error from what the estimator
can't know.

## Accuracy and limits

With each run left out of the fit:

| Runs | Mean error | Worst error |
|---|---|---|
| Real footage | 4.3% | 9.6% |
| Simulated footage, real assumed | 8.2% | 19.4% (overestimate) |
| All, own footage and data | 3.9% | 13.4% |

Known limits:

- **GPU type.** Every run was on V100. Other GPUs change time per batch and
  batch size, so treat their estimates as rough.
- **Observation horizon above 1.** This rests on one run per algorithm at
  H = 4. Leaving either out overestimates it by 14–15%.
- **Cached statistics.** The estimate assumes statistics are not cached. A run
  that reuses an earlier run's dataset, cameras and frequency finishes about
  1–1.5 min sooner.
- **Simulated footage.** It caches faster than real footage, so those runs
  come in early.
- **Queueing and node start-up.** Not included. See
  [Backend timing](#backend-timing).
- **Algorithms.** Only ACT, CNNMLP and DiffusionPolicy have costs. Others get
  no estimate.

## Worked example

This is a made-up run: ACT, 1 GPU, 10 epochs, 30 Hz, 100 recordings totalling
3,000 s, 2 RGB cameras, H = 1, batch size `auto`.

| Step | Calculation | Result |
|---|---|---|
| Samples | 0.99 · 3000 · 30 | N = 89,100; 80,190 train, 8,910 val |
| Memory images | 2 · (1 + 1.3 · 0) | 2 |
| Batch size | 1 / (0.00262 + 0.00398 · 2) | 95 |
| Batches | ceil(80,190 / 95) | 845 |
| Time per batch | 0.222 + 0.00076 · (95 · 2 · 1) | 0.366 s |
| Later epoch | 845 · 0.366 + (2.46 + 0.000632 · 8,910 · 2) + 2.61 | 326 s |
| Cache fill | 37.4 + 89,100 · (0.00247 + 0.000170 · 30 + 0.00250 · 2) | 1,157 s |
| Epoch 1 | max(326, 1,157) | 1,157 s (paced by the fill) |
| Prefetch | 0.00529 · (30 · 3000 · 2) | 952 s |
| Statistics | min(0.306 · 100 · 2, 96) | 61 s |
| Tuning + setup | 51.1 + 3.6 | 55 s |
| Later epochs | 9 · 326 | 2,933 s |
| Rollouts | 2 · 0.78 | 2 s |
| Fixed | 0.3 + 15.6 + 1.0 + 40.7 | 58 s |
| **Total** | | **5,218 s ≈ 87 min** |

To check it, call
`estimate_remaining_seconds("ACT", 1, 10, 30, 100, 3000, 2)`. It returns
5218.1.

## Appendix: log lines the model relies on

If any of these change, update the patterns at the top of
`run_time_fit_tools.py`.

| Line | Source | Used for |
|---|---|---|
| `[timing] main/<step>: Xs` | `train.py` | stage times, and the timestamp of `resolve_full_config` and `total` |
| `[timing] rank0/epoch<n>/<step>: Xs` | `distributed_trainer.py` | epoch times |
| `[timing] rank0/train/<step>: Xs` | `distributed_trainer.py` | all epochs and the final waits |
| `Autotuning complete. Optimal batch size per GPU: N` | `train.py` | batch size |
| `Cached N camera data files (F frames) …` | `core/data/prefetch.py` | frames cached |
| `Created data loaders with N training samples and M validation …` | `train.py` | sample counts |
| `[cache] dataset_statistics: <status> …` | `core/data/synced_dataset.py` | whether statistics were cached |

The fit also reads these fields from the jobs API: `algorithm`, `num_gpus`,
`gpu_type`, `launch_time`, `end_time`, `algorithm_config` (`epochs`,
`batch_size`, `input_observation_horizon`), `synchronization_details.frequency`,
and the input and output cross-embodiment descriptions (for cameras). From the
datasets API it reads `name`, `num_demonstrations` and
`total_duration_seconds`.
