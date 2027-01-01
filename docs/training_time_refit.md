# Refitting the Training Run Time Model

This page covers updating the run time estimator after the training pipeline
changes. It is written so that a person or an agent can follow it step by
step. For what each term means and why it has its form, see
[training_time_model.md](training_time_model.md).

> Code:
> - `neuracore/ml/utils/run_time_fit_tools.py`: `pull`, `fit`, `check-sdk`,
>   `stages`.
> - `neuracore/ml/utils/run_time_estimator.py`: the estimator, with
>   hard-coded coefficients.
> - `neuracore/ml/train.py`: `_log_estimated_finish()`, called right after the
>   `resolve_full_config` lap.

## Contents

1. [Do you need to refit?](#do-you-need-to-refit)
2. [Before you start](#before-you-start)
3. [Step 1: plan the runs](#step-1-plan-the-runs)
4. [Step 2: pull the runs](#step-2-pull-the-runs)
5. [Step 3: fit](#step-3-fit)
6. [Step 4: update the estimator](#step-4-update-the-estimator)
7. [Step 5: check the estimator against the fit](#step-5-check-the-estimator-against-the-fit)
8. [Step 6: update the docs](#step-6-update-the-docs)
9. [Changing the model itself](#changing-the-model-itself)
10. [Troubleshooting](#troubleshooting)
11. [Checklist](#checklist)

---

## Do you need to refit?

Every cloud run logs its estimate:

```
[timing] main/estimated_finish: <UTC time> (<seconds>s from now)
```

To see whether the shipped model still holds, pull a few recent completed runs
(step 2), fit them (step 3), and run `stages`. The `logged` column compares
each run's logged estimate with its actual remaining time. If it stays within
about 10%, no refit is needed.

When it doesn't, the other columns show which stage moved. This table lists
which terms a change is likely to affect:

| Change | Terms to refit |
|---|---|
| Frame caching (`core/data/frame_cache.py`, `core/data/prefetch.py`): format, compression, worker count | prefetch, cache fill |
| Sample building or data loaders (`core/data/synced_recording.py`, the dataset classes, loader workers) | cache fill, maybe later epochs |
| Statistics (`core/data/synced_dataset.py`, or the backend's statistics job) | statistics |
| Batch size autotuning (`ml/trainers/batch_autotuner.py`) | batch size, tuning |
| An algorithm's model code | that algorithm's batch size, time per batch, checkpoint and rollouts |
| The epoch loop, validation, checkpointing or rollouts (`ml/trainers/distributed_trainer.py`) | later epochs, rollouts, waits |
| A new or removed step in `train.py` after `resolve_full_config` | glue if small; otherwise a new term (see [Changing the model itself](#changing-the-model-itself)) |
| Moving the estimate to another point in `train.py` | every term before the new point; update `LAPS_BEFORE_ESTIMATE` |
| A changed log message that the tool parses | none, but update the patterns at the top of `run_time_fit_tools.py` |
| A different GPU type or node shape | every compute term (see [Changing the model itself](#changing-the-model-itself)) |
| Job teardown or log streaming in the backend | tail |

Changes that come before `resolve_full_config` don't affect the estimate. That
includes queueing, node start-up, image pull and anything in the backend
before the pod runs.

## Before you start

- **Environment.** Install the SDK with its ML extras and work from the repo
  root. The commands below are
  `python -m neuracore.ml.utils.run_time_fit_tools <command> …`.
- **Login and org.** `pull` uses your saved login and current org. Set
  `NEURACORE_ORG_ID` to pull from a different org without changing your saved
  one. Set `NEURACORE_API_URL` to use a backend other than production.
- **Where to keep data.** Pick a run directory outside the repo, such as
  `~/run-time-fit/`. Pulled jobs, datasets, logs and fit outputs hold org
  data. **Never commit them.**
- **Only fitted values go in the repo.** Coefficients, and error figures
  aggregated over runs, belong in the code and docs. Job IDs, org IDs and
  dataset names don't.

## Step 1: plan the runs

Each term needs runs that vary what it depends on. If you only changed a few
terms, you need only the runs for those terms. Still pull some runs of every
kind, because `fit` refits everything together.

General rules:

- **Batch size `auto`.** Timed runs must tune their batch size.
- **At least 5 epochs.** The fit needs epoch 1 plus later epochs, and a
  rollout pass runs at epoch 5. One epoch tells it nothing about later epochs.
- **Real camera footage.** This is what the estimator assumes. Simulated runs
  still help every term except prefetch and the cache fill's real-footage
  cost.
- **One GPU type per fit.** Pass `--gpu-type` if it isn't the default V100.
- **ACT and DiffusionPolicy don't accept depth inputs.** Only CNNMLP can
  exercise depth cameras.
- **Cancelled and failed runs.** They still count for terms they completed, if
  they finished epoch 2. They don't count for setup, waits, glue or tail.

What each term needs:

| Term | Runs that vary |
|---|---|
| Batch size | 1–4 cameras and H = 1 and H > 1, per algorithm. Any autotuned run counts, even one cancelled after tuning. `pull --all-completed` collects the org's past runs too. |
| Prefetch | The same dataset and cameras on 1 GPU and on 2 or 4 GPUs, for the GPU exponent. Real-footage runs with different frame counts (recorded duration × RGB cameras), for the per-frame cost. |
| Statistics | New combinations of dataset, cameras and Hz, so the statistics aren't cached, spanning recordings × cameras below and above the cap. A repeat of an earlier combination measures the cached case. |
| Time per batch | At least 3 runs per algorithm (the term has 3 coefficients), varying dataset size, GPUs (1 and 2+), cameras and H. |
| Cache fill | Runs where epoch 1 is slow: many samples, several cameras, real footage. Include a spread of Hz (such as 10, 20 and 40) and 1 to 4 GPUs. |
| Setup | 1, 2 and 4 GPUs. |
| Rollouts, waits, glue, tail | Any completed run. |

The current fit used this reference design, 34 timed runs, all at 20 Hz
unless noted:

- **Per algorithm, on simulated datasets of 100, 200, 300 and 400
  recordings (1 camera, 5 epochs):**
  - each size on 1 GPU;
  - the largest on 2 and 4 GPUs;
  - a repeat of the 200-recording run, for cached statistics.
- **Frequency and epochs:** CNNMLP at 10 Hz and 40 Hz, and DiffusionPolicy at
  10 epochs.
- **Real footage:**
  - three longer runs (15–25 epochs, 2–4 GPUs), one on each of three
    datasets;
  - ACT with 1, 2 and 3 cameras on one of those datasets;
  - CNNMLP with 2 RGB cameras, with and without 2 depth cameras, on another.
- **Observation horizon:** ACT and DiffusionPolicy at H = 4 on a simulated
  dataset (2 cameras, 4 GPUs, 50 epochs).
- **Batch sizes:** every autotuned run in the org since the current autotuner
  shipped.

Coverage is thinnest at H > 1, on real footage, and at more than one camera
on simulated footage, so favour new runs there.

Launch runs a few at a time, so they don't compete for the backend or for
nodes. Note each job ID.

## Step 2: pull the runs

```bash
python -m neuracore.ml.utils.run_time_fit_tools pull ~/run-time-fit JOB_ID [JOB_ID ...]
# Optionally, every completed ACT, CNNMLP and DiffusionPolicy run in the org,
# for batch sizes:
python -m neuracore.ml.utils.run_time_fit_tools pull ~/run-time-fit --all-completed
```

Each job gets a folder, `~/run-time-fit/<job id>/`, holding `job.json`,
`dataset.json` and `logs.jsonl`. Pulling a job again overwrites its folder.
Requests run one at a time.

Pull only finished jobs. A running job has partial logs and no end time.

## Step 3: fit

```bash
python -m neuracore.ml.utils.run_time_fit_tools fit ~/run-time-fit \
    --simulated-dataset <name prefix> [--simulated-dataset <name prefix> ...] \
    [--since YYYY-MM-DD] [--gpu-type NVIDIA_TESLA_V100]
```

- `--simulated-dataset` marks rendered footage by dataset name prefix. Every
  other dataset is treated as real footage. Getting this wrong skews the
  prefetch and cache-fill costs.
- `--since` drops runs launched before a date. Use the date of the pipeline
  change, so runs from before it don't mix with runs after it.

The command writes `coefficients.json` and `leave_one_out.csv` to the run
directory, and prints:

1. **Values for `run_time_estimator.py`**, each named after where it goes in
   the estimator.
2. **A leave-one-out table.** Each completed run is estimated by a fit that
   excluded it. It shows the actual and estimated remaining time, the error
   with real footage assumed, the error with the run's own footage and data,
   and the actual and predicted batch size.
3. **Error summaries** for real footage, simulated footage and all runs on
   their own data.
4. **PASS or FAIL.** Real footage must average at most **5%** error, with no
   run over **10%**. The exit code is 0 on pass and 1 on fail.

### If the fit fails

Run `stages` to see which stage is off:

```bash
python -m neuracore.ml.utils.run_time_fit_tools stages ~/run-time-fit \
    --simulated-dataset <name prefix> ...
```

Each cell is `estimate / measured − 1` for one stage of one run. The
estimates use the run's own footage, samples and statistics cache, so a large
error there points at the model, not at what the estimator can't know. The
last row gives the mean error per stage. Rollouts and the fixed terms are a
few seconds each, so large percentages there matter little. Look at the
stages that take the most time.

Then:

- **One stage is off for one kind of run** (say, prefetch on 4 GPUs): add
  runs of that kind (step 1). Also check those runs' logs for retries or
  errors in that stage.
- **One stage is off across the board:** the pipeline changed that stage. Use
  `--since` to drop runs from before the change, and make sure enough runs
  after it cover the term.
- **Errors don't follow the formula's shape:** the term's form needs to
  change. See [Changing the model itself](#changing-the-model-itself).

Don't loosen the pass criteria to make a fit pass.

## Step 4: update the estimator

Copy the printed values into `run_time_estimator.py`. Three significant
figures is enough.

| Printed name | Where it goes |
|---|---|
| `_SAMPLES_PER_RECORDED_SECOND_PER_HZ`, `_TRAIN_SHARE`, `_IMAGES_PER_EXTRA_FRAME` | the module constant of that name |
| `_FIXED_S: …` (4 values) | `_FIXED_S = sync + upload waits + glue + tail` |
| `<Algorithm>.<field>` | that field of the algorithm's `_AlgorithmCosts` in `_ALGORITHMS` |
| `prefetch: …` | `prefetch = <s per RGB frame> * rgb_frames / num_gpus**<GPU exponent>` |
| `statistics: …` | `statistics = min(<s per recording per camera> * num_recordings * cameras, <cap>)` |
| `setup: …` | `setup = <1 GPU> if num_gpus == 1 else <constant> + <per GPU> * num_gpus` |
| `later_epoch: validation …` | the two validation numbers in `later_epoch` |
| `cache_fill: …` | `cache_fill = <constant> + samples * (<per sample> + <per sample per Hz> * frequency_hz + <per sample per camera> * cameras) / num_gpus**<GPU exponent>` |

Also update the module docstring: the range of runs the fit covers
(algorithms, recordings, cameras, GPUs, horizons, Hz, epochs) and the
leave-one-out accuracy on real footage.

## Step 5: check the estimator against the fit

```bash
python -m neuracore.ml.utils.run_time_fit_tools check-sdk ~/run-time-fit \
    --simulated-dataset <name prefix> ...
```

This runs `estimate_remaining_seconds()` from `run_time_estimator.py` and the
fit's own `estimate()` on every timed run. Both get only what's known at
launch: real footage, statistics not cached, batch size tuned. They must agree
within **1%** on every run.

The two hold the same model twice: full-precision coefficients in
`coefficients.json`, and rounded, hand-copied ones in the estimator. This
check catches:

- a value copied into the wrong place or mistyped;
- a formula in the estimator that no longer matches `estimate()`, after one
  was edited without the other;
- an algorithm the fit covers but the estimator doesn't.

Rounding to three significant figures gives differences well under 1%.
Anything larger means a real mismatch. If the fit passed step 3 and this
check passes, the shipped estimator is as accurate as the fit.

Then run the repo's checks on the changed files:
`pre-commit run --files neuracore/ml/utils/run_time_estimator.py …`.

## Step 6: update the docs

In [training_time_model.md](training_time_model.md), update:

- the **accuracy table**, from the fit's error summaries;
- the **known limits**;
- the **worked example**, if a coefficient it uses changed. Recompute it and
  check it against `estimate_remaining_seconds(…)`;
- any **term** whose form changed.

If the run plan changed, update the reference design in this page.

## Changing the model itself

When refitting isn't enough, for example because `train.py` gains a long new
step, change the model in this order. Keep the fit tool and the estimator in
step.

1. **Time the step.** Add a `timer.lap("<step>")` in `train.py` (or an
   `epoch_timer` / `run_timer` lap in the trainer), so it appears as
   `[timing] main/<step>: Xs`.
2. **Read it.** In `read_run()`, put it in `run.stage`. If it's part of
   `main`, it also leaves the glue, since glue is the residual. Subtract it in
   the `modelled` sum.
3. **Fit it.** In `fit()`, add a block with the simplest form that follows
   what the code does: a constant, a rate × count, or a capped rate. Fit on
   relative error where runs span a wide range.
4. **Estimate it.** Add the term to `estimate()` and `measured_stages()`, and
   to `sdk_values()` so `fit` prints it.
5. **Ship it.** Add the same term to `estimate_remaining_seconds()`, then run
   steps 3–6 above.
6. **Explain it.** Add a section to the model doc.

Special cases:

- **A new algorithm.** Nothing changes in the code if its name is in
  `ALGORITHMS` in the fit tool. Add it there, fit it with at least 3 timed
  runs plus autotuned batch sizes across cameras and horizons, and add an
  `_AlgorithmCosts` row to `_ALGORITHMS` in the estimator, keyed by its class
  name. Until then, runs with it log no estimate.
- **Moving the estimate.** If `_log_estimated_finish()` moves to a later
  point in `train.py`, update `LAPS_BEFORE_ESTIMATE` and the `main/*` lap that
  `read_run()` takes the start time from, and drop the terms now before it.
- **Another GPU type.** The estimator has one set of costs. Fit the new type
  separately with `--gpu-type`. To ship both, key `_ALGORITHMS` and the GPU
  terms by GPU type, and pass the type to `estimate_remaining_seconds()` from
  `train.py`.

## Troubleshooting

| Message or symptom | Cause and fix |
|---|---|
| `No timed <gpu> runs in <dir>` | No pulled run has full timing logs on that GPU type. Check `--gpu-type` and `--since`, and that the runs used batch size `auto` and finished epoch 2. |
| `Prefetch needs the same data and cameras run on 1 GPU and on more.` | Add a pair of runs on the same dataset and cameras, one on 1 GPU and one on 2+ GPUs. |
| `Need at least one completed run and one run on real footage.` | Pull a completed run, or check that `--simulated-dataset` doesn't match every dataset. |
| `Statistics need at least one run without a cache.` | Every run reused cached statistics. Launch one on a new dataset, cameras and Hz combination. |
| A run is missing from the leave-one-out table | It didn't finish: it has no `main/total` line or no `end_time`. It still counts for the stage terms it reached. |
| Predicted batch sizes are far off | The autotuner changed. Pass `--since` with the date it changed, so older batch sizes drop out. |
| `check-sdk` shows the same offset on every run | A shared constant is wrong, such as `_FIXED_S` or `_TRAIN_SHARE`. |
| `check-sdk` is off for one algorithm only | A wrong value in that algorithm's `_AlgorithmCosts`. |
| `pull` fails with a version mismatch | The installed SDK is older than the server accepts. Install this repo's version. |

## Checklist

1. [ ] Decide which terms changed (see [Do you need to refit?](#do-you-need-to-refit)).
2. [ ] Launch runs that cover those terms, following the rules in step 1.
3. [ ] `pull` them, plus `--all-completed` if batch sizes need refreshing, into
   a directory outside the repo.
4. [ ] Run `fit` with `--simulated-dataset` for every rendered dataset, and
   `--since` if the pipeline changed. It must print PASS.
5. [ ] Copy the printed values into `run_time_estimator.py`, and update its
   docstring.
6. [ ] Run `check-sdk`. It must print PASS.
7. [ ] Update [training_time_model.md](training_time_model.md).
8. [ ] Run pre-commit on the changed files. Commit no run data, job IDs, org
   IDs or dataset names.
