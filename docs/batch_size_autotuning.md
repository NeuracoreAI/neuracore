# Automatic Batch-Size Tuning

When you set `batch_size: auto` in the training config, Neuracore picks the
largest per-GPU batch that fills the shared memory target, then trains at that
size. A fixed `batch_size` is accepted or rejected with the same target.

> Code: `neuracore/ml/trainers/batch_autotuner.py` — entry point
> `find_optimal_batch_size(...)`.

## Summary

GPU memory during training is close to a straight line:

```
peak(batch) ≈ fixed + per_sample × batch
```

`fixed` is weights, optimizer state, and the CUDA context. `per_sample` is the
extra memory for one more item in the batch. Probes at batch sizes 8 and 16
cancel `fixed`, because it is present in both measurements:

```
per_sample = (peak(16) − peak(8)) / 8
```

The tuner then chooses the batch that fills one budget:

```
budget = 0.95 × total_VRAM − memory_outside_pytorch
```

Memory outside PyTorch is whatever the driver and other processes hold beyond
the PyTorch caching allocator. There is no second shrink of the batch.

One subprocess builds the model once and runs every single-GPU probe, so an
out-of-memory error in a probe does not kill the parent. Each probe builds a
fresh optimizer, so Adam state is created on the warmup step at the probed
batch size, matching a fresh training process. A probe counts as a fit only
when it avoids an out-of-memory error, the caching allocator does not retry
during the measured steps, and the peak reserved memory stays within the
budget. Retries during warmup do not count: that step builds Adam state and
other one-off allocations that later steps reuse. If the worker crashes,
tuning raises instead of treating the crash as "batch too big".

After warmup the probe releases cached blocks (`torch.cuda.empty_cache()`)
before it resets the peak counter. The reset starts the peak from the memory
reserved at that moment, so without the release the "peak" would be warmup's
high-water mark. That mark includes one-off first-step workspaces, which a
fresh process creates at the probed batch and a reused worker created at
batch 8, so the same batch would measure higher in a fixed-batch check than
during the search. Each probe also logs peak allocated memory and the reserved
memory right after warmup, so the two numbers can be compared.

Training sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` so reserved
memory stays close to allocated memory and depends less on allocation
history. The batch-size cache key includes that allocator setting.

Multi-GPU jobs take that candidate and run it again under
DistributedDataParallel: three optimizer steps on every GPU, with
`all_reduce(MAX)` of an out-of-memory flag so the ranks agree. If that probe
does not fit, the same process group bisects down to the last size that does.

The chosen size is cached per GPU, model, config, and CUDA allocator
setting under `~/.neuracore/training/batch_size_cache`.

## The algorithm

1. **Probe 8 and 16** (one warmup step, then two measured steps). If that pair
   does not fit in `[min_batch_size, max_batch_size]`, probe the two smallest
   distinct sizes that do. If only one size is legal, probe it and stop.
2. **If the smaller probe does not fit**, bisect down to `min_batch_size`. If
   `min_batch_size` does not fit, raise `OutOfMemoryError`.
3. **Predict** the batch that fills the budget from the slope between the two
   probes. A slope that does not increase probes `max_batch_size` and bisects
   if that probe does not fit.
4. **Confirm** the prediction with one probe. If it fits, that is the
   candidate. If it does not, bisect between the last size that fit and the
   failed size.
5. **On more than one GPU**, repeat the candidate under DDP for three steps. If
   any rank runs out of memory, retries an allocation after warmup, or exceeds
   the budget,
   bisect inside that process group. The probe uses port `12356` so training
   can still open its process group on `12355`.

A fixed batch size uses the same fit rule. On more than one GPU it must also
pass the DDP probe. The check does not bisect: the requested size is accepted
or rejected.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `min_batch_size` | `2` | Smallest allowed batch. Also the floor of the search. |
| `max_batch_size` | `len(train_dataset)` | Upper clamp. |
| Memory target | `0.95` | Fraction of VRAM in the budget, before subtracting non-PyTorch memory. |
| Calibration probes | `8` and `16` | The two sizes whose difference is the per-sample cost. |
| Warmup / measured steps | `1` / `2` | Steps before the peak is read, then steps that are measured. |
| DDP steps | `3` | Optimizer steps in the multi-GPU check. |

Override `min_batch_size` / `max_batch_size` in the training config, or set a
fixed `batch_size: <N>` to skip the search. The fixed value is still checked
against the same budget.

## Edge cases

- **`min_batch_size` does not fit** → `OutOfMemoryError`. The model cannot train
  on this GPU.
- **Batch 8 does not fit** → bisect between `min_batch_size` and 8.
- **Flat memory** (slope ≤ 0) → probe `max_batch_size`, then bisect if needed.
- **Allocator retries after warmup** → the probe does not fit, even if it
  returned. Retries during warmup are ignored.
- **Worker crash** → raise. The search does not step down.
- **RAM** is still checked. A host-memory failure counts as not fitting.

## Worked example

Pi0 on a 40 GB A100, about 16 GB of fixed memory and 245 MB per sample.
Outside-PyTorch memory is treated as zero here, so the budget is
`0.95 × 40 GB = 38 GB`.

```
probe 8   → 16 GB + 8 × 245 MB ≈ 17.96 GB
probe 16  → 16 GB + 16 × 245 MB ≈ 19.92 GB
per sample = 245 MB
predicted  = 8 + (38 GB − 17.96 GB) / 245 MB ≈ 90
```

A confirming probe at that size is the chosen batch, about 38 GB of the 40 GB
GPU. The previous tuner multiplied a fitting batch by 0.6 and, on these
numbers, trained near batch 43 (about 27 GB). Copying the new result into
`batch_size` passes validation, because validation uses this same 38 GB budget.
