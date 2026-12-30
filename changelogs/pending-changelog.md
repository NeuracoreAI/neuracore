# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

ACT and CNNMLP now default `done_use_proprio` to true, so their done head also reads the current joint positions and gripper opening, not only the images. A model with images as its only input must set `done_use_proprio: false`. Diffusion Policy, Pi0, Pi05 and GR00T keep the default of false.

Algorithm validation now lists the trainable parameters that receive no gradient from the loss, logs them as a warning, and reports them to the backend. They do not fail validation. Multi-GPU training of a custom algorithm then turns on DDP's `find_unused_parameters` only when validation found some; otherwise it keeps the faster default. Before, a custom algorithm with an unused trainable parameter passed validation and then failed multi-GPU training. Algorithms validated before this release count as having none, so they keep today's behaviour until they are re-uploaded. Built-in algorithms are unchanged. `DistributedTrainer` takes a new `find_unused_parameters` argument (default `False`), and under DDP it now detaches the metrics a training step returns.

A local training run now reports itself to Neuracore and takes one compute license of the organization while it trains. It sends its metrics, or an empty report as a heartbeat, every 30 seconds, and reports how it ended. When all compute licenses are in use, the run stops with a `ComputeLicenseError`. While Neuracore cannot be reached, training pauses, and after 5 minutes with no answer the run stops with a `LocalTrainingRunUnreachableError`. A Neuracore server that does not record local runs gives a warning, and the run goes on.

A local training run now registers with Neuracore before data synchronization, so the web app shows the run at once, and a run with no free compute license stops before the synchronization starts. The run sends heartbeats and reports its phase (statistics, batch size tuning, training) while it prepares to train. An algorithm that is not uploaded to Neuracore now fails the run before synchronization.

A local training run that registers again after a lost answer from Neuracore now gets its own training job back, and does not stop with a `ComputeLicenseError` caused by that job.

Dataset import now keeps mapped `JOINT_TARGET_POSITIONS` by default, including when those values match the next step's joint positions. Pass `--skip-joint-targets-matching-next-state` to restore the previous behaviour of omitting those copied targets.

`batch_size: auto` now trains at the largest per-GPU batch that fills 95% of GPU memory after subtracting memory held outside PyTorch. A fixed `batch_size` is accepted or rejected against that same target. Multi-GPU jobs recheck the chosen size under DistributedDataParallel, and the result is cached for the same GPU, model, and config.

Batch-size probes now count allocator retries only after warmup, rebuild the optimizer for every probe so Adam state is created at the probed batch size, and run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The batch-size cache key includes that allocator setting.
