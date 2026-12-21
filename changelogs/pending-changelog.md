# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Training can now learn a done flag on datasets that never logged one. Set `synthesize_done_tail_s` (for example `0.5`) and each episode is extended after synchronization by that many seconds of its last frame, labelled done. The last real frame is labelled done too, and every earlier frame not done. The setting is ignored, with a warning, when the dataset already logs DONE, and the run fails before fetching data if the algorithm cannot output DONE.

Algorithm validation now lists the trainable parameters that receive no gradient from the loss, logs them as a warning, and reports them to the backend. They do not fail validation. Multi-GPU training of a custom algorithm then turns on DDP's `find_unused_parameters` only when validation found some; otherwise it keeps the faster default. Before, a custom algorithm with an unused trainable parameter passed validation and then failed multi-GPU training. Algorithms validated before this release count as having none, so they keep today's behaviour until they are re-uploaded. Built-in algorithms are unchanged. `DistributedTrainer` takes a new `find_unused_parameters` argument (default `False`), and under DDP it now detaches the metrics a training step returns.
