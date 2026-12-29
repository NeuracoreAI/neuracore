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

Pi0 and Pi0.5 train on multiple GPUs. Seven parameter tensors in each never received a gradient, which made DistributedDataParallel fail: in the VLM's last layer the attention output projection, post-attention norm and MLP, plus the VLM's final norm and the action expert's `lm_head`. Nothing reads their outputs, so they are now frozen. Predictions and checkpoints are unchanged.
