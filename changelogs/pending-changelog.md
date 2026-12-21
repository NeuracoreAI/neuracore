# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Training can now learn a done flag on datasets that never logged one. Set `synthesize_done_tail_s` (for example `0.5`) and each episode is extended after synchronization by that many seconds of its last frame, labelled done. The last real frame is labelled done too, and every earlier frame not done. The setting is ignored, with a warning, when the dataset already logs DONE, and the run fails before fetching data if the algorithm cannot output DONE.

Pi0.5 trains on multiple GPUs. Seven parameter tensors never received a gradient, which made DistributedDataParallel fail: in the VLM's last layer the attention output projection, post-attention norm and MLP, plus the VLM's final norm and the action expert's `lm_head`. Nothing reads their outputs, so they are now frozen. Predictions and checkpoints are unchanged.
