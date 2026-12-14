# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Training can now learn a done flag on datasets that never logged one. Set `synthesize_done_tail_s` (for example `0.5`) and each episode is extended after synchronization by that many seconds of its last frame, labelled done. The last real frame is labelled done too, and every earlier frame not done. The setting is ignored, with a warning, when the dataset already logs DONE, and the run fails before fetching data if the algorithm cannot output DONE.

Multi-GPU training now fails on the first step, with a readable error, when an algorithm has trainable parameters that do not contribute to the loss. The error names those parameters. Before, DDP failed on the second step with "Expected to have finished reduction in the prior iteration" and listed the parameters by index only. Single-GPU runs log the same list as a warning and keep training. To fix it, set `requires_grad=False` on those parameters or remove them from the model.

Algorithm validation now fails when a trainable parameter does not contribute to the loss, and lists those parameters by name. Such algorithms used to pass validation and then fail on the second step of multi-GPU training. Pi0 and Pi05 now freeze the weights that never contributed to their loss: the end of the last VLM layer, the VLM's final norm and the action expert's unused `lm_head`. Pretrained checkpoints still load, and both models can now train on multiple GPUs.
