# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Training can now learn a done flag on datasets that never logged one. Set `synthesize_done_tail_s` (for example `0.5`) and each episode is extended after synchronization by that many seconds of its last frame, labelled done. The last real frame is labelled done too, and every earlier frame not done. The setting is ignored, with a warning, when the dataset already logs DONE, and the run fails before fetching data if the algorithm cannot output DONE.

Local training runs now report themselves to Neuracore so they count against the organization's compute licences. A run registers when it logs its first metrics and sends a heartbeat with its metrics every 10 seconds. Training pauses while the Neuracore server cannot be reached, and stops with a `ComputeLicenceError` when every licence is in use.

A local training run with a Hydra `algorithm` is recorded under the uploaded algorithm with the same class name, and stops at its first metrics when no such algorithm is uploaded.
