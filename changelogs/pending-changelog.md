# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Training can now learn a done flag on datasets that never logged one. Set `synthesize_done_tail_s` (for example `0.5`) and each episode is extended after synchronization by that many seconds of its last frame, labelled done. The last real frame is labelled done too, and every earlier frame not done. The setting is ignored, with a warning, when the dataset already logs DONE, and the run fails before fetching data if the algorithm cannot output DONE.

A local training run now reports itself to Neuracore and takes one compute license of the organization while it trains. It sends its metrics, or an empty report as a heartbeat, every 30 seconds, and reports how it ended. When all compute licenses are in use, the run stops with a `ComputeLicenseError`. While Neuracore cannot be reached, training pauses, and after 5 minutes with no answer the run stops with a `LocalTrainingRunUnreachableError`. A Neuracore server that does not record local runs gives a warning, and the run goes on.
