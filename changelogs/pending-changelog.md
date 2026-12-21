# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

ACT and CNNMLP now default `done_use_proprio` to true, so their done head also reads the current joint positions and gripper opening, not only the images. A model with images as its only input must set `done_use_proprio: false`. Diffusion Policy, Pi0, Pi05 and GR00T keep the default of false.
