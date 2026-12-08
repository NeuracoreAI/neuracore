# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

Breaking change: `recording.set_status` and `RecordingStatus` are removed, and recording metadata has no `status` or `qa_flag_reasons`. Use `recording.add_tag("flagged")` and `recording.remove_tag("flagged")` to flag and unflag a recording, and `recording.tags` to read its user and QA tags. This release needs `neuracore_types` 17.

The `StopRecording` message to the data daemon carries a list of user tag names. This is an internal change: no public function uses it yet, and the SDK and the daemon must be the same version.

The data daemon keeps the tag names of a stop in its state store and sends them in the `/recording/stop` request, also after an offline period or a restart. A stop without tags sends the same request as before.

`nc.stop_recording` takes an optional `tags` list of user tag names, so a script tags a recording when it stops it. The names are normalized like `recording.add_tag`, and a name given twice gives one tag. An invalid name raises `ValueError` and the recording does not stop. The tags also reach a recording that was made offline.

The dataset importer records each import in an import session on the backend. An import now needs a backend that supports import sessions, so it no longer runs offline or against an older backend; a `--dry-run` creates no import session. Running the same import again resumes it from the backend's progress, skipping episodes that are saved or still uploading, and reports how many are saved, uploading and left to import. The importer no longer keeps an import session file on the local machine. An import started with an earlier release does not resume: the importer ignores the completed file that release kept, so import those episodes again into a new dataset. `--new-session LABEL` starts a new session for episodes that were imported before. `--random-sample` picks episodes at random from across the dataset instead of a block of consecutive episodes, and picks the same episodes on a rerun. An MCAP file without messages, or an RLDS/TFDS episode without steps, now fails instead of being saved as an empty recording.

Breaking change: `nc.connect_robot` raises `ValidationError` if the URDF has a visual mesh that is not STL or DAE, because the web viewer shows only these formats. The error lists each unsupported mesh file. Convert these meshes to STL or DAE before you connect the robot.

Resuming a multi-GPU training job downloads the checkpoint on rank 0 only, then the other ranks load that local file, so they cannot truncate it while another rank is reading it.

v2 uploads are behind the `NEURACORE_UPLOAD_V2` environment variable, default off. With `NEURACORE_UPLOAD_V2=true`, the data daemon and the training, endpoint and algorithm uploads use S3 multipart uploads through the backend's v2 upload routes. Otherwise they use the resumable uploads as before. The client completes each v2 upload with a presigned URL, compares the CRC32C of the object with its own, and uploads the file again if they differ. The data daemon reads the variable when it starts. It keeps the ETag of each part in its SQLite database, so after a restart it does not send a saved part again. A trace finishes with the protocol it registered with. `UploadStorageMixin` handlers implement `_upload_start_url` for v2 uploads, next to `_get_upload_url`.

`nc.login()` no longer fails when the Neuracore server cannot be reached: it warns and continues offline, using the saved API key without checking it, and saves the given key only when none is saved. Authenticated requests to the server then raise `ServerUnreachableError`, a subclass of `AuthenticationError`. `nc.stop_recording(wait=True)` while offline stops the recording and raises `ServerUnreachableError` straight away instead of waiting.

`nc.create_dataset` now goes through the data daemon, online or offline, and returns straight away: the daemon has the server find or create the dataset in the background. `nc.get_dataset` still asks the server directly, so after an offline login it raises `DatasetError`; use `nc.create_dataset` to record into a dataset offline. The server id of a dataset selected through the daemon is fetched when it is first read, which waits for the server, as passing `wait=True` does: that raises the server's refusal (`DatasetError`), or `ServerUnreachableError` while offline. Offline, this needs an organization saved by an earlier `neuracore select-org`.

`nc.connect_robot` now goes through the data daemon, online or offline, and returns straight away: the daemon has the server register the robot instance, and upload its description if the server needs it, in the background. Several processes connecting the same robot instance share it, and record it with no network connection. The robot's server id is fetched when it is first read, which waits for the server, as passing `wait=True` does: that raises `RobotArchivedError` for an archived robot, `RobotError` for another refusal, or `ServerUnreachableError` while offline. Live data streaming starts once the server has registered the robot, if it does within 10 minutes of connecting. Offline, this needs an organization saved by an earlier `neuracore select-org`. `nc.start_recording` refuses a robot and a dataset in different organizations.

The first `nc.connect_robot`, `nc.create_dataset` or `nc.start_recording` in each process now warns about anything that keeps recordings from uploading: no API key saved, no organization selected, an archived robot, a rejected API key, an account that cannot record in the organization a robot or dataset is in, a dataset name taken, robots, datasets and recordings the server refused, and recordings kept on the machine because the server cannot be reached. Nothing is shown when nothing is wrong. `neuracore data-daemon status` now also shows whether the daemon can reach the server, the recordings still to upload and the same problems.

A recording that can never upload is now deleted from the machine within 7 days of the data daemon finding it, instead of being kept until `neuracore data-daemon reset`. That covers recordings whose upload or registration failed for good, whose recording the server no longer holds, and whose robot or dataset the server refused. Until then, the warning and `neuracore data-daemon status` say when each will be deleted. Robots and datasets the daemon keeps for recordings are deleted once nothing has used them for 7 days. A script that still holds one after that gets an error from `nc.start_recording` telling it to connect the robot or select the dataset again.

`NeuracoreModel` has helpers for models that predict the episode done flag (`DataType.DONE`), so a custom algorithm can add a done head without reimplementing it. `_done_pos_weight` checks the dataset has one done flag and returns the class-balanced BCE weight, capped at `MAX_DONE_POS_WEIGHT`. `_done_loss_and_metrics` returns the masked BCE on the current step and its accuracy, precision and recall. `_done_proprio_slices` and `_done_proprio_features` select the joint and gripper state a done head reads. `DataType.DONE` is now last in the default output order.

The data daemon holds the recordings of a robot instance that the backend refuses because the organization has reached its plan's robot instance limit (HTTP 406 `ROBOT_INSTANCE_LIMIT_REACHED`). It keeps them on this machine, tells you to archive a robot instance you no longer use, and registers the instance once capacity is free. `nc.connect_robot(wait=True)` raises a `RobotError` with the same advice. Against a backend without instance limits nothing changes.

ACT can now predict the episode done flag logged with `nc.log_done()`. Add `DONE` to the output data types (RGB images are required) and ACT trains a small classifier on attention-pooled image features with a class-balanced BCE loss next to its action loss; `done_loss_weight`, `done_max_pos_weight`, `detach_done_encoder` and `done_use_proprio` control it. At inference the model also returns the done probability for the current step. Without `DONE` ACT is unchanged and existing checkpoints still load. See `docs/done_prediction.md`.

CNNMLP can now predict the episode done flag logged with `nc.log_done()`. Add `DONE` to the output data types (RGB images are required) and CNNMLP trains a small classifier on attention-pooled image features with a class-balanced BCE loss next to its L1 action loss; `done_loss_weight`, `done_max_pos_weight`, `detach_done_encoder` and `done_use_proprio` control it. At inference the model also returns the done probability for the current step. Without `DONE` CNNMLP is unchanged and existing checkpoints still load.
