# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

A code policy job can now use the Grok CLI. The model id may be a Grok model or any other id that CLI lists. An empty API key uses the Grok login on the machine that runs the CLI, and a key is passed to that CLI as `XAI_API_KEY`. Cluster jobs reach the login through the same bridge Claude uses.


A code policy job now scores contact from the recordings themselves. The worker finds contact events in gripper openings and in joints named as a gripper, finger, jaw, or suction tool, without assuming that a low value means open. At each event it checks the pose of the other joints. It also replays the recording with the measured contact actuator held at its start value, and after contact it holds the pre-contact observation to see whether the policy retries. These checks use only the recorded frames, so they apply when a closed-loop rollout is not available. The agent report and the worker measurements are kept separately, and the session continues when either one fails.


A code policy job now runs one coding-agent session per candidate. That session fits on the fit recordings, scores the held-out recordings, and revises until validation stops changing the program and the worker checks pass. If the worker cannot run a program, the same session gets the rejection message and can repair it. The correction-round setting is gone. Continuity compares consecutive joint target positions. Playback is saved for every candidate, one point per action chunk.

ACT and CNNMLP now default `done_use_proprio` to true, so their done head also reads the current joint positions and gripper opening, not only the images. A model with images as its only input must set `done_use_proprio: false`. Diffusion Policy, Pi0, Pi05 and GR00T keep the default of false.

Algorithm validation now lists the trainable parameters that receive no gradient from the loss, logs them as a warning, and reports them to the backend. They do not fail validation. Multi-GPU training of a custom algorithm then turns on DDP's `find_unused_parameters` only when validation found some; otherwise it keeps the faster default. Before, a custom algorithm with an unused trainable parameter passed validation and then failed multi-GPU training. Algorithms validated before this release count as having none, so they keep today's behaviour until they are re-uploaded. Built-in algorithms are unchanged. `DistributedTrainer` takes a new `find_unused_parameters` argument (default `False`), and under DDP it now detaches the metrics a training step returns.

A local training run now reports itself to Neuracore and takes one compute license of the organization while it trains. It sends its metrics, or an empty report as a heartbeat, every 30 seconds, and reports how it ended. When all compute licenses are in use, the run stops with a `ComputeLicenseError`. While Neuracore cannot be reached, training pauses, and after 5 minutes with no answer the run stops with a `LocalTrainingRunUnreachableError`. A Neuracore server that does not record local runs gives a warning, and the run goes on.

A local training run now registers with Neuracore before data synchronization, so the web app shows the run at once, and a run with no free compute license stops before the synchronization starts. The run sends heartbeats and reports its phase (statistics, batch size tuning, training) while it prepares to train. An algorithm that is not uploaded to Neuracore now fails the run before synchronization.

A local training run that registers again after a lost answer from Neuracore now gets its own training job back, and does not stop with a `ComputeLicenseError` caused by that job.

Dataset import now keeps mapped `JOINT_TARGET_POSITIONS` by default, including when those values match the next step's joint positions. Pass `--skip-joint-targets-matching-next-state` to restore the previous behaviour of omitting those copied targets.

Code policy jobs now log the run settings, recording-load progress, workspace upload, files the coding agent writes, a heartbeat while Claude is still running, and the worker check results after scoring. The job log used to go quiet after "Writing candidate" until the agent finished.

Claude code policy jobs now stream session details into the job log while the CLI is running: lock wait, session start, clipped thinking traces with their original length, assistant text, tool calls, clipped tool results, API retries, and the session end with turns, duration, and token counts. The log used to show only file writes and a heartbeat until Claude exited.

Code policy checks now explain each question in plain language, including the worker notes and the numbers under the table. A check figure or series chart is required to carry a title, named axes with units, and a legend. A check may also store `plot` labels that the console uses for the series chart.

A code policy may now call `id`. The worker sandbox used to omit that builtin, so a policy that cached fitted constants with `id(PARAMETERS)` loaded and then failed on the first `predict` with `name 'id' is not defined`. The generation prompt now says that `id` and the other allowed builtins may be used.

A code policy job now writes three candidates in each round by default and keeps the lowest held-out error. After the first write and the refit, the worker runs one correction round when its checks fail. The wizard sets both the candidates per round and the number of correction rounds.
