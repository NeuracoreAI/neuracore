"""Generate several policy programs and keep the one with the lowest action error."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from neuracore_types import (
    CodePolicyCandidateReport,
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    DataType,
    PolicyRollout,
    PolicyRolloutSeries,
    PolicyRolloutsResponse,
)

from neuracore.ml.code_policy.clients import ModelClient
from neuracore.ml.code_policy.runtime import PolicyRejected, extract_python, load_policy

_ROLLOUT_FRAMES = 8


@dataclass
class GenerationResult:
    """What one generation run keeps.

    Attributes:
        policy_source: The program that scored best, after its parameters were
            refit on every recording. None when nothing ran.
        selected_candidate: That program's candidate index.
        candidates: One report per attempt.
        rollouts: Open-loop predictions for each candidate that ran. The epoch
            is the candidate index.
        error: Why the job produced nothing, when it did.
    """

    policy_source: str | None = None
    selected_candidate: int | None = None
    candidates: list[CodePolicyCandidateReport] = field(default_factory=list)
    rollouts: list[PolicyRolloutsResponse] = field(default_factory=list)
    error: str | None = None


def _hold_out(
    recordings: list[CodePolicyRecording],
) -> tuple[list[CodePolicyRecording], list[CodePolicyRecording]]:
    """Split recordings into the ones a candidate may fit and the ones it is scored on.

    With a single recording there is nothing to hold out, so it is used for both.
    """
    if len(recordings) < 2:
        return recordings, recordings
    held = max(1, len(recordings) // 5)
    return recordings[:-held], recordings[-held:]


def _prompt(
    episodes: CodePolicyEpisodes,
    fit: list[CodePolicyRecording],
    held_out: list[CodePolicyRecording],
    input_types: list[str],
    output_types: list[str],
    horizon: int,
    previous: str | None = None,
) -> str:
    del episodes
    lines = [
        "Write policy.py in this directory. It is a Python visuomotor policy.",
        "The task is whatever the demonstrations show. Do not assume a task name.",
        "Organize the program as perceive, then move, then plan.",
        "Perceive: measure classical visual features from observation['images']. "
        "images is {camera: HxWx3 uint8}. It is empty when the job has no RGB input.",
        "Move: fit the motion from recordings/{id}/steps.jsonl. "
        "Each line is one synchronized timestep, with inputs and the action window.",
        "Plan: keep the stage and history in reset, predict, and on_action_issued.",
        "Do not import anything except math, json, collections, statistics, "
        "functools, itertools and numpy. No network and no neural network. "
        "Do not open files. Images arrive in the observation.",
        "Define class Policy with reset(), predict(observation, horizon) and "
        "on_action_issued(action).",
        "reset() clears the policy's own history.",
        "observation['inputs'] is {data_type: {sensor: [floats]}} for the current "
        "timestep.",
        f"The input data types are: {', '.join(input_types)}.",
        "predict returns {data_type: {sensor: [step, ...]}} with exactly "
        f"{horizon} steps. Each step is a list of floats. The output data types are: "
        f"{', '.join(output_types)}.",
        "on_action_issued(action) is called with the action that was actually sent. "
        "Use it to remember the prefix. Do not read it from anywhere else.",
        "Read manifest.json for the frequency, the horizon, and which recordings "
        "are held out. Fit constants on the fit recordings. Do not subsample them "
        "and do not describe the task in the program. You may check features on "
        "the held-out recordings, and you must not use them to choose constants.",
        "Held-out recording ids: "
        f"{', '.join(recording.recording_id for recording in held_out) or 'none'}.",
        "Fit recording ids: "
        f"{', '.join(recording.recording_id for recording in fit) or 'none'}.",
        "Camera frames for a timestep are recordings/{id}/rgb/{camera}/{frame}.jpg.",
    ]
    if previous:
        lines.append(
            "Refit the constants in this program on every demonstration, including "
            "the ones that were held out. Write the full program to policy.py.\n"
            + previous
        )
    lines.append("Write the program to policy.py.")
    return "\n".join(lines)


def _as_steps(value: Any, horizon: int) -> list[list[float]] | None:
    if not isinstance(value, list) or len(value) < horizon:
        return None
    steps = []
    for step in value[:horizon]:
        if isinstance(step, bool):
            return None
        if isinstance(step, (int, float)):
            steps.append([float(step)])
        elif isinstance(step, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in step
        ):
            steps.append([float(item) for item in step])
        else:
            return None
    return steps


def _flatten(
    action: dict, frame: CodePolicyFrame, output_types: list[str]
) -> list[float] | None:
    values: list[float] = []
    truth: list[float] = []
    for data_type in output_types:
        predicted = action.get(data_type, {}) if isinstance(action, dict) else None
        expected = frame.outputs.get(data_type, {})
        if not isinstance(predicted, dict):
            return None
        for name in sorted(expected):
            steps = _as_steps(predicted.get(name), len(expected[name]))
            if steps is None:
                return None
            for step, target in zip(steps, expected[name]):
                if len(step) != len(target):
                    return None
                values.extend(step)
                truth.extend(target)
    if not truth:
        return None
    return values


def _truth(frame: CodePolicyFrame, output_types: list[str]) -> list[float]:
    values = []
    for data_type in output_types:
        for name in sorted(frame.outputs.get(data_type, {})):
            for step in frame.outputs[data_type][name]:
                values.extend(step)
    return values


def _frame_images(images: dict | None, recording_id: str, frame: int) -> dict:
    if not images:
        return {}
    return dict(images.get(recording_id, {}).get(frame, {}))


def _score_recording(
    policy: Any,
    recording: CodePolicyRecording,
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
) -> float:
    if hasattr(policy, "reset"):
        policy.reset()
    total = 0.0
    count = 0
    for frame in recording.frames:
        action = policy.predict(
            {
                "inputs": frame.inputs,
                "images": _frame_images(images, recording.recording_id, frame.frame),
            },
            horizon,
        )
        if hasattr(policy, "on_action_issued"):
            policy.on_action_issued(action)
        predicted = _flatten(action, frame, output_types)
        truth = _truth(frame, output_types)
        if predicted is None or len(predicted) != len(truth) or not truth:
            return float("inf")
        total += sum((left - right) ** 2 for left, right in zip(predicted, truth))
        count += len(truth)
    if count == 0:
        return float("inf")
    return total / count


def _score(
    policy: Any,
    recordings: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
) -> float:
    if not recordings:
        return float("inf")
    errors = [
        _score_recording(policy, recording, output_types, horizon, images)
        for recording in recordings
    ]
    if any(error == float("inf") for error in errors):
        return float("inf")
    return sum(errors) / len(errors)


def _series(name: str, steps: list[list[float]]) -> dict[str, list[float]]:
    width = max((len(step) for step in steps), default=0)
    if width <= 1:
        return {name: [step[0] if step else 0.0 for step in steps]}
    return {
        f"{name}[{index}]": [
            step[index] if index < len(step) else 0.0 for step in steps
        ]
        for index in range(width)
    }


def _rollout(
    policy: Any,
    recording: CodePolicyRecording,
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
) -> list[PolicyRollout]:
    if hasattr(policy, "reset"):
        policy.reset()
    rollouts = []
    for frame in recording.frames[:_ROLLOUT_FRAMES]:
        action = policy.predict(
            {
                "inputs": frame.inputs,
                "images": _frame_images(images, recording.recording_id, frame.frame),
            },
            horizon,
        )
        if hasattr(policy, "on_action_issued"):
            policy.on_action_issued(action)
        series: dict[DataType, dict[str, PolicyRolloutSeries]] = {}
        for data_type in output_types:
            expected = frame.outputs.get(data_type, {})
            predicted = action.get(data_type, {}) if isinstance(action, dict) else {}
            named: dict[str, PolicyRolloutSeries] = {}
            for name in sorted(expected):
                steps = _as_steps(predicted.get(name), len(expected[name]))
                if steps is None:
                    continue
                predicted_series = _series(name, steps)
                truth_series = _series(name, expected[name])
                for key, values in predicted_series.items():
                    truth = truth_series.get(key, [])
                    if len(values) != len(truth):
                        continue
                    named[key] = PolicyRolloutSeries(
                        predicted=values, ground_truth=truth
                    )
            if named:
                series[DataType(data_type)] = named
        if series:
            rollouts.append(
                PolicyRollout(
                    recording_id=recording.recording_id,
                    recording_name=recording.recording_name,
                    frame=frame.frame,
                    robot_id=recording.robot_id,
                    series=series,
                )
            )
    return rollouts


def _run(
    source: str,
    held_out: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
) -> tuple[float, list[PolicyRollout]]:
    policy = load_policy(source)
    error = _score(policy, held_out, output_types, horizon, images)
    if error == float("inf"):
        raise PolicyRejected("The program's actions did not match the output sensors.")
    rollouts = []
    for recording in held_out:
        rollouts.extend(_rollout(policy, recording, output_types, horizon, images))
    return error, rollouts


def generate(
    episodes: CodePolicyEpisodes,
    client: ModelClient,
    candidate_count: int,
    horizon: int,
    input_types: list[str],
    output_types: list[str],
    images: dict | None = None,
) -> GenerationResult:
    """Write the requested number of programs and keep the lowest held-out error.

    Each candidate is generated independently. The winner is asked to refit its
    constants on every recording. Playback is that program, and each candidate
    that ran keeps its own rollout checkpoint.

    Args:
        episodes: Every recording the job loaded.
        client: The coding agent.
        candidate_count: How many programs to write.
        horizon: Action rows each prediction returns.
        input_types: Observation data types.
        output_types: Action data types.
        images: Camera frames keyed by recording id, then sync-point index,
            then camera name. Empty when the job has no RGB input.

    Returns:
        The winning program, the per-candidate report, and the rollouts.
    """
    fit, held_out = _hold_out(episodes.recordings)
    result = GenerationResult()
    best_error = float("inf")
    best_source = None
    best_index = None
    for index in range(1, candidate_count + 1):
        try:
            source = extract_python(
                client.complete(
                    _prompt(episodes, fit, held_out, input_types, output_types, horizon)
                )
            )
            error, rollouts = _run(source, held_out, output_types, horizon, images)
        except Exception as failure:
            result.candidates.append(
                CodePolicyCandidateReport(index=index, error=str(failure))
            )
            continue
        result.candidates.append(
            CodePolicyCandidateReport(index=index, held_out_error=error)
        )
        result.rollouts.append(PolicyRolloutsResponse(epoch=index, rollouts=rollouts))
        if error < best_error:
            best_error = error
            best_source = source
            best_index = index
    if best_source is None or best_index is None:
        result.error = "No candidate produced a policy."
        return result
    try:
        refit = extract_python(
            client.complete(
                _prompt(
                    episodes,
                    episodes.recordings,
                    [],
                    input_types,
                    output_types,
                    horizon,
                    previous=best_source,
                )
            )
        )
        refit_error, refit_rollouts = _run(
            refit, held_out, output_types, horizon, images
        )
    except Exception:
        refit = None
        refit_error = float("inf")
        refit_rollouts = []
    if refit is not None and refit_error <= best_error:
        best_source = refit
        for rollout in result.rollouts:
            if rollout.epoch == best_index:
                rollout.rollouts = refit_rollouts
    result.policy_source = best_source
    result.selected_candidate = best_index
    return result
