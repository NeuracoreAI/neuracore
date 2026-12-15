"""Generate several policy programs and keep the one with the lowest action error."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from neuracore_types import (
    CodePolicyCandidateReport,
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    CodePolicyRolloutImage,
    DataType,
    PolicyRollout,
    PolicyRolloutSeries,
    PolicyRolloutsResponse,
)
from PIL import Image

from neuracore.ml.code_policy.clients import ModelClient, PolicyBundle
from neuracore.ml.code_policy.figures import attach_figures, clean_check
from neuracore.ml.code_policy.runtime import (
    PolicyRejected,
    extract_python,
    load_fit,
    load_policy,
)

_CHECKS = (
    "feature_robustness",
    "feature_updates",
    "motion_accuracy",
    "controller_stability",
    "execution_continuity",
    "skill_transitions",
    "action_interface",
)


@dataclass
class GenerationResult:
    """What one generation run keeps.

    Attributes:
        policy_source: The program that scored best, after its parameters were
            refit on every recording. None when nothing ran.
        fit_source: The fitting script that imports features from the policy.
        parameters: The fitted constants, as JSON text.
        fit_report: The seven checks plus the worker's trajectory numbers.
        readme: The English account of goals, features, and limits.
        check_figures: Base64 PNG or JPEG bytes keyed by the checks/ path in
            the report. Empty when the checker saved no image.
        selected_candidate: That program's candidate index.
        candidates: One report per attempt.
        rollouts: Open-loop predictions for each candidate that ran. The epoch
            is the candidate index.
        rollout_images: The RGB frame each saved point saw, one JPEG per camera.
        error: Why the job produced nothing, when it did.
    """

    policy_source: str | None = None
    fit_source: str | None = None
    parameters: str | None = None
    fit_report: str | None = None
    readme: str | None = None
    check_figures: dict[str, str] = field(default_factory=dict)
    selected_candidate: int | None = None
    candidates: list[CodePolicyCandidateReport] = field(default_factory=list)
    rollouts: list[PolicyRolloutsResponse] = field(default_factory=list)
    rollout_images: list[CodePolicyRolloutImage] = field(default_factory=list)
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
    """Describe the directory and the method the agent has to follow."""
    del episodes
    held_frames = [
        f"{recording.recording_id} frame {frame.frame}"
        for recording in held_out
        for frame in recording.frames
        if frame.held_out
    ]
    lines = [
        "Write a visuomotor policy for the demonstrations in this directory.",
        "The task is whatever those demonstrations show. Do not assume a name.",
        "Discover the goals, the constraints, and the skills from the recordings.",
        "Segment skills by the motion, and let their durations vary.",
        "Choose classical visual features and check them across the fit recordings.",
        "The same feature functions must run in fit.py and in predict.",
        "Fit one controller per skill from the fit steps.",
        "Replan only when the recorded evidence shows a real failure.",
        "A missing or ambiguous feature is unknown, not a reason to restart.",
        "Perceive from observation['images'], a {camera: HxWx3 uint8} map.",
        "The map is empty when the job has no RGB input.",
        "Move by fitting recordings/{id}/steps.jsonl.",
        "Each line is one synchronized step, with inputs and the action window.",
        "A line with held_out true is not for fitting constants.",
        "Plan with the stage and the history in reset, predict, and",
        "on_action_issued.",
        "policy.py may import only math, json, re, collections, statistics,",
        "functools, itertools, copy, dataclasses, enum, numpy, PIL, and scipy.",
        "No network and no neural network.",
        "policy.py reads fitted constants from the global PARAMETERS.",
        "Do not import os in policy.py and do not call open.",
        "Images for predict arrive in observation['images'].",
        "fit.py may import os and open manifest.json,",
        "recordings/{id}/steps.jsonl, and",
        "recordings/{id}/rgb/{camera}/{frame}.jpg.",
        'Run that reading from if __name__ == "__main__".',
        "fit.py imports its feature functions from policy.py.",
        "Define class Policy with reset(), predict(observation, horizon), and",
        "on_action_issued(action).",
        "reset() clears episode memory.",
        "observation['inputs'] is {data_type: {sensor: [floats]}}.",
        f"The input data types are: {', '.join(input_types)}.",
        "predict returns {data_type: {sensor: [step, ...]}} with exactly",
        f"{horizon} steps. Each step is a list of floats.",
        f"The output data types are: {', '.join(output_types)}.",
        "The worker calls predict once per action window, then",
        "on_action_issued once for each step of that window, then moves",
        "ahead by the horizon. It does not call predict on the frames inside",
        "the window. Remember each command on_action_issued reports. Do not",
        "read those commands from anywhere else.",
        "Read manifest.json for the frequency, the horizon, and the split.",
        "You may check features on held-out steps, and you must not fit on them.",
        "Run these checks and record each in fit_report.json:",
        "feature robustness, feature updates, full-trajectory motion,",
        "controller stability, continuity from intermediate measured states,",
        "skill transitions, and the action interface.",
        'fit_report.json is {"checks": {name: {"passed": bool, "note": str}}}',
        "for feature_robustness, feature_updates, motion_accuracy,",
        "controller_stability, execution_continuity, skill_transitions,",
        "and action_interface.",
        "A check may also include figures and series.",
        "figures lists paths under checks/, each a PNG or JPEG.",
        "Save one with PIL when a check draws an image.",
        "Use matplotlib only if it imports.",
        "series is {name: [numbers]} when those numbers are short enough to plot.",
        "Omit figures and series when a check has neither.",
        "Write policy.py, fit.py, parameters.json, fit_report.json, and README.md.",
        "parameters.json holds the fitted constants.",
        "README.md is the English account of goals, features, and limits.",
        "Fit recording ids: "
        + (", ".join(recording.recording_id for recording in fit) or "none")
        + ".",
        "Held-out recording ids: "
        + (", ".join(recording.recording_id for recording in held_out) or "none")
        + ".",
        "Held-out frames: " + (", ".join(held_frames) or "none") + ".",
        "Camera frames are recordings/{id}/rgb/{camera}/{frame}.jpg.",
    ]
    if previous:
        lines.append(
            "Refit the constants on every demonstration, including held-out steps."
        )
        lines.append("Write all five files again.\n" + previous)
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


def _recorded_command(frame: CodePolicyFrame) -> dict:
    """Return the recorded action window, in the shape predict returns."""
    command: dict[str, dict[str, list[list[float]]]] = {}
    for data_type, sensors in frame.outputs.items():
        named = {}
        for name, steps in sensors.items():
            if steps:
                named[name] = [list(step) for step in steps]
        if named:
            command[data_type] = named
    return command


def _window_starts(
    frames: list[CodePolicyFrame], horizon: int
) -> list[CodePolicyFrame]:
    """The frames where a new action window begins.

    Each prediction covers ``horizon`` steps, so the next call is that many
    frames later.
    """
    return list(frames[:: max(1, horizon)])


def _observation(
    frame: CodePolicyFrame, images: dict | None, recording_id: str
) -> dict:
    return {
        "inputs": frame.inputs,
        "images": _frame_images(images, recording_id, frame.frame),
    }


def _step_command(command: dict, index: int) -> dict:
    """One step of a recorded window, in the shape predict returns."""
    step: dict[str, dict[str, list[list[float]]]] = {}
    for data_type, sensors in command.items():
        named = {
            name: [list(steps[index])]
            for name, steps in sensors.items()
            if index < len(steps)
        }
        if named:
            step[data_type] = named
    return step


def _issue(policy: Any, frame: CodePolicyFrame) -> None:
    """Report each command in the recorded window, one step at a time."""
    if not hasattr(policy, "on_action_issued"):
        return
    command = _recorded_command(frame)
    width = max(
        (len(steps) for sensors in command.values() for steps in sensors.values()),
        default=0,
    )
    if width == 0:
        policy.on_action_issued(command)
        return
    for index in range(width):
        policy.on_action_issued(_step_command(command, index))


def _frame_error(
    action: Any, frame: CodePolicyFrame, output_types: list[str]
) -> float | None:
    predicted = _flatten(action, frame, output_types)
    truth = _truth(frame, output_types)
    if predicted is None or len(predicted) != len(truth) or not truth:
        return None
    return sum((left - right) ** 2 for left, right in zip(predicted, truth)) / len(
        truth
    )


def _scored_frames(
    recordings: list[CodePolicyRecording],
) -> list[tuple[CodePolicyRecording, list[CodePolicyFrame]]]:
    """Return the frames the official score uses.

    One recording scores the steps marked held out. Several recordings score
    the held-out recordings in full.
    """
    if not recordings:
        return []
    if len(recordings) == 1 and any(frame.held_out for frame in recordings[0].frames):
        marked = [frame for frame in recordings[0].frames if frame.held_out]
        return [(recordings[0], marked)]
    if len(recordings) < 2:
        return [(recordings[0], list(recordings[0].frames))]
    held = max(1, len(recordings) // 5)
    return [(recording, list(recording.frames)) for recording in recordings[-held:]]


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
    frames: list[CodePolicyFrame] | None = None,
) -> float:
    if hasattr(policy, "reset"):
        policy.reset()
    chosen = recording.frames if frames is None else frames
    total = 0.0
    count = 0
    for frame in _window_starts(chosen, horizon):
        action = policy.predict(
            _observation(frame, images, recording.recording_id), horizon
        )
        error = _frame_error(action, frame, output_types)
        _issue(policy, frame)
        if error is None:
            return float("inf")
        total += error
        count += 1
    if count == 0:
        return float("inf")
    return total / count


def _continuity(
    policy: Any,
    recording: CodePolicyRecording,
    frames: list[CodePolicyFrame],
    output_types: list[str],
    horizon: int,
    images: dict | None,
) -> dict[str, float]:
    """Score a prediction after replaying earlier action windows."""
    labels = ("quarter", "half", "three_quarter")
    fractions = (0.25, 0.5, 0.75)
    errors = {}
    starts = _window_starts(frames, horizon)
    count = len(starts)
    for label, fraction in zip(labels, fractions):
        index = 0 if count <= 1 else min(count - 1, round((count - 1) * fraction))
        if hasattr(policy, "reset"):
            policy.reset()
        for earlier in starts[:index]:
            policy.predict(
                _observation(earlier, images, recording.recording_id), horizon
            )
            _issue(policy, earlier)
        frame = starts[index]
        action = policy.predict(
            _observation(frame, images, recording.recording_id), horizon
        )
        error = _frame_error(action, frame, output_types)
        errors[label] = float("inf") if error is None else error
    return errors


def _score(
    policy: Any,
    recordings: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
) -> float:
    scored = _scored_frames(recordings)
    if not scored:
        return float("inf")
    errors = [
        _score_recording(policy, recording, output_types, horizon, images, frames)
        for recording, frames in scored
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


def _jpeg_base64(array: Any) -> str:
    """Encode one HxWx3 uint8 frame as a base64 JPEG."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _seen_frames(
    recording_id: str, frame: int, cameras: dict
) -> list[CodePolicyRolloutImage]:
    """JPEG of each camera frame this prediction saw."""
    saved = []
    for camera, array in cameras.items():
        if getattr(array, "size", 0) == 0:
            continue
        saved.append(
            CodePolicyRolloutImage(
                recording_id=recording_id,
                frame=frame,
                camera=str(camera),
                jpeg=_jpeg_base64(array),
            )
        )
    return saved


def _rollout(
    policy: Any,
    recording: CodePolicyRecording,
    output_types: list[str],
    horizon: int,
    images: dict | None = None,
    frames: list[CodePolicyFrame] | None = None,
) -> tuple[list[PolicyRollout], list[CodePolicyRolloutImage]]:
    if hasattr(policy, "reset"):
        policy.reset()
    rollouts = []
    seen: list[CodePolicyRolloutImage] = []
    chosen = recording.frames if frames is None else frames
    for frame in _window_starts(chosen, horizon):
        observation = _observation(frame, images, recording.recording_id)
        seen.extend(
            _seen_frames(recording.recording_id, frame.frame, observation["images"])
        )
        action = policy.predict(observation, horizon)
        _issue(policy, frame)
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
    return rollouts, seen


def _as_bundle(value: Any) -> PolicyBundle:
    if isinstance(value, PolicyBundle):
        return value
    if isinstance(value, str):
        return PolicyBundle(policy_source=value)
    raise PolicyRejected("The agent returned nothing the worker can run.")


def _require_checks(report_text: str) -> dict:
    try:
        payload = json.loads(report_text)
    except json.JSONDecodeError as error:
        raise PolicyRejected("fit_report.json is not JSON.") from error
    checks = payload.get("checks") if isinstance(payload, dict) else None
    if not isinstance(checks, dict):
        raise PolicyRejected("fit_report.json has no checks.")
    for name in _CHECKS:
        row = checks.get(name)
        if not isinstance(row, dict) or not isinstance(row.get("passed"), bool):
            raise PolicyRejected(f"fit_report.json is missing {name}.")
        if not isinstance(row.get("note"), str):
            raise PolicyRejected(f"fit_report.json is missing the note for {name}.")
        checks[name] = clean_check(row)
    return payload


def _require_bundle(bundle: PolicyBundle) -> PolicyBundle:
    ready = PolicyBundle(
        policy_source=extract_python(bundle.policy_source),
        fit_source=extract_python(bundle.fit_source),
        parameters=bundle.parameters,
        fit_report=bundle.fit_report,
        readme=bundle.readme,
    )
    missing = [
        name
        for name, text in (
            ("policy.py", ready.policy_source),
            ("fit.py", ready.fit_source),
            ("parameters.json", ready.parameters),
            ("fit_report.json", ready.fit_report),
            ("README.md", ready.readme),
        )
        if not text.strip()
    ]
    if missing:
        raise PolicyRejected("The bundle is missing " + ", ".join(missing) + ".")
    try:
        json.loads(ready.parameters)
    except json.JSONDecodeError as error:
        raise PolicyRejected("parameters.json is not JSON.") from error
    return ready


def _accept(
    bundle: PolicyBundle,
    recordings: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: dict | None,
) -> tuple[float, list[PolicyRollout], list[CodePolicyRolloutImage], PolicyBundle]:
    ready = _require_bundle(bundle)
    load_fit(ready.fit_source, ready.policy_source, ready.parameters)
    report = _require_checks(ready.fit_report)
    policy = load_policy(ready.policy_source, ready.parameters)
    error = _score(policy, recordings, output_types, horizon, images)
    if error == float("inf"):
        raise PolicyRejected("The program's actions did not match the output sensors.")
    scored = _scored_frames(recordings)
    by_recording = {
        recording.recording_id: _continuity(
            policy, recording, frames, output_types, horizon, images
        )
        for recording, frames in scored
    }
    summary = {}
    for label in ("quarter", "half", "three_quarter"):
        values = [item[label] for item in by_recording.values()]
        summary[label] = sum(values) / len(values) if values else float("inf")
    report["worker"] = {
        "trajectory_error": error,
        "continuity": summary,
        "interface_ok": True,
    }
    rollouts = []
    seen: list[CodePolicyRolloutImage] = []
    for recording, frames in scored:
        points, pictures = _rollout(
            policy, recording, output_types, horizon, images, frames
        )
        rollouts.extend(points)
        seen.extend(pictures)
    ready.figures = attach_figures(report, bundle.figures)
    ready.fit_report = json.dumps(report)
    return error, rollouts, seen, ready


def _notify(
    on_output: Callable[[PolicyBundle], None] | None, bundle: PolicyBundle
) -> None:
    """Hand a model bundle to the worker as soon as the model returns it."""
    if on_output is not None:
        on_output(bundle)


def _keep(
    result: GenerationResult,
    error: float,
    rollouts: list[PolicyRollout],
    bundle: PolicyBundle,
    rollout_images: list[CodePolicyRolloutImage],
) -> None:
    result.policy_source = bundle.policy_source
    result.fit_source = bundle.fit_source
    result.parameters = bundle.parameters
    result.fit_report = bundle.fit_report
    result.readme = bundle.readme
    result.check_figures = dict(bundle.figures)
    result.selected_candidate = 1
    result.candidates = [CodePolicyCandidateReport(index=1, held_out_error=error)]
    result.rollouts = [PolicyRolloutsResponse(epoch=1, rollouts=rollouts)]
    result.rollout_images = rollout_images


def generate(
    episodes: CodePolicyEpisodes,
    client: ModelClient,
    candidate_count: int,
    horizon: int,
    input_types: list[str],
    output_types: list[str],
    images: dict | None = None,
    on_output: Callable[[PolicyBundle], None] | None = None,
) -> GenerationResult:
    """Run one agent, then ask it to refit on every recording.

    The session writes the policy, the fitting script, the parameters, the
    check report, and the README. The worker scores the held-out steps and
    keeps the refit when it is at least as accurate.

    Args:
        episodes: Every recording the job loaded.
        client: The coding agent.
        candidate_count: Unused. The job runs one session.
        horizon: Action rows each prediction returns.
        input_types: Observation data types.
        output_types: Action data types.
        images: Camera frames keyed by recording id, then sync-point index,
            then camera name. Empty when the job has no RGB input.
        on_output: Called with each bundle as soon as the model returns it,
            before that bundle is scored and before the refit starts.

    Returns:
        The program, the rest of the bundle, and the held-out rollouts.
    """
    del candidate_count
    fit, held_out = _hold_out(episodes.recordings)
    result = GenerationResult()
    try:
        bundle = _as_bundle(
            client.complete(
                _prompt(episodes, fit, held_out, input_types, output_types, horizon)
            )
        )
        _notify(on_output, bundle)
        error, rollouts, seen, kept = _accept(
            bundle, episodes.recordings, output_types, horizon, images
        )
    except Exception as failure:
        result.candidates.append(CodePolicyCandidateReport(index=1, error=str(failure)))
        result.error = str(failure)
        return result
    try:
        refit = _as_bundle(
            client.complete(
                _prompt(
                    episodes,
                    episodes.recordings,
                    [],
                    input_types,
                    output_types,
                    horizon,
                    previous=kept.policy_source,
                )
            )
        )
        _notify(on_output, refit)
        refit_error, refit_rollouts, refit_seen, refit_kept = _accept(
            refit, episodes.recordings, output_types, horizon, images
        )
    except Exception:
        refit_error = float("inf")
        refit_rollouts = []
        refit_seen = []
        refit_kept = None
    if refit_kept is not None and refit_error <= error:
        _keep(result, refit_error, refit_rollouts, refit_kept, refit_seen)
    else:
        _keep(result, error, rollouts, kept, seen)
    return result
