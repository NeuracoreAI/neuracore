"""Generate policy programs, score every frame, and keep the best."""

from __future__ import annotations

import base64
import copy
import io
import itertools
import json
import logging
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

logger = logging.getLogger(__name__)

_CHECKS = (
    "feature_robustness",
    "feature_updates",
    "motion_accuracy",
    "controller_stability",
    "execution_continuity",
    "skill_transitions",
    "action_interface",
)
_WORKER_CHECKS = (
    "motion_accuracy",
    "controller_stability",
    "execution_continuity",
    "skill_transitions",
    "action_interface",
    "contact_pose",
    "observation_independence",
    "failure_recovery",
)
_GRIPPER_TYPES = (
    "PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS",
    "GRIPPER_TARGET_OPEN_AMOUNTS",
)
_GRIPPER_INPUT_TYPES = (
    "PARALLEL_GRIPPER_OPEN_AMOUNTS",
    "GRIPPER_OPEN_AMOUNTS",
    "PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS",
    "GRIPPER_TARGET_OPEN_AMOUNTS",
)
_JOINT_TARGET_TYPES = ("JOINT_TARGET_POSITIONS", "JOINT_POSITIONS")
_JOINT_INPUT_TYPES = ("JOINT_POSITIONS", "JOINT_TARGET_POSITIONS")
_CONTACT_NAME_MARKERS = ("gripper", "finger", "jaw", "suction")
_EVENT_TOLERANCE = 2
_CONTINUITY_LIMIT = 0.15
_STABILITY_LIMIT = 2.0
_CONTACT_SPAN = 0.2
_CONTACT_POSE_LIMIT = 0.15
_MAX_SESSION_ROUNDS = 6


@dataclass
class CandidateProgram:
    """The files and playback one candidate kept.

    Attributes:
        index: The candidate number.
        bundle: The program, fitting script, parameters, report, and README.
        held_out_error: Mean squared action error on the held-out recordings.
        rollouts: Open-loop predictions, one point per action chunk.
        rollout_images: The RGB frame each saved point saw.
    """

    index: int
    bundle: PolicyBundle
    held_out_error: float
    rollouts: list[PolicyRollout]
    rollout_images: list[CodePolicyRolloutImage]


@dataclass
class GenerationResult:
    """What one generation run keeps.

    Attributes:
        policy_source: The program that scored best. None when nothing ran.
        fit_source: The fitting script that imports features from the policy.
        parameters: The fitted constants, as JSON text.
        fit_report: The agent checks, the worker checks, and the trajectory numbers.
        readme: The English account of goals, features, and limits.
        check_figures: Base64 PNG or JPEG bytes keyed by the checks/ path in
            the report. Empty when the checker saved no image.
        selected_candidate: That program's candidate index.
        candidates: One report per attempt.
        programs: The files each scored candidate kept.
        rollouts: Predictions for each action chunk. The epoch is the
            candidate index.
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
    programs: list[CandidateProgram] = field(default_factory=list)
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
    failure: str | None = None,
    continuation: bool = False,
    rejected: bool = False,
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
        "This candidate is one coding-agent session.",
        "Fit parameters on the fit demonstrations.",
        "Score visual features, motions, and task logic on the held-out",
        "demonstrations. You may check those recordings. Do not fit on them.",
        "Revise and refit the code until that validation stops changing it.",
        "The worker then scores the program. This session continues until",
        "the agent checks and the worker checks both pass and a later",
        "revision leaves the files unchanged.",
        "The task is whatever those demonstrations show. Do not assume a name.",
        "Discover the goals, the constraints, and the skills from the recordings.",
        "Segment skills by the motion, and let their durations vary.",
        "Choose classical visual features and check them across the fit recordings.",
        "The same feature functions must run in fit.py and in predict.",
        "Fit one controller per skill from the fit steps.",
        "fit.py must read every step in steps.jsonl and every camera frame.",
        "Skill changes and contact commands must be decided on every frame.",
        "A contact command may be a gripper opening or a joint whose name",
        "marks a gripper, finger, jaw, or suction tool. Discover from the",
        "demonstrations whether a low value means open or closed.",
        "A grasp or a release that happens between two frames must be visible",
        "to the fitter and to predict.",
        "At a contact event, command the demonstrated pose of the other joints,",
        "not only the contact timing.",
        "Decide a contact command from the scene and from the commands already",
        "issued. Do not wait for the measured contact actuator to move.",
        "The demonstrations may show only success. After commanding contact,",
        "if the observation still matches the scene from before that contact,",
        "retry: reverse the contact command and return to the earlier skill.",
        "Do not treat an issued command as proof that the contact succeeded.",
        "Replan when the recorded evidence shows a real failure.",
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
        "policy.py may call id and the other builtins the worker allows,",
        "including len, range, isinstance, getattr, and print.",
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
        "The worker calls predict on every frame, then on_action_issued",
        "with the first step of that prediction, then moves to the next",
        "frame. Remember each command on_action_issued reports. Do not",
        "read those commands from anywhere else.",
        "Consecutive predicted joint targets must stay close across timesteps.",
        "A contact actuator may open or close on any frame.",
        "Read manifest.json for the frequency, the horizon, and the split.",
        "You may check features on held-out steps, and you must not fit on them.",
        "Run these checks on every frame and record each in fit_report.json.",
        "Write every note for a reader who has not seen this job or these names.",
        "Say what was measured, on which recordings, the number, its unit,",
        "and why that number passed or failed. Do not use a bare identifier.",
        "feature_robustness: the camera measurements the policy uses, such as",
        "where an object sits in the image, stay reliable on every recording,",
        "including recordings the fitter was not allowed to use.",
        "feature_updates: those measurements change when the scene changes,",
        "and a detection that is missing is recorded as unknown rather than",
        "as a location.",
        "motion_accuracy: the predicted joint and gripper commands follow the",
        "path in the demonstrations, not only the next instant. Joints are",
        "in radians.",
        "controller_stability: each predicted future command stays a bounded",
        "distance, in radians, from the joint angles measured on that frame.",
        "execution_continuity: consecutive JOINT_TARGET_POSITIONS stay close",
        "across timesteps, both inside one prediction and from one frame to",
        "the next. Joints are in radians. Do not compare those targets with",
        "JOINT_POSITIONS.",
        "skill_transitions: the policy changes skill, including closing and",
        "opening a contact actuator, on the same synchronized frames as the",
        "demonstration. At those frames the other joints must match the",
        "demonstrated contact pose. The contact command must not depend on",
        "seeing the measured contact actuator change. If the scene still",
        "looks like the contact has not happened, the policy must retry.",
        "action_interface: predict returns every requested output sensor,",
        "with the requested number of future steps, and each step is a list",
        "of numbers.",
        "The worker keeps its own measurements of motion, continuity, contact",
        "timing, pose at each contact event, a replay that holds the measured",
        "contact actuator at its start value, and a replay that holds the",
        "pre-contact observation after contact. Those worker results do not",
        "replace the checks you write.",
        'fit_report.json is {"checks": {name: {"passed": bool, "note": str}}}',
        "for feature_robustness, feature_updates, motion_accuracy,",
        "controller_stability, execution_continuity, skill_transitions,",
        "and action_interface.",
        "A check may also include figures, series, and plot.",
        "figures lists paths under checks/, each a PNG or JPEG.",
        "Save one with PIL when a check draws an image.",
        "Use matplotlib only if it imports.",
        "Every figure, and every subplot in a figure, has a title that says",
        "what is drawn, an x-axis name, a y-axis name, and the unit of each",
        "axis. Joint angles are in radians. Image coordinates say whether",
        "they are pixels or a fraction of the image. A phase axis says that",
        "0 is the start of the skill and 1 is the end.",
        "Every figure and every subplot has a legend that names each line",
        "or marker, including a figure that draws only one series.",
        "Do not leave an axis as a bare number.",
        "series is {name: [numbers]} when those numbers are short enough to",
        "plot. Each series name is a legend entry and includes the quantity",
        'and its unit, for example "elbow joint (rad)".',
        'plot is {"title": "...", "x": "Frame index", "y": "Joint angle (rad)"}.',
        "The console uses plot for the series chart title and axis names.",
        "Omit figures, series, and plot when a check has none.",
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
    if continuation:
        lines.append(
            "Fit parameters on the fit recordings only. Do not fit on"
            " held-out recordings or held-out frames."
        )
        if rejected:
            lines.append(
                "The worker could not run the program already in this directory."
            )
            lines.append(
                "Revise policy.py and fit.py so the worker can load and score"
                " them, then refit the parameters."
            )
            lines.append(failure or "The worker rejected the program.")
        else:
            lines.append("The worker scored the program already in this directory.")
            if failure:
                lines.append(
                    "The agent checks or the worker checks did not all pass."
                    " Revise policy.py and fit.py, then refit the parameters."
                )
                lines.append(failure)
            else:
                lines.append(
                    "The agent checks and the worker checks passed. If"
                    " validation still changes the program, revise and refit."
                    " If the program is already stable, leave policy.py,"
                    " fit.py, parameters.json, fit_report.json, and README.md"
                    " unchanged."
                )
        if previous:
            lines.append("The previous policy.py was:\n" + previous)
    elif previous:
        lines.append(
            "Refit the constants on the fit recordings only. Do not fit on"
            " held-out recordings or held-out frames."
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


def _first_step_command(action: Any) -> dict:
    """The first predicted step, in the shape on_action_issued receives."""
    command: dict[str, dict[str, list[list[float]]]] = {}
    if not isinstance(action, dict):
        return command
    for data_type, sensors in action.items():
        if not isinstance(sensors, dict):
            continue
        named = {}
        for name, steps in sensors.items():
            parsed = _as_steps(steps, 1)
            if parsed:
                named[name] = [parsed[0]]
        if named:
            command[str(data_type)] = named
    return command


def _observation(frame: CodePolicyFrame, images: Any, recording_id: str) -> dict:
    return {
        "inputs": frame.inputs,
        "images": _frame_images(images, recording_id, frame.frame),
    }


def _issue(policy: Any, action: Any) -> None:
    """Report the command the worker would execute for this frame."""
    if not hasattr(policy, "on_action_issued"):
        return
    policy.on_action_issued(_first_step_command(action))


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


def _frame_images(images: Any, recording_id: str, frame: int) -> dict:
    if not images:
        return {}
    return dict(images.get(recording_id, {}).get(frame, {}))


def _walk(
    policy: Any,
    recording: CodePolicyRecording,
    horizon: int,
    images: Any,
    scored: set[int] | None = None,
) -> list[tuple[CodePolicyFrame, Any]]:
    """Run predict on every frame, keeping the predictions that are scored."""
    if hasattr(policy, "reset"):
        policy.reset()
    kept: list[tuple[CodePolicyFrame, Any]] = []
    wanted = scored
    for frame in recording.frames:
        action = policy.predict(
            _observation(frame, images, recording.recording_id), horizon
        )
        if wanted is None or frame.frame in wanted:
            kept.append((frame, action))
        _issue(policy, action)
    return kept


def _score_recording(
    policy: Any,
    recording: CodePolicyRecording,
    output_types: list[str],
    horizon: int,
    images: Any = None,
    frames: list[CodePolicyFrame] | None = None,
) -> float:
    chosen = recording.frames if frames is None else frames
    wanted = {frame.frame for frame in chosen}
    total = 0.0
    count = 0
    for frame, action in _walk(policy, recording, horizon, images, wanted):
        error = _frame_error(action, frame, output_types)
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
    images: Any,
) -> dict[str, float]:
    """Score a prediction after replaying earlier frames."""
    labels = ("quarter", "half", "three_quarter")
    fractions = (0.25, 0.5, 0.75)
    errors = {}
    count = len(frames)
    for label, fraction in zip(labels, fractions):
        index = 0 if count <= 1 else min(count - 1, round((count - 1) * fraction))
        target = frames[index]
        if hasattr(policy, "reset"):
            policy.reset()
        seen = False
        for frame in recording.frames:
            action = policy.predict(
                _observation(frame, images, recording.recording_id), horizon
            )
            if frame.frame == target.frame:
                error = _frame_error(action, frame, output_types)
                errors[label] = float("inf") if error is None else error
                seen = True
                break
            _issue(policy, action)
        if not seen:
            errors[label] = float("inf")
    return errors


def _score(
    policy: Any,
    recordings: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: Any = None,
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


def _chunk_frames(frames: list[CodePolicyFrame], horizon: int) -> list[CodePolicyFrame]:
    """One playback point per action chunk, as the console used to save."""
    return list(frames[:: max(1, horizon)])


def _rollout(
    policy: Any,
    recording: CodePolicyRecording,
    output_types: list[str],
    horizon: int,
    images: Any = None,
    frames: list[CodePolicyFrame] | None = None,
) -> tuple[list[PolicyRollout], list[CodePolicyRolloutImage]]:
    chosen = recording.frames if frames is None else frames
    wanted = {frame.frame for frame in _chunk_frames(chosen, horizon)}
    rollouts = []
    seen: list[CodePolicyRolloutImage] = []
    if hasattr(policy, "reset"):
        policy.reset()
    for frame in recording.frames:
        observation = _observation(frame, images, recording.recording_id)
        action = policy.predict(observation, horizon)
        if frame.frame in wanted:
            seen.extend(
                _seen_frames(recording.recording_id, frame.frame, observation["images"])
            )
            series: dict[DataType, dict[str, PolicyRolloutSeries]] = {}
            for data_type in output_types:
                expected = frame.outputs.get(data_type, {})
                predicted = (
                    action.get(data_type, {}) if isinstance(action, dict) else {}
                )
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
        _issue(policy, action)
    return rollouts, seen


def _named_values(block: Any, names: tuple[str, ...]) -> dict[str, list[float]]:
    if not isinstance(block, dict):
        return {}
    for data_type in names:
        sensors = block.get(data_type)
        if isinstance(sensors, dict) and sensors:
            values = {}
            for name, raw in sensors.items():
                if isinstance(raw, list) and raw and isinstance(raw[0], list):
                    values[str(name)] = [float(item) for item in raw[0]]
                elif isinstance(raw, list) and raw:
                    values[str(name)] = [float(item) for item in raw]
                elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    values[str(name)] = [float(raw)]
            return values
    return {}


def _is_contact_name(name: str) -> bool:
    """Whether a sensor name marks a contact actuator."""
    lowered = name.lower()
    return any(marker in lowered for marker in _CONTACT_NAME_MARKERS)


def _contact_values(block: Any) -> dict[str, float]:
    """First-step contact commands or measurements, keyed by sensor name."""
    values: dict[str, float] = {}
    if not isinstance(block, dict):
        return values
    for name, series in _named_values(block, _GRIPPER_TYPES).items():
        if series:
            values[name] = float(series[0])
    for name, series in _named_values(block, _JOINT_TARGET_TYPES).items():
        if series and _is_contact_name(name):
            values[name] = float(series[0])
    return values


def _non_contact_joints(block: Any) -> dict[str, float]:
    """First-step joint values that are not contact actuators."""
    joints = {}
    for name, series in _named_values(block, _JOINT_TARGET_TYPES).items():
        if series and not _is_contact_name(name):
            joints[name] = float(series[0])
    return joints


def _transition_frames(commands: list[float | None]) -> tuple[int | None, int | None]:
    """Find the first leave from the start side of a contact channel, then the return.

    The demonstration decides which side is the start. A low value may mean
    open or closed.
    """
    present = [value for value in commands if value is not None]
    if len(present) < 2:
        return None, None
    low = min(present)
    high = max(present)
    if high - low < _CONTACT_SPAN:
        return None, None
    mid = (low + high) / 2.0
    start_low = present[0] <= mid
    first = None
    second = None
    for index, value in enumerate(commands):
        if value is None:
            continue
        far = value > mid if start_low else value < mid
        near = value <= mid if start_low else value >= mid
        if first is None and far:
            first = index
        elif first is not None and second is None and near:
            second = index
    return first, second


def _event_lag(predicted: int | None, recorded: int | None, horizon: int) -> int | None:
    """Frames between a predicted contact event and the recorded event."""
    if recorded is None:
        return None
    if predicted is None:
        return max(horizon, _EVENT_TOLERANCE + 1)
    return abs(predicted - recorded)


def _pose_error(
    predicted: dict[str, float], recorded: dict[str, float]
) -> float | None:
    """Mean absolute joint error, ignoring contact actuators."""
    names = [name for name in recorded if name in predicted]
    if not names:
        return None
    return sum(abs(predicted[name] - recorded[name]) for name in names) / len(names)


def _on_start_side(value: float, start: float, low: float, high: float) -> bool:
    """Whether a contact value is still on the demonstration's start side."""
    mid = (low + high) / 2.0
    if start <= mid:
        return value <= mid
    return value >= mid


def _initial_contact_inputs(
    frame: CodePolicyFrame,
) -> dict[str, dict[str, list[float]]]:
    """Measured contact actuators on the first frame, ready to hold still."""
    frozen: dict[str, dict[str, list[float]]] = {}
    for data_type, sensors in frame.inputs.items():
        if not isinstance(sensors, dict):
            continue
        chosen: dict[str, list[float]] = {}
        if data_type in _GRIPPER_INPUT_TYPES:
            chosen = {
                str(name): [float(item) for item in value]
                for name, value in sensors.items()
                if isinstance(value, list)
            }
        else:
            chosen = {
                str(name): [float(item) for item in value]
                for name, value in sensors.items()
                if _is_contact_name(str(name)) and isinstance(value, list)
            }
        if chosen:
            frozen[str(data_type)] = chosen
    return frozen


def _freeze_contact_inputs(
    recording: CodePolicyRecording,
    initial: dict[str, dict[str, list[float]]],
) -> CodePolicyRecording:
    """Copy a recording with the measured contact actuators held at the start."""
    frames = []
    for frame in recording.frames:
        inputs = copy.deepcopy(frame.inputs)
        for data_type, sensors in initial.items():
            current = inputs.get(data_type)
            if not isinstance(current, dict):
                continue
            for name, value in sensors.items():
                if name in current:
                    current[name] = list(value)
        frames.append(frame.model_copy(update={"inputs": inputs}))
    return recording.model_copy(update={"frames": frames})


def _contact_trace(
    policy: Any,
    recording: CodePolicyRecording,
    horizon: int,
    images: Any,
) -> tuple[
    list[dict[str, float]],
    list[dict[str, float]],
    list[dict[str, float]],
    list[dict[str, float]],
]:
    """Replay a recording and keep contact commands and the other joints."""
    predicted: list[dict[str, float]] = []
    recorded: list[dict[str, float]] = []
    predicted_pose: list[dict[str, float]] = []
    recorded_pose: list[dict[str, float]] = []
    for frame, action in _walk(policy, recording, horizon, images):
        command = _first_step_command(action)
        predicted.append(_contact_values(command))
        recorded.append(_contact_values(frame.outputs))
        predicted_pose.append(_non_contact_joints(command))
        recorded_pose.append(_non_contact_joints(frame.outputs))
    return predicted, recorded, predicted_pose, recorded_pose


def _channel_events(
    rows: list[dict[str, float]],
) -> dict[str, tuple[int | None, int | None]]:
    """Contact events for every channel that appears in the rows."""
    names = sorted({name for row in rows for name in row})
    events = {}
    for name in names:
        events[name] = _transition_frames([row.get(name) for row in rows])
    return events


def _recovery_retry(
    policy: Any,
    recording: CodePolicyRecording,
    horizon: int,
    images: Any,
    channel: str,
    event: int,
    recorded: list[dict[str, float]],
) -> bool:
    """Hold the pre-contact observation and see whether the policy retries."""
    series = [float(row[channel]) for row in recorded if channel in row]
    if len(series) < 2 or event >= len(recording.frames):
        return False
    start = series[0]
    low = min(series)
    high = max(series)
    pre = recording.frames[max(0, event - 1)]
    if hasattr(policy, "reset"):
        policy.reset()
    contacted = False
    for index, frame in enumerate(recording.frames):
        action = policy.predict(
            _observation(frame, images, recording.recording_id), horizon
        )
        command = _contact_values(_first_step_command(action))
        value = command.get(channel)
        if value is not None and not _on_start_side(value, start, low, high):
            contacted = True
        _issue(policy, action)
        if index >= event:
            break
    if not contacted:
        return False
    hold = _observation(pre, images, recording.recording_id)
    steps = max(4, min(horizon, 8))
    for _ in range(steps):
        action = policy.predict(hold, horizon)
        command = _contact_values(_first_step_command(action))
        value = command.get(channel)
        _issue(policy, action)
        if value is not None and _on_start_side(value, start, low, high):
            return True
    return False


def _joint_window(action: Any, name: str, horizon: int) -> list[list[float]] | None:
    """The predicted joint window for one sensor, if it has the horizon."""
    if not isinstance(action, dict):
        return None
    window = action.get("JOINT_TARGET_POSITIONS") or action.get("JOINT_POSITIONS")
    if not isinstance(window, dict):
        return None
    return _as_steps(window.get(name), horizon)


def _target_values(block: Any) -> dict[str, list[list[float]]]:
    """Recorded or predicted joint targets, one list of steps per sensor."""
    if not isinstance(block, dict):
        return {}
    for data_type in _JOINT_TARGET_TYPES:
        sensors = block.get(data_type)
        if not isinstance(sensors, dict) or not sensors:
            continue
        values: dict[str, list[list[float]]] = {}
        for name, raw in sensors.items():
            if isinstance(raw, list) and raw and isinstance(raw[0], list):
                values[str(name)] = [
                    [float(item) for item in step]
                    for step in raw
                    if isinstance(step, list)
                ]
            elif isinstance(raw, list) and raw:
                values[str(name)] = [[float(item) for item in raw]]
        if values:
            return values
    return {}


def _step_jumps(steps: list[list[float]]) -> list[float]:
    """Absolute change of the first value between consecutive target steps."""
    jumps = []
    for previous, current in itertools.pairwise(steps):
        if previous and current:
            jumps.append(abs(current[0] - previous[0]))
    return jumps


def _worker_checks(
    policy: Any,
    recordings: list[CodePolicyRecording],
    output_types: list[str],
    horizon: int,
    images: Any,
    trajectory_error: float,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Measure the checks the worker can score from predictions and demos."""
    scored = _scored_frames(recordings)
    continuity_jumps: list[float] = []
    demo_jumps: list[float] = []
    displacements: list[float] = []
    grip_lags: list[int] = []
    pose_errors: list[float] = []
    pose_missing = False
    pose_compared = False
    leak_lags: list[int] = []
    leak_applicable = False
    recovery_ok = True
    recovery_applicable = False
    saw_contact_event = False
    interface_ok = True
    for recording, frames in scored:
        wanted = {frame.frame for frame in frames}
        previous_targets: dict[str, float] = {}
        previous_demo: dict[str, float] = {}
        for frame, action in _walk(policy, recording, horizon, images, wanted):
            if _frame_error(action, frame, output_types) is None:
                interface_ok = False
            command = _first_step_command(action)
            current = _named_values(frame.inputs, _JOINT_INPUT_TYPES)
            predicted_joints = _named_values(command, _JOINT_TARGET_TYPES)
            demo_targets = _target_values(frame.outputs)
            for name, guess in predicted_joints.items():
                if not guess:
                    continue
                steps = _joint_window(action, name, horizon)
                if steps:
                    continuity_jumps.extend(_step_jumps(steps))
                    now = current.get(name)
                    if now:
                        displacements.append(
                            max(abs(step[0] - now[0]) for step in steps if step)
                        )
                earlier = previous_targets.get(name)
                if earlier is not None:
                    continuity_jumps.append(abs(guess[0] - earlier))
                previous_targets[name] = guess[0]
            for name, steps in demo_targets.items():
                demo_jumps.extend(_step_jumps(steps))
                if steps and steps[0]:
                    earlier = previous_demo.get(name)
                    if earlier is not None:
                        demo_jumps.append(abs(steps[0][0] - earlier))
                    previous_demo[name] = steps[0][0]
        predicted, recorded, predicted_pose, recorded_pose = _contact_trace(
            policy, recording, horizon, images
        )
        recorded_events = _channel_events(recorded)
        predicted_events = _channel_events(predicted)
        recording_has_event = False
        earliest_event: tuple[int, str] | None = None
        for name, (true_first, true_second) in recorded_events.items():
            pred_first, pred_second = predicted_events.get(name, (None, None))
            for true_event, pred_event in (
                (true_first, pred_first),
                (true_second, pred_second),
            ):
                lag = _event_lag(pred_event, true_event, horizon)
                if lag is None:
                    continue
                saw_contact_event = True
                recording_has_event = True
                grip_lags.append(lag)
                if true_event is not None and (
                    earliest_event is None or true_event < earliest_event[0]
                ):
                    earliest_event = (true_event, name)
                if pred_event is None or true_event is None:
                    pose_missing = True
                    continue
                error = _pose_error(
                    predicted_pose[pred_event], recorded_pose[true_event]
                )
                if error is not None:
                    pose_compared = True
                    pose_errors.append(error)
        if recording_has_event and recording.frames:
            initial = _initial_contact_inputs(recording.frames[0])
            if initial:
                leak_applicable = True
                frozen = _freeze_contact_inputs(recording, initial)
                frozen_predicted, _, _, _ = _contact_trace(
                    policy, frozen, horizon, images
                )
                frozen_events = _channel_events(frozen_predicted)
                for name, (true_first, true_second) in recorded_events.items():
                    pred_first, pred_second = frozen_events.get(name, (None, None))
                    for true_event, pred_event in (
                        (true_first, pred_first),
                        (true_second, pred_second),
                    ):
                        lag = _event_lag(pred_event, true_event, horizon)
                        if lag is not None:
                            leak_lags.append(lag)
            if earliest_event is not None:
                recovery_applicable = True
                if not _recovery_retry(
                    policy,
                    recording,
                    horizon,
                    images,
                    earliest_event[1],
                    earliest_event[0],
                    recorded,
                ):
                    recovery_ok = False
    max_jump = max(continuity_jumps) if continuity_jumps else 0.0
    demo_jump = max(demo_jumps) if demo_jumps else 0.0
    allowed_jump = max(demo_jump, _CONTINUITY_LIMIT)
    max_disp = max(displacements) if displacements else 0.0
    max_lag = max(grip_lags) if grip_lags else 0
    max_pose = max(pose_errors) if pose_errors else 0.0
    max_leak = max(leak_lags) if leak_lags else 0
    contact_pose_passed = (not pose_missing) and (
        (not pose_compared) or max_pose <= _CONTACT_POSE_LIMIT
    )
    leak_passed = (not leak_applicable) or max_leak <= _EVENT_TOLERANCE
    recovery_passed = (not recovery_applicable) or recovery_ok
    return {
        "motion_accuracy": {
            "passed": trajectory_error < 0.05,
            "note": (
                "This check asks whether the predicted commands follow the "
                "demonstration. The worker replayed every held-out frame and "
                "compared each predicted action window with the recorded "
                "window. The mean squared error is "
                f"{trajectory_error:.4f} (square radians for joints). "
                "It passes when that error is below 0.05."
            ),
        },
        "controller_stability": {
            "passed": max_disp <= _STABILITY_LIMIT,
            "note": (
                "This check asks whether a predicted command stays a safe "
                "distance from the joints measured on that frame. The largest "
                "joint move inside any predicted window, relative to the "
                f"measured angle, is {max_disp:.4f} rad. It passes when every "
                f"such move is at most {_STABILITY_LIMIT:.1f} rad."
            ),
        },
        "execution_continuity": {
            "passed": bool(continuity_jumps) and max_jump <= allowed_jump,
            "note": (
                "This check asks whether consecutive JOINT_TARGET_POSITIONS "
                "stay close across timesteps, both inside one prediction and "
                "from one scored frame to the next. It does not compare those "
                "targets with JOINT_POSITIONS. The largest change between "
                f"consecutive predicted targets is {max_jump:.4f} rad. The "
                f"largest change in the demonstration is {demo_jump:.4f} rad. "
                f"It passes when the predicted change is at most "
                f"{allowed_jump:.4f} rad."
            ),
        },
        "skill_transitions": {
            "passed": max_lag <= _EVENT_TOLERANCE,
            "note": (
                "This check asks whether each contact actuator closes and "
                "opens on the same synchronized frame as the demonstration. "
                "A contact actuator is a gripper opening or a joint whose "
                "name marks a gripper, finger, jaw, or suction tool. The "
                "worker reads the demonstration to see which side is the "
                "start, so a low value may mean open or closed. A frame is "
                "one recorded step. The largest gap between a predicted "
                f"contact event and the recorded event is {max_lag} frames. "
                "A missing predicted event fails the check. "
                + (
                    "The demonstrations have no contact command change, so "
                    "this check passes."
                    if not saw_contact_event
                    else (
                        "It passes when every event is at most "
                        f"{_EVENT_TOLERANCE} frames away."
                    )
                )
            ),
        },
        "action_interface": {
            "passed": interface_ok,
            "note": (
                "This check asks whether predict returns every requested "
                "output sensor, with the requested number of future steps, "
                "and each step is a list of numbers. It did so on every "
                "scored frame."
                if interface_ok
                else "This check asks whether predict returns every requested "
                "output sensor, with the requested number of future steps, "
                "and each step is a list of numbers. At least one scored "
                "frame was missing a sensor or the requested number of steps."
            ),
        },
        "contact_pose": {
            "passed": contact_pose_passed,
            "note": (
                "This check asks whether the other joints match the "
                "demonstration at each contact event, not only whether the "
                "contact command happens on time. The worker compares the "
                "predicted joint targets at the predicted event with the "
                "recorded joint targets at the recorded event. "
                + (
                    "A predicted contact event was missing, so the pose at "
                    "contact could not be scored."
                    if pose_missing
                    else (
                        "The recordings have no other joints to compare at a "
                        "contact event, so this check passes."
                        if not pose_compared
                        else (
                            "The largest mean absolute joint error at a "
                            f"contact event is {max_pose:.4f} rad. It passes "
                            f"when that error is at most "
                            f"{_CONTACT_POSE_LIMIT:.2f} rad."
                        )
                    )
                )
            ),
        },
        "observation_independence": {
            "passed": leak_passed,
            "note": (
                "This check asks whether a contact command still happens "
                "when the measured contact actuator is held at its start "
                "value for the whole recording. A policy that waits to see "
                "that actuator move is using a recording-only cue. "
                + (
                    "The recordings have no measured contact actuator to "
                    "hold, or no contact event, so this check passes."
                    if not leak_applicable
                    else (
                        "The largest gap between a contact event on that "
                        f"held replay and the recorded event is {max_leak} "
                        "frames. A missing predicted event fails the check. "
                        "It passes when every event is at most "
                        f"{_EVENT_TOLERANCE} frames away."
                    )
                )
            ),
        },
        "failure_recovery": {
            "passed": recovery_passed,
            "note": (
                "This check asks whether the policy retries when, after a "
                "contact command, the observation is held at the frame from "
                "before that contact. The demonstrations may show only "
                "success, so the worker creates that failed-contact view "
                "from the recording. "
                + (
                    "The recordings have no contact event, so this check " "passes."
                    if not recovery_applicable
                    else (
                        "The policy reversed the contact command after that "
                        "held observation."
                        if recovery_ok
                        else "The policy kept the contact command or moved "
                        "on, and did not retry."
                    )
                )
            ),
        },
    }, max_lag


def _failure_summary(report: dict) -> str:
    """The worker failures a repair prompt should see."""
    lines = []
    worker = report.get("worker") if isinstance(report, dict) else None
    if isinstance(worker, dict):
        lines.append(f"trajectory_error={worker.get('trajectory_error')}")
        lines.append(f"continuity={worker.get('continuity')}")
        lines.append(f"gripper_lag={worker.get('gripper_lag')}")
    checks = report.get("checks") if isinstance(report, dict) else None
    if isinstance(checks, dict):
        for name in _CHECKS:
            row = checks.get(name)
            if isinstance(row, dict) and row.get("passed") is False:
                lines.append(f"agent {name}: {row.get('note')}")
    worker_checks = worker.get("checks") if isinstance(worker, dict) else None
    if isinstance(worker_checks, dict):
        for name in _WORKER_CHECKS:
            row = worker_checks.get(name)
            if isinstance(row, dict) and row.get("passed") is False:
                lines.append(f"worker {name}: {row.get('note')}")
    return "\n".join(lines) or "The agent checks or the worker checks failed."


def _checks_failed(report: dict) -> bool:
    checks = report.get("checks") if isinstance(report, dict) else None
    if not isinstance(checks, dict):
        return True
    if any(
        not isinstance(checks.get(name), dict) or checks[name].get("passed") is not True
        for name in _CHECKS
    ):
        return True
    worker = report.get("worker") if isinstance(report, dict) else None
    worker_checks = worker.get("checks") if isinstance(worker, dict) else None
    if not isinstance(worker_checks, dict):
        return True
    return any(
        not isinstance(worker_checks.get(name), dict)
        or worker_checks[name].get("passed") is not True
        for name in _WORKER_CHECKS
    )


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
    images: Any,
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
    worker, gripper_lag = _worker_checks(
        policy, recordings, output_types, horizon, images, error
    )
    report["worker"] = {
        "trajectory_error": error,
        "continuity": summary,
        "interface_ok": worker["action_interface"]["passed"],
        "gripper_lag": gripper_lag,
        "checks": {
            name: clean_check({"passed": row["passed"], "note": row["note"]})
            for name, row in worker.items()
        },
    }
    report["worker"]["checks_passed"] = not _checks_failed(report)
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
    candidate: int,
    candidates: list[CodePolicyCandidateReport],
    programs: list[CandidateProgram],
) -> None:
    result.policy_source = bundle.policy_source
    result.fit_source = bundle.fit_source
    result.parameters = bundle.parameters
    result.fit_report = bundle.fit_report
    result.readme = bundle.readme
    result.check_figures = dict(bundle.figures)
    result.selected_candidate = candidate
    result.candidates = candidates
    result.programs = programs
    result.rollouts = [
        PolicyRolloutsResponse(epoch=program.index, rollouts=program.rollouts)
        for program in programs
    ]
    result.rollout_images = [
        image for program in programs for image in program.rollout_images
    ]
    del error, rollouts, rollout_images


def _log_worker_checks(report_text: str, error: float) -> None:
    """Log the held-out error and which worker checks failed."""
    try:
        report = json.loads(report_text or "{}")
    except json.JSONDecodeError:
        logger.warning("fit_report.json is not JSON after scoring.")
        return
    failed = []
    checks = report.get("checks") if isinstance(report, dict) else None
    if isinstance(checks, dict):
        for name in _CHECKS:
            row = checks.get(name)
            if isinstance(row, dict) and row.get("passed") is False:
                failed.append("agent " + name)
    worker = report.get("worker") if isinstance(report, dict) else None
    worker_checks = worker.get("checks") if isinstance(worker, dict) else None
    if isinstance(worker_checks, dict):
        for name in _WORKER_CHECKS:
            row = worker_checks.get(name)
            if isinstance(row, dict) and row.get("passed") is False:
                failed.append("worker " + name)
    logger.info(
        "Held-out error %.4f. Agent and worker checks %s.",
        error,
        "passed" if not failed else "failed: " + ", ".join(failed),
    )


def _bundle_signature(bundle: PolicyBundle) -> tuple[str, str, str, str]:
    """The files whose change means validation is still revising the program."""
    return (
        bundle.policy_source,
        bundle.fit_source,
        bundle.parameters,
        bundle.readme,
    )


def _begin_candidate(client: ModelClient) -> None:
    starter = getattr(client, "begin_candidate", None)
    if callable(starter):
        starter()


def _end_candidate(client: ModelClient) -> None:
    closer = getattr(client, "end_candidate", None)
    if callable(closer):
        closer()


def _tag_images(
    images: list[CodePolicyRolloutImage], candidate: int
) -> list[CodePolicyRolloutImage]:
    return [image.model_copy(update={"epoch": candidate}) for image in images]


def _policy_text(bundle: PolicyBundle | None) -> str | None:
    """The policy source a repair prompt should show, if the agent wrote one."""
    if bundle is None:
        return None
    text = extract_python(bundle.policy_source) or bundle.policy_source
    return text or None


def _run_candidate(
    client: ModelClient,
    episodes: CodePolicyEpisodes,
    fit: list[CodePolicyRecording],
    held_out: list[CodePolicyRecording],
    input_types: list[str],
    output_types: list[str],
    horizon: int,
    images: Any,
    on_output: Callable[[PolicyBundle], None] | None,
    index: int,
) -> tuple[float, list[PolicyRollout], list[CodePolicyRolloutImage], PolicyBundle]:
    """Run one candidate session until validation stops and the checks pass."""
    _begin_candidate(client)
    previous_signature: tuple[str, str, str, str] | None = None
    kept: (
        tuple[float, list[PolicyRollout], list[CodePolicyRolloutImage], PolicyBundle]
        | None
    ) = None
    prompt = _prompt(episodes, fit, held_out, input_types, output_types, horizon)
    previous_source: str | None = None
    last_failure: Exception | None = None
    try:
        for round_index in range(1, _MAX_SESSION_ROUNDS + 1):
            logger.info(
                "Candidate %s session round %s of %s.",
                index,
                round_index,
                _MAX_SESSION_ROUNDS,
            )
            bundle: PolicyBundle | None = None
            try:
                bundle = _as_bundle(client.complete(prompt))
                _notify(on_output, bundle)
                previous_source = _policy_text(bundle) or previous_source
                logger.info("Scoring the returned program.")
                error, rollouts, seen, ready = _accept(
                    bundle,
                    episodes.recordings,
                    output_types,
                    horizon,
                    images,
                )
                _log_worker_checks(ready.fit_report, error)
            except Exception as failure:
                last_failure = failure
                previous_source = _policy_text(bundle) or previous_source
                if isinstance(failure, PolicyRejected):
                    logger.info(
                        "Candidate %s program rejected: %s",
                        index,
                        failure,
                    )
                else:
                    logger.warning(
                        "Candidate %s could not score the program: %s",
                        index,
                        failure,
                        exc_info=True,
                    )
                if round_index == _MAX_SESSION_ROUNDS:
                    break
                logger.info(
                    "Candidate %s session continues so the agent can fix the program.",
                    index,
                )
                prompt = _prompt(
                    episodes,
                    fit,
                    held_out,
                    input_types,
                    output_types,
                    horizon,
                    previous=previous_source,
                    failure=str(failure),
                    continuation=True,
                    rejected=True,
                )
                continue
            last_failure = None
            previous_source = ready.policy_source
            signature = _bundle_signature(ready)
            report = json.loads(ready.fit_report or "{}")
            checks_passed = not _checks_failed(report)
            unchanged = (
                previous_signature is not None and signature == previous_signature
            )
            kept = (error, rollouts, seen, ready)
            if checks_passed and unchanged:
                logger.info(
                    "Candidate %s stopped; validation left the program unchanged"
                    " and the agent and worker checks passed.",
                    index,
                )
                break
            previous_signature = signature
            prompt = _prompt(
                episodes,
                fit,
                held_out,
                input_types,
                output_types,
                horizon,
                previous=ready.policy_source,
                failure=None if checks_passed else _failure_summary(report),
                continuation=True,
            )
        if kept is None:
            if last_failure is not None:
                raise last_failure
            raise PolicyRejected("The candidate produced no program.")
        return kept
    finally:
        _end_candidate(client)


def generate(
    episodes: CodePolicyEpisodes,
    client: ModelClient,
    candidate_count: int,
    horizon: int,
    input_types: list[str],
    output_types: list[str],
    images: Any = None,
    on_output: Callable[[PolicyBundle], None] | None = None,
    on_candidate: Callable[[CandidateProgram], None] | None = None,
) -> GenerationResult:
    """Run one coding-agent session per candidate and keep the best program.

    Each session fits parameters on the fit demonstrations, scores visual
    features, motions, and task logic on the held-out demonstrations, and
    revises and refits until validation stops changing the code and the
    worker checks pass. A program the worker cannot run is returned to the
    same session with the rejection message. The worker scores every
    held-out frame. Playback saves one point per action chunk. The job
    keeps the lowest held-out error.

    Args:
        episodes: Every recording the job loaded.
        client: The coding agent.
        candidate_count: How many independent sessions to run.
        horizon: Action rows each prediction returns.
        input_types: Observation data types.
        output_types: Action data types.
        images: Camera frames keyed by recording id, then sync-point index,
            then camera name, or a loader with the same ``get`` shape.
            Empty when the job has no RGB input.
        on_output: Called with each bundle as soon as the model returns it,
            before that bundle is scored.
        on_candidate: Called with each candidate after its session finishes.

    Returns:
        The program, the rest of the bundle, and the held-out rollouts.
    """
    fit, held_out = _hold_out(episodes.recordings)
    result = GenerationResult()
    count = max(1, candidate_count)
    logger.info(
        "Generating %s candidate(s) from %s fit and %s held-out recordings.",
        count,
        len(fit),
        len(held_out),
    )
    reports: list[CodePolicyCandidateReport] = []
    programs: list[CandidateProgram] = []
    best: CandidateProgram | None = None
    for index in range(1, count + 1):
        logger.info("Writing candidate %s.", index)
        try:
            error, rollouts, seen, kept = _run_candidate(
                client,
                episodes,
                fit,
                held_out,
                input_types,
                output_types,
                horizon,
                images,
                on_output,
                index,
            )
        except Exception as failure:
            logger.warning("Candidate %s failed: %s", index, failure)
            reports.append(CodePolicyCandidateReport(index=index, error=str(failure)))
            continue
        logger.info("Candidate %s held-out error %.4f.", index, error)
        reports.append(CodePolicyCandidateReport(index=index, held_out_error=error))
        program = CandidateProgram(
            index=index,
            bundle=kept,
            held_out_error=error,
            rollouts=rollouts,
            rollout_images=_tag_images(seen, index),
        )
        programs.append(program)
        if on_candidate is not None:
            on_candidate(program)
        if best is None or error < best.held_out_error:
            best = program
    if best is None:
        result.candidates = reports
        result.error = (
            reports[0].error if reports else "No candidate produced a policy."
        )
        logger.error("%s", result.error)
        return result
    _keep(
        result,
        best.held_out_error,
        best.rollouts,
        best.bundle,
        best.rollout_images,
        best.index,
        reports,
        programs,
    )
    logger.info(
        "Kept candidate %s with held-out error %.4f.",
        best.index,
        best.held_out_error,
    )
    return result
