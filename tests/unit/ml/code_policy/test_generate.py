"""A stub program's predictions are the rollout JSON the playback console reads."""

import base64
import io
import json

import numpy as np
from neuracore_types import (
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    DataType,
    PolicyRollout,
)
from PIL import Image

from neuracore.ml.code_policy.clients import PolicyBundle
from neuracore.ml.code_policy.generate import (
    _prompt,
    _rollout,
    _score_recording,
    generate,
)

_CHECKS = {
    name: {"passed": True, "note": "ok"}
    for name in (
        "feature_robustness",
        "feature_updates",
        "motion_accuracy",
        "controller_stability",
        "execution_continuity",
        "skill_transitions",
        "action_interface",
    )
}


def _bundle(policy: str) -> PolicyBundle:
    return PolicyBundle(
        policy_source=policy,
        fit_source="from policy import Policy\n",
        parameters="{}",
        fit_report=json.dumps({"checks": _CHECKS}),
        readme="The demonstrations show the motion.\n",
    )


STUB = """
class Policy:
    def reset(self):
        self.issued = 0

    def on_action_issued(self, action):
        self.issued += 1

    def predict(self, observation, horizon=16):
        current = observation["inputs"]["JOINT_POSITIONS"]["joint"]
        return {
            "JOINT_POSITIONS": {
                "joint": [list(current) for _ in range(horizon)]
            }
        }
"""

REJECTED = "import socket\n\nclass Policy:\n    pass\n"


class FakeModelClient:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)

    def complete(self, prompt: str) -> str:
        return self._replies.pop(0)


def _episodes() -> CodePolicyEpisodes:
    return CodePolicyEpisodes(
        recordings=[
            CodePolicyRecording(
                recording_id="rec",
                recording_name="demo",
                robot_id="robot",
                frames=[
                    CodePolicyFrame(
                        frame=0,
                        inputs={"JOINT_POSITIONS": {"joint": [0.0]}},
                        outputs={"JOINT_POSITIONS": {"joint": [[1.0], [2.0]]}},
                    )
                ],
            )
        ]
    )


def test_stub_predictions_match_the_rollout_the_console_reads(caplog):
    with caplog.at_level("INFO", logger="neuracore.ml.code_policy.generate"):

        class MatchingClient:
            def complete(self, prompt: str) -> PolicyBundle:
                del prompt
                return _bundle(MATCH)

        result = generate(
            _episodes(),
            MatchingClient(),
            candidate_count=1,
            horizon=2,
            input_types=["JOINT_POSITIONS"],
            output_types=["JOINT_POSITIONS"],
        )

    assert result.selected_candidate == 1
    assert result.policy_source is not None
    assert "import socket" not in result.policy_source
    assert result.fit_source is not None and "import Policy" in result.fit_source
    assert result.candidates[0].held_out_error == 0.0
    report = json.loads(result.fit_report or "{}")
    assert report["worker"]["trajectory_error"] == 0.0
    assert set(report["worker"]["continuity"]) == {
        "quarter",
        "half",
        "three_quarter",
    }
    assert report["checks"]["feature_robustness"]["passed"] is True
    assert result.check_figures == {}
    assert [rollout.epoch for rollout in result.rollouts] == [1]
    assert [program.index for program in result.programs] == [1]
    assert "Writing candidate 1." in caplog.text
    assert "Scoring the returned program." in caplog.text
    assert "Held-out error" in caplog.text
    assert "Agent and worker checks" in caplog.text

    rollout = PolicyRollout.model_validate(result.rollouts[0].rollouts[0].model_dump())
    series = rollout.series[DataType.JOINT_POSITIONS]["joint"]
    assert series.predicted == [1.0, 2.0]
    assert series.ground_truth == [1.0, 2.0]
    assert rollout.recording_id == "rec"
    assert rollout.frame == 0


def test_scoring_issues_the_predicted_command():
    class Recorder:
        def __init__(self) -> None:
            self.issued: list[dict] = []

        def reset(self) -> None:
            self.issued = []

        def predict(self, observation: dict, horizon: int) -> dict:
            del observation
            return {"JOINT_POSITIONS": {"joint": [[0.0] for _ in range(horizon)]}}

        def on_action_issued(self, action: dict) -> None:
            self.issued.append(action)

    policy = Recorder()
    error = _score_recording(
        policy,
        _episodes().recordings[0],
        ["JOINT_POSITIONS"],
        2,
    )

    assert error == 2.5
    assert policy.issued == [
        {"JOINT_POSITIONS": {"joint": [[0.0]]}},
    ]


def test_scoring_looks_at_every_frame():
    frames = [
        CodePolicyFrame(
            frame=index,
            inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
            outputs={
                "JOINT_POSITIONS": {"joint": [[float(index)], [float(index + 1)]]}
            },
        )
        for index in range(5)
    ]
    recording = CodePolicyRecording(
        recording_id="rec",
        recording_name="demo",
        robot_id="robot",
        frames=frames,
    )

    class Counter:
        def __init__(self) -> None:
            self.seen: list[float] = []

        def predict(self, observation: dict, horizon: int) -> dict:
            current = observation["inputs"]["JOINT_POSITIONS"]["joint"][0]
            self.seen.append(current)
            return {"JOINT_POSITIONS": {"joint": [[current] for _ in range(horizon)]}}

    policy = Counter()
    _score_recording(policy, recording, ["JOINT_POSITIONS"], 2)

    assert policy.seen == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_rollout_saves_one_point_per_action_chunk():
    frames = [
        CodePolicyFrame(
            frame=index,
            inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
            outputs={
                "JOINT_POSITIONS": {"joint": [[float(index)], [float(index + 1)]]}
            },
        )
        for index in range(5)
    ]
    recording = CodePolicyRecording(
        recording_id="rec",
        recording_name="demo",
        robot_id="robot",
        frames=frames,
    )

    class Counter:
        def __init__(self) -> None:
            self.seen: list[float] = []

        def predict(self, observation: dict, horizon: int) -> dict:
            del horizon
            self.seen.append(observation["inputs"]["JOINT_POSITIONS"]["joint"][0])
            return {"JOINT_POSITIONS": {"joint": [[0.0], [0.0]]}}

    policy = Counter()
    rollouts, pictures = _rollout(policy, recording, ["JOINT_POSITIONS"], 2)

    assert [rollout.frame for rollout in rollouts] == [0, 2, 4]
    assert pictures == []
    assert policy.seen == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_rollout_saves_the_rgb_frame_it_saw():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[:, :] = (12, 34, 56)
    frames = [
        CodePolicyFrame(
            frame=index,
            inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
            outputs={
                "JOINT_POSITIONS": {"joint": [[float(index)], [float(index + 1)]]}
            },
        )
        for index in range(4)
    ]
    recording = CodePolicyRecording(
        recording_id="rec",
        recording_name="demo",
        robot_id="robot",
        frames=frames,
    )

    class Repeat:
        def predict(self, observation: dict, horizon: int) -> dict:
            del observation, horizon
            return {"JOINT_POSITIONS": {"joint": [[0.0], [0.0]]}}

    _, pictures = _rollout(
        Repeat(),
        recording,
        ["JOINT_POSITIONS"],
        2,
        images={"rec": {0: {"cam": image}}},
    )

    assert [(picture.frame, picture.camera) for picture in pictures] == [(0, "cam")]
    restored = Image.open(io.BytesIO(base64.b64decode(pictures[0].jpeg)))
    assert restored.size == (8, 8)
    assert restored.mode == "RGB"


def test_scoring_passes_the_synced_image():
    source = """
class Policy:
    def reset(self):
        return None

    def on_action_issued(self, action):
        return None

    def predict(self, observation, horizon=16):
        if "cam" not in observation["images"]:
            raise RuntimeError("missing image")
        current = observation["inputs"]["JOINT_POSITIONS"]["joint"]
        return {"JOINT_POSITIONS": {"joint": [list(current) for _ in range(horizon)]}}
"""

    class SameProgram:
        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            return _bundle(source)

    image = __import__("numpy").zeros((2, 2, 3), dtype="uint8")
    result = generate(
        _episodes(),
        SameProgram(),
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
        images={"rec": {0: {"cam": image}}},
    )

    assert result.selected_candidate == 1
    assert result.candidates[0].error is None


def test_prompt_points_at_the_demonstration_directory():
    frames = [
        CodePolicyFrame(
            frame=index,
            inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
            outputs={"JOINT_POSITIONS": {"joint": [[float(index + 1)]]}},
        )
        for index in range(3)
    ]
    held_out = CodePolicyFrame(
        frame=9,
        inputs={"JOINT_POSITIONS": {"joint": [9.0]}},
        outputs={"JOINT_POSITIONS": {"joint": [[10.0]]}},
    )
    episodes = CodePolicyEpisodes(
        recordings=[
            CodePolicyRecording(
                recording_id="fit-rec",
                recording_name="demo",
                robot_id="robot",
                frames=frames,
            ),
            CodePolicyRecording(
                recording_id="held-rec",
                recording_name="held",
                robot_id="robot",
                frames=[held_out],
            ),
        ]
    )

    text = _prompt(
        episodes,
        episodes.recordings[:1],
        episodes.recordings[1:],
        ["JOINT_POSITIONS"],
        ["JOINT_POSITIONS"],
        1,
    )

    assert "manifest.json" in text
    assert "steps.jsonl" in text
    assert "fit-rec" in text
    assert "held-rec" in text
    assert "9.0" not in text
    assert "policy.py" in text
    assert "may call id" in text
    assert "fit.py" in text
    assert "README.md" in text
    assert "feature_robustness" in text
    assert "Replan when" in text
    assert "measured contact actuator" in text
    assert "retry" in text
    assert "every frame" in text
    assert "one coding-agent session" in text
    assert "JOINT_TARGET_POSITIONS" in text
    assert "Omit figures, series, and plot" in text
    assert "legend" in text
    assert "unit of each" in text
    assert "radians" in text


def test_a_named_figure_is_kept_and_a_bad_path_is_dropped():
    png = io.BytesIO()
    Image.new("RGB", (1, 1), (10, 20, 30)).save(png, format="PNG")
    encoded = base64.b64encode(png.getvalue()).decode()
    checks = {name: dict(row) for name, row in _CHECKS.items()}
    checks["feature_robustness"] = {
        "passed": True,
        "note": "edges stay put",
        "figures": [
            "checks/feature_robustness.png",
            "../secret.png",
            "checks/missing.png",
        ],
        "series": {
            "error": [0.1, 0.2],
            "bad": ["nope"],
            "flag": [True],
            "long": [float(index) for index in range(501)],
        },
        "plot": {
            "title": "Feature error on the held-out recording",
            "x": "Frame index",
            "y": "Absolute error (normalized image units)",
            "extra": "drop",
        },
    }
    bundle = PolicyBundle(
        policy_source=STUB,
        fit_source="from policy import Policy\n",
        parameters="{}",
        fit_report=json.dumps({"checks": checks}),
        readme="The demonstrations show the motion.\n",
        figures={"checks/feature_robustness.png": encoded},
    )

    class BundleClient:
        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            return bundle

    result = generate(
        _episodes(),
        BundleClient(),
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    report = json.loads(result.fit_report or "{}")
    row = report["checks"]["feature_robustness"]
    assert row["passed"] is True
    assert row["figures"] == ["checks/feature_robustness.png"]
    assert row["series"] == {"error": [0.1, 0.2]}
    assert row["plot"] == {
        "title": "Feature error on the held-out recording",
        "x": "Frame index",
        "y": "Absolute error (normalized image units)",
    }
    assert result.check_figures == {"checks/feature_robustness.png": encoded}
    assert report["checks"]["action_interface"]["passed"] is True
    assert report["checks"]["motion_accuracy"]["passed"] is True
    assert report["worker"]["checks"]["motion_accuracy"]["passed"] is False
    assert report["worker"]["checks_passed"] is False


MATCH = """
class Policy:
    def reset(self):
        self.issued = 0

    def on_action_issued(self, action):
        self.issued += 1

    def predict(self, observation, horizon=16):
        del observation
        return {
            "JOINT_POSITIONS": {
                "joint": [[1.0], [2.0]][:horizon]
            }
        }
"""


def test_each_model_reply_is_reported_before_the_next_starts():
    seen: list[PolicyBundle] = []

    class TwoReplies:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            self.calls += 1
            if self.calls == 2:
                assert [bundle.readme for bundle in seen] == [
                    "The demonstrations show the motion.\n"
                ]
            return _bundle(MATCH)

    generate(
        _episodes(),
        TwoReplies(),
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
        on_output=seen.append,
    )

    assert [bundle.readme for bundle in seen] == [
        "The demonstrations show the motion.\n",
        "The demonstrations show the motion.\n",
    ]


def test_a_candidate_session_stops_when_validation_leaves_the_files_unchanged():
    class CountingClient:
        def __init__(self) -> None:
            self.calls = 0
            self.continuations = 0

        def complete(self, prompt: str) -> PolicyBundle:
            self.calls += 1
            if "already in this directory" in prompt:
                self.continuations += 1
            return _bundle(MATCH)

    client = CountingClient()
    result = generate(
        _episodes(),
        client,
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert client.calls == 2
    assert client.continuations == 1
    assert result.selected_candidate == 1
    report = json.loads(result.fit_report or "{}")
    assert report["worker"]["checks_passed"] is True


def test_each_candidate_is_one_session_and_the_job_keeps_the_best():
    class CountingClient:
        def __init__(self) -> None:
            self.calls = 0
            self.sessions = 0

        def begin_candidate(self) -> None:
            self.sessions += 1

        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            self.calls += 1
            return _bundle(MATCH)

    client = CountingClient()
    result = generate(
        _episodes(),
        client,
        candidate_count=3,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert client.sessions == 3
    assert client.calls == 6
    assert [report.index for report in result.candidates] == [1, 2, 3]
    assert [rollout.epoch for rollout in result.rollouts] == [1, 2, 3]
    assert result.selected_candidate in {1, 2, 3}


def test_a_rejected_program_is_returned_to_the_same_session():
    class RepairClient:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def complete(self, prompt: str) -> PolicyBundle:
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return _bundle("import sys\n\nclass Policy:\n    pass\n")
            return _bundle(MATCH)

    client = RepairClient()
    result = generate(
        _episodes(),
        client,
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert len(client.prompts) == 3
    assert "could not run the program" in client.prompts[1]
    assert "import sys" in client.prompts[1]
    assert result.selected_candidate == 1
    assert result.candidates[0].error is None
    assert result.candidates[0].held_out_error == 0.0
    assert result.policy_source is not None
    assert "import sys" not in result.policy_source


def test_a_candidate_fails_only_after_the_session_cannot_repair_the_program():
    class AlwaysRejected:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            self.calls += 1
            return _bundle("import sys\n\nclass Policy:\n    pass\n")

    client = AlwaysRejected()
    result = generate(
        _episodes(),
        client,
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert client.calls == 6
    assert result.selected_candidate is None
    assert result.candidates[0].error is not None
    assert "import sys" in result.candidates[0].error


def test_continuity_compares_consecutive_joint_targets():
    from neuracore.ml.code_policy.generate import _worker_checks

    frames = [
        CodePolicyFrame(
            frame=index,
            inputs={"JOINT_POSITIONS": {"joint": [0.0]}},
            outputs={"JOINT_TARGET_POSITIONS": {"joint": [[0.1], [0.2]]}},
        )
        for index in range(3)
    ]
    recording = CodePolicyRecording(
        recording_id="rec",
        recording_name="demo",
        robot_id="robot",
        frames=frames,
    )

    class Smooth:
        def predict(self, observation: dict, horizon: int) -> dict:
            del observation
            return {"JOINT_TARGET_POSITIONS": {"joint": [[0.1], [0.2]][:horizon]}}

    class Jump:
        def __init__(self) -> None:
            self.frame = 0

        def reset(self) -> None:
            self.frame = 0

        def predict(self, observation: dict, horizon: int) -> dict:
            del observation
            value = 0.1 if self.frame == 0 else 1.5
            self.frame += 1
            return {"JOINT_TARGET_POSITIONS": {"joint": [[value], [value]][:horizon]}}

    smooth, _ = _worker_checks(
        Smooth(), [recording], ["JOINT_TARGET_POSITIONS"], 2, None, 0.0
    )
    jumped, _ = _worker_checks(
        Jump(), [recording], ["JOINT_TARGET_POSITIONS"], 2, None, 0.0
    )

    assert smooth["execution_continuity"]["passed"] is True
    assert "JOINT_TARGET_POSITIONS" in smooth["execution_continuity"]["note"]
    assert jumped["execution_continuity"]["passed"] is False
    assert smooth["contact_pose"]["passed"] is True
    assert smooth["observation_independence"]["passed"] is True
    assert smooth["failure_recovery"]["passed"] is True


def _contact_recording() -> CodePolicyRecording:
    frames = []
    for index in range(8):
        closed = 3 <= index < 6
        grip = 1.0 if closed else 0.0
        arm = 1.0 if closed else (0.2 if index >= 6 else 0.0)
        frames.append(
            CodePolicyFrame(
                frame=index,
                inputs={"JOINT_POSITIONS": {"arm": [arm], "gripper_left": [grip]}},
                outputs={
                    "JOINT_TARGET_POSITIONS": {
                        "arm": [[arm], [arm]],
                        "gripper_left": [[grip], [grip]],
                    }
                },
            )
        )
    return CodePolicyRecording(
        recording_id="contact",
        recording_name="contact",
        robot_id="robot",
        frames=frames,
    )


def _contact_action(arm: float, grip: float, horizon: int) -> dict:
    return {
        "JOINT_TARGET_POSITIONS": {
            "arm": [[arm] for _ in range(horizon)],
            "gripper_left": [[grip] for _ in range(horizon)],
        }
    }


class _HonestContact:
    def reset(self) -> None:
        self.issued = 0
        self.closed = False

    def on_action_issued(self, action: dict) -> None:
        grip = action["JOINT_TARGET_POSITIONS"]["gripper_left"][0][0]
        self.closed = grip > 0.5
        self.issued += 1

    def predict(self, observation: dict, horizon: int) -> dict:
        arm_now = observation["inputs"]["JOINT_POSITIONS"]["arm"][0]
        close = 3 <= self.issued < 6
        if self.closed and arm_now < 0.5:
            close = False
        arm = 1.0 if close else (0.2 if self.issued >= 6 else 0.0)
        return _contact_action(arm, 1.0 if close else 0.0, horizon)


class _LeakyContact:
    def predict(self, observation: dict, horizon: int) -> dict:
        grip = observation["inputs"]["JOINT_POSITIONS"]["gripper_left"][0]
        arm = observation["inputs"]["JOINT_POSITIONS"]["arm"][0]
        close = grip > 0.5
        return _contact_action(arm, 1.0 if close else 0.0, horizon)


class _WrongPoseContact:
    def reset(self) -> None:
        self.issued = 0

    def on_action_issued(self, action: dict) -> None:
        del action
        self.issued += 1

    def predict(self, observation: dict, horizon: int) -> dict:
        del observation
        close = 3 <= self.issued < 6
        return _contact_action(0.0, 1.0 if close else 0.0, horizon)


class _NoRetryContact:
    def reset(self) -> None:
        self.issued = 0

    def on_action_issued(self, action: dict) -> None:
        del action
        self.issued += 1

    def predict(self, observation: dict, horizon: int) -> dict:
        del observation
        close = self.issued >= 3
        arm = 1.0 if close else 0.0
        return _contact_action(arm, 1.0 if close else 0.0, horizon)


def test_joint_contact_events_are_scored_without_assuming_open_is_low():
    from neuracore.ml.code_policy.generate import _worker_checks

    checks, lag = _worker_checks(
        _HonestContact(),
        [_contact_recording()],
        ["JOINT_TARGET_POSITIONS"],
        2,
        None,
        0.0,
    )

    assert lag == 0
    assert checks["skill_transitions"]["passed"] is True
    assert checks["contact_pose"]["passed"] is True
    assert checks["observation_independence"]["passed"] is True
    assert checks["failure_recovery"]["passed"] is True


def test_a_contact_command_that_waits_for_the_measured_actuator_fails():
    from neuracore.ml.code_policy.generate import _worker_checks

    checks, lag = _worker_checks(
        _LeakyContact(),
        [_contact_recording()],
        ["JOINT_TARGET_POSITIONS"],
        2,
        None,
        0.0,
    )

    assert lag == 0
    assert checks["skill_transitions"]["passed"] is True
    assert checks["observation_independence"]["passed"] is False


def test_contact_pose_fails_when_the_other_joints_miss_the_grasp():
    from neuracore.ml.code_policy.generate import _worker_checks

    checks, lag = _worker_checks(
        _WrongPoseContact(),
        [_contact_recording()],
        ["JOINT_TARGET_POSITIONS"],
        2,
        None,
        0.0,
    )

    assert lag == 0
    assert checks["skill_transitions"]["passed"] is True
    assert checks["contact_pose"]["passed"] is False


def test_recovery_fails_when_the_policy_keeps_contact_after_the_scene_rewinds():
    from neuracore.ml.code_policy.generate import _worker_checks

    checks, _ = _worker_checks(
        _NoRetryContact(),
        [_contact_recording()],
        ["JOINT_TARGET_POSITIONS"],
        2,
        None,
        0.0,
    )

    assert checks["failure_recovery"]["passed"] is False


def test_open_amount_contact_events_still_count():
    from neuracore.ml.code_policy.generate import _worker_checks

    frames = []
    for index in range(6):
        opened = 0.0 if 2 <= index < 4 else 1.0
        frames.append(
            CodePolicyFrame(
                frame=index,
                inputs={
                    "JOINT_POSITIONS": {"arm": [float(index)]},
                    "PARALLEL_GRIPPER_OPEN_AMOUNTS": {"left": [opened]},
                },
                outputs={
                    "JOINT_TARGET_POSITIONS": {"arm": [[float(index)], [float(index)]]},
                    "PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS": {
                        "left": [[opened], [opened]]
                    },
                },
            )
        )
    recording = CodePolicyRecording(
        recording_id="open",
        recording_name="open",
        robot_id="robot",
        frames=frames,
    )

    class CopyOpen:
        def predict(self, observation: dict, horizon: int) -> dict:
            opened = observation["inputs"]["PARALLEL_GRIPPER_OPEN_AMOUNTS"]["left"][0]
            arm = observation["inputs"]["JOINT_POSITIONS"]["arm"][0]
            return {
                "JOINT_TARGET_POSITIONS": {
                    "arm": [[arm] for _ in range(horizon)],
                },
                "PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS": {
                    "left": [[opened] for _ in range(horizon)],
                },
            }

    checks, lag = _worker_checks(
        CopyOpen(),
        [recording],
        ["JOINT_TARGET_POSITIONS", "PARALLEL_GRIPPER_TARGET_OPEN_AMOUNTS"],
        2,
        None,
        0.0,
    )

    assert lag == 0
    assert checks["skill_transitions"]["passed"] is True
    assert checks["observation_independence"]["passed"] is False


def test_agent_checks_stay_when_the_worker_disagrees():
    failed = {name: dict(row) for name, row in _CHECKS.items()}
    failed["skill_transitions"] = {
        "passed": False,
        "note": "The close was late.",
    }

    class DisagreeingClient:
        def __init__(self) -> None:
            self.calls = 0
            self.prompts: list[str] = []

        def complete(self, prompt: str) -> PolicyBundle:
            self.calls += 1
            self.prompts.append(prompt)
            return PolicyBundle(
                policy_source=MATCH,
                fit_source="from policy import Policy\n",
                parameters="{}",
                fit_report=json.dumps({"checks": failed}),
                readme="The demonstrations show the motion.\n",
            )

    client = DisagreeingClient()
    result = generate(
        _episodes(),
        client,
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    report = json.loads(result.fit_report or "{}")
    assert client.calls == 6
    assert report["checks"]["skill_transitions"]["passed"] is False
    assert report["checks"]["skill_transitions"]["note"] == "The close was late."
    assert report["worker"]["checks"]["skill_transitions"]["passed"] is True
    assert report["worker"]["checks_passed"] is False
    assert "agent skill_transitions" in client.prompts[1]
