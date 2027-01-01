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
        result = generate(
            _episodes(),
            FakeModelClient([_bundle(STUB), _bundle(STUB)]),
            candidate_count=1,
            horizon=2,
            input_types=["JOINT_POSITIONS"],
            output_types=["JOINT_POSITIONS"],
            correction_rounds=0,
        )

    assert result.selected_candidate == 1
    assert result.policy_source is not None
    assert "import socket" not in result.policy_source
    assert result.fit_source is not None and "import Policy" in result.fit_source
    assert result.candidates[0].held_out_error == 2.5
    report = json.loads(result.fit_report or "{}")
    assert report["worker"]["trajectory_error"] == 2.5
    assert set(report["worker"]["continuity"]) == {
        "quarter",
        "half",
        "three_quarter",
    }
    assert report["checks"]["feature_robustness"]["passed"] is True
    assert result.check_figures == {}
    assert [rollout.epoch for rollout in result.rollouts] == [1]
    assert "Writing candidate 1." in caplog.text
    assert "Scoring the returned program." in caplog.text
    assert "Held-out error" in caplog.text
    assert "Worker checks" in caplog.text

    rollout = PolicyRollout.model_validate(result.rollouts[0].rollouts[0].model_dump())
    series = rollout.series[DataType.JOINT_POSITIONS]["joint"]
    assert series.predicted == [0.0, 0.0]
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


def test_rollout_predicts_every_frame():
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

    assert [rollout.frame for rollout in rollouts] == [0, 1, 2, 3, 4]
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
        correction_rounds=0,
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
    assert "Replan only when" in text
    assert "every frame" in text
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
    assert report["worker"]["checks_passed"] is False


def test_each_model_reply_is_reported_before_the_next_starts():
    seen: list[PolicyBundle] = []

    class TwoReplies:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str) -> PolicyBundle:
            del prompt
            self.calls += 1
            if self.calls == 2:
                assert [bundle.readme for bundle in seen] == ["first\n"]
            bundle = _bundle(STUB)
            if self.calls == 1:
                bundle.readme = "first\n"
            elif self.calls == 2:
                bundle.readme = "second\n"
            else:
                bundle.readme = f"repair-{self.calls - 2}\n"
            return bundle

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
        "first\n",
        "second\n",
        "repair-1\n",
    ]


def test_correction_stops_after_one_round():
    class CountingClient:
        def __init__(self) -> None:
            self.calls = 0
            self.failures: list[str] = []

        def complete(self, prompt: str) -> PolicyBundle:
            self.calls += 1
            if "Correct policy.py" in prompt:
                self.failures.append(prompt)
            return _bundle(STUB)

    client = CountingClient()
    generate(
        _episodes(),
        client,
        candidate_count=1,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert client.calls == 3
    assert len(client.failures) == 1


def test_each_round_writes_the_requested_candidates_and_keeps_the_best():
    class CountingClient:
        def __init__(self) -> None:
            self.calls = 0
            self.correction_prompts = 0

        def complete(self, prompt: str) -> PolicyBundle:
            self.calls += 1
            if "Correct policy.py" in prompt:
                self.correction_prompts += 1
            return _bundle(STUB)

    client = CountingClient()
    result = generate(
        _episodes(),
        client,
        candidate_count=3,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
        correction_rounds=1,
    )

    # Three first-round candidates, one refit, then three correction candidates
    # because the stub fails the worker checks.
    assert client.calls == 7
    assert client.correction_prompts == 3
    assert [report.index for report in result.candidates] == [1, 2, 3, 4, 5, 6]
    assert result.selected_candidate in {1, 2, 3, 4, 5, 6}
