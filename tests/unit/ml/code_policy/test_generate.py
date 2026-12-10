"""A stub program's predictions are the rollout JSON the playback console reads."""

from neuracore_types import (
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    DataType,
    PolicyRollout,
)

from neuracore.ml.code_policy.generate import _prompt, generate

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


def test_stub_predictions_match_the_rollout_the_console_reads():
    result = generate(
        _episodes(),
        FakeModelClient([REJECTED, STUB, STUB]),
        candidate_count=2,
        horizon=2,
        input_types=["JOINT_POSITIONS"],
        output_types=["JOINT_POSITIONS"],
    )

    assert result.selected_candidate == 2
    assert result.policy_source is not None
    assert "import socket" not in result.policy_source
    assert result.candidates[0].error
    assert result.candidates[1].held_out_error == 2.5
    assert [rollout.epoch for rollout in result.rollouts] == [2]

    rollout = PolicyRollout.model_validate(result.rollouts[0].rollouts[0].model_dump())
    series = rollout.series[DataType.JOINT_POSITIONS]["joint"]
    assert series.predicted == [0.0, 0.0]
    assert series.ground_truth == [1.0, 2.0]
    assert rollout.recording_id == "rec"
    assert rollout.frame == 0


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
        def complete(self, prompt: str) -> str:
            del prompt
            return source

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
