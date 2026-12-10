"""A stub program's predictions are the rollout JSON the playback console reads."""

from neuracore_types import (
    CodePolicyEpisodes,
    CodePolicyFrame,
    CodePolicyRecording,
    DataType,
    PolicyRollout,
)

from neuracore.ml.code_policy.generate import generate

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
