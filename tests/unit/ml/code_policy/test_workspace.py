"""The demonstration directory keeps every synchronized step and its JPEG."""

import base64
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from neuracore_types import CodePolicyProvider, DataType
from neuracore_types.code_policy.code_policy_requests import CodePolicyJobRequest
from PIL import Image
from pydantic import ValidationError

from neuracore.ml.code_policy.clients import PolicyBundle, run_claude_cli, run_grok_cli
from neuracore.ml.code_policy.runtime import PolicyRejected, load_fit, load_policy
from neuracore.ml.code_policy.workspace import (
    WorkspaceFrames,
    WorkspaceRecording,
    WorkspaceStep,
    recording_from_synced,
    write_workspace,
)

_STREAM_JSON_OK = '{"type":"result","subtype":"success","is_error":false,"result":""}\n'


@pytest.fixture(autouse=True)
def _stub_claude_cli_version(monkeypatch):
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._claude_cli_version",
        lambda: "2.1.0",
    )


class _FakeClaudeProcess:
    def __init__(self) -> None:
        self.returncode = 0
        self.stdin = StringIO()
        self.stdout = StringIO(_STREAM_JSON_OK)
        self.stderr = StringIO("")

    def wait(self, timeout=None) -> int:
        del timeout
        return self.returncode


def _request(**overrides):
    payload = {
        "name": "policy",
        "dataset_id": "dataset",
        "provider": CodePolicyProvider.ANTHROPIC,
        "model": "sonnet",
        "input_data_types": [DataType.JOINT_POSITIONS],
        "output_data_types": [DataType.JOINT_POSITIONS],
    }
    payload.update(overrides)
    return CodePolicyJobRequest(**payload)


def test_frequency_matches_the_training_options():
    assert _request().frequency == 50
    assert _request(frequency=5).frequency == 5
    with pytest.raises(ValidationError):
        _request(frequency=7)


def test_empty_grok_key_is_accepted():
    request = _request(provider=CodePolicyProvider.GROK, model="grok-4.7")
    assert request.api_key == ""


def test_empty_openai_key_is_rejected():
    with pytest.raises(ValidationError, match="Enter the API key"):
        _request(provider=CodePolicyProvider.OPENAI, model="gpt-test")


def test_empty_qwen_key_is_rejected():
    with pytest.raises(ValidationError, match="Enter the API key"):
        _request(provider=CodePolicyProvider.QWEN, model="qwen4")


def test_workspace_writes_every_step_and_the_camera_frame(tmp_path: Path):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[0, 0] = (1, 2, 3)
    recordings = [
        WorkspaceRecording(
            recording_id="fit-rec",
            robot_id="robot",
            steps=[
                WorkspaceStep(
                    index=index,
                    timestamp=float(index),
                    inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
                    values={
                        "JOINT_POSITIONS": {"joint": [float(index)]},
                        "JOINT_TARGET_POSITIONS": {"joint": [float(index + 1)]},
                    },
                    images={"cam": image},
                )
                for index in range(3)
            ],
        ),
        WorkspaceRecording(
            recording_id="held-rec",
            robot_id="robot",
            steps=[
                WorkspaceStep(
                    index=index,
                    timestamp=float(index),
                    inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
                    values={
                        "JOINT_POSITIONS": {"joint": [float(index)]},
                        "JOINT_TARGET_POSITIONS": {"joint": [float(index + 1)]},
                    },
                )
                for index in range(3)
            ],
        ),
    ]

    episodes = write_workspace(
        tmp_path,
        recordings,
        ["JOINT_POSITIONS", "RGB_IMAGES"],
        ["JOINT_TARGET_POSITIONS"],
        horizon=2,
        frequency=50,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["frequency"] == 50
    assert manifest["fit_recording_ids"] == ["fit-rec"]
    assert manifest["held_out_recording_ids"] == ["held-rec"]
    steps_path = tmp_path / "recordings" / "fit-rec" / "steps.jsonl"
    steps = steps_path.read_text().splitlines()
    assert len(steps) == 1
    assert json.loads(steps[0])["frame"] == 0
    assert (tmp_path / "recordings" / "fit-rec" / "rgb" / "cam" / "0.jpg").is_file()
    assert episodes.recordings[0].frames[0].frame == 0
    assert recordings[0].steps[0].images == {}
    loaded = WorkspaceFrames(tmp_path).get("fit-rec").get(0)
    assert "cam" in loaded
    assert loaded["cam"].shape == image.shape
    assert WorkspaceFrames(tmp_path).get("held-rec").get(0) == {}


def test_synced_recording_writes_each_frame_and_drops_it(tmp_path: Path):
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[0, 0] = (4, 5, 6)

    class _Camera:
        def __init__(self, frame: np.ndarray) -> None:
            self.frame = frame

    class _Point:
        def __init__(self) -> None:
            self.timestamp = 0.0
            self.data = {DataType.RGB_IMAGES: {"cam": _Camera(image)}}

    class _Recording:
        id = "rec"
        robot_id = "robot"

        def __len__(self) -> int:
            return 1

        def __getitem__(self, index: int) -> _Point:
            assert index == 0
            return _Point()

    recording = recording_from_synced(
        _Recording(),
        [DataType.RGB_IMAGES.value],
        [],
        image_directory=tmp_path,
    )

    assert recording.steps[0].images == {}
    path = tmp_path / "recordings" / "rec" / "rgb" / "cam" / "0.jpg"
    assert path.is_file()
    loaded = WorkspaceFrames(tmp_path).get("rec").get(0)["cam"]
    assert loaded.shape == (2, 2, 3)
    assert loaded.dtype == np.uint8


def test_workspace_cli_returns_policy_py(tmp_path: Path, monkeypatch):
    def fake_popen(command, stdin, stdout, stderr, text, cwd):
        del stdin, stdout, stderr, text
        assert "Read,Write,Edit,Bash,Glob,Grep" in command
        assert command[command.index("--permission-mode") + 1] == "acceptEdits"
        assert command[command.index("--allowedTools") + 1] == (
            "Read,Write,Edit,Bash,Glob,Grep"
        )
        assert command[command.index("--output-format") + 1] == "stream-json"
        assert "--bare" not in command
        assert cwd == str(tmp_path)
        policy = tmp_path / "policy.py"
        policy.write_text("class Policy:\n    pass\n", encoding="utf-8")
        fit = tmp_path / "fit.py"
        fit.write_text("from policy import Policy\n", encoding="utf-8")
        (tmp_path / "parameters.json").write_text("{}\n", encoding="utf-8")
        (tmp_path / "fit_report.json").write_text("{}\n", encoding="utf-8")
        (tmp_path / "README.md").write_text("Goals.\n", encoding="utf-8")
        return _FakeClaudeProcess()

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr("neuracore.ml.code_policy.clients.subprocess.Popen", fake_popen)

    bundle = run_claude_cli("sonnet", "write a policy", str(tmp_path))
    assert isinstance(bundle, PolicyBundle)
    assert bundle.policy_source == "class Policy:\n    pass\n"
    assert bundle.fit_source.startswith("from policy import")
    assert bundle.readme == "Goals.\n"


def test_workspace_cli_keeps_a_named_figure(tmp_path: Path, monkeypatch):
    image = Image.new("RGB", (2, 2), (1, 2, 3))
    (tmp_path / "checks").mkdir()
    image.save(tmp_path / "checks" / "feature_robustness.png")
    (tmp_path / "checks" / "notes.png").write_bytes(b"not an image")
    report = {
        "checks": {
            "feature_robustness": {
                "passed": True,
                "note": "ok",
                "figures": [
                    "checks/feature_robustness.png",
                    "checks/notes.png",
                    "../secret.png",
                    "checks/missing.png",
                ],
            }
        }
    }
    (tmp_path / "policy.py").write_text("class Policy:\n    pass\n", encoding="utf-8")
    (tmp_path / "fit.py").write_text("from policy import Policy\n", encoding="utf-8")
    (tmp_path / "parameters.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "fit_report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "README.md").write_text("Goals.\n", encoding="utf-8")

    def fake_popen(command, stdin, stdout, stderr, text, cwd):
        del command, stdin, stdout, stderr, text, cwd
        return _FakeClaudeProcess()

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/claude"
    )
    monkeypatch.setattr("neuracore.ml.code_policy.clients.subprocess.Popen", fake_popen)

    bundle = run_claude_cli("sonnet", "write a policy", str(tmp_path))
    assert isinstance(bundle, PolicyBundle)
    assert list(bundle.figures) == ["checks/feature_robustness.png"]
    raw = base64.b64decode(bundle.figures["checks/feature_robustness.png"])
    assert raw.startswith(b"\x89PNG")


def test_workspace_grok_cli_returns_policy_py(tmp_path: Path, monkeypatch):
    def fake_popen(command, stdin, stdout, stderr, text, cwd=None, env=None):
        del stdin, stdout, stderr, text, env
        assert command[0] == "grok"
        assert command[command.index("--cwd") + 1] == str(tmp_path)
        assert command[command.index("--tools") + 1] == (
            "read_file,search_replace,list_dir,grep,run_terminal_cmd"
        )
        assert "web_search" in command[command.index("--disallowed-tools") + 1]
        assert cwd == str(tmp_path)
        prompt_file = tmp_path / "code_policy_prompt.txt"
        assert prompt_file.read_text(encoding="utf-8") == "write a policy"
        (tmp_path / "policy.py").write_text(
            "class Policy:\n    pass\n", encoding="utf-8"
        )
        (tmp_path / "fit.py").write_text(
            "from policy import Policy\n", encoding="utf-8"
        )
        (tmp_path / "parameters.json").write_text("{}\n", encoding="utf-8")
        (tmp_path / "fit_report.json").write_text("{}\n", encoding="utf-8")
        (tmp_path / "README.md").write_text("Goals.\n", encoding="utf-8")
        process = type("Process", (), {})()
        process.returncode = 0
        process.stdout = StringIO(
            '{"type":"end","stopReason":"EndTurn","sessionId":"s"}\n'
        )
        process.stderr = StringIO("")
        process.wait = lambda timeout=None: 0
        return process

    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients._grok_cli_version",
        lambda: "1.0.0",
    )
    monkeypatch.setattr(
        "neuracore.ml.code_policy.clients.shutil.which", lambda name: "/usr/bin/grok"
    )
    monkeypatch.setattr("neuracore.ml.code_policy.clients.subprocess.Popen", fake_popen)

    bundle = run_grok_cli("grok-4.7", "write a policy", str(tmp_path))
    assert isinstance(bundle, PolicyBundle)
    assert bundle.policy_source == "class Policy:\n    pass\n"
    assert bundle.fit_source.startswith("from policy import")
    assert bundle.readme == "Goals.\n"


def test_one_recording_holds_out_the_last_fifth(tmp_path: Path):
    recording = WorkspaceRecording(
        recording_id="only",
        robot_id="robot",
        steps=[
            WorkspaceStep(
                index=index,
                timestamp=float(index),
                inputs={"JOINT_POSITIONS": {"joint": [float(index)]}},
                values={"JOINT_TARGET_POSITIONS": {"joint": [float(index + 1)]}},
            )
            for index in range(6)
        ],
    )
    episodes = write_workspace(
        tmp_path,
        [recording],
        ["JOINT_POSITIONS"],
        ["JOINT_TARGET_POSITIONS"],
        horizon=1,
        frequency=15,
    )
    frames = episodes.recordings[0].frames
    assert len(frames) == 5
    assert [frame.held_out for frame in frames] == [False, False, False, False, True]
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["held_out_frames"] == {"only": [4]}
    last = json.loads(
        (tmp_path / "recordings" / "only" / "steps.jsonl").read_text().splitlines()[-1]
    )
    assert last["held_out"] is True


def test_runtime_allows_pil_and_rejects_a_fit_the_policy_cannot_run():
    load_policy("import PIL\nimport scipy\nimport re\n\nclass Policy:\n    pass\n")
    load_fit(
        "import re\nfrom policy import Policy\n",
        "class Policy:\n    pass\n",
    )
    with pytest.raises(PolicyRejected, match="cv2"):
        load_fit(
            "from policy import Policy\nimport cv2\n",
            "class Policy:\n    pass\n",
        )
    with pytest.raises(PolicyRejected, match="policy.py"):
        load_fit("import numpy\n", "class Policy:\n    pass\n")


def test_fit_may_read_the_workspace_and_the_policy_may_not():
    load_fit(
        "import os\nfrom policy import Policy\n\n"
        "def read():\n    return open('manifest.json')\n",
        "class Policy:\n    pass\n",
    )
    with pytest.raises(PolicyRejected, match="import os"):
        load_policy("import os\n\nclass Policy:\n    pass\n")
    with pytest.raises(PolicyRejected, match="open"):
        load_policy("class Policy:\n    def reset(self):\n        open('x')\n")
    with pytest.raises(PolicyRejected, match="import os"):
        load_fit("from policy import Policy\n", "import os\nclass Policy:\n    pass\n")
    with pytest.raises(PolicyRejected, match="socket"):
        load_fit(
            "from policy import Policy\nimport socket\n",
            "class Policy:\n    pass\n",
        )


def test_fit_may_name_its_own_file():
    load_fit(
        "import os\nfrom policy import Policy\npath = os.path.dirname(__file__)\n",
        "class Policy:\n    pass\n",
    )


def test_a_docstring_may_mention_open():
    load_policy(
        '"""This module never calls open() or imports os."""\n'
        "# import os\n"
        "class Policy:\n"
        "    pass\n"
    )
    with pytest.raises(PolicyRejected, match="open"):
        load_policy("class Policy:\n    def reset(self):\n        Image.open('x')\n")


def test_policy_may_take_the_first_value():
    source = (
        "import copy\n"
        "import dataclasses\n"
        "import enum\n"
        "def first(values):\n"
        "    try:\n"
        "        return next(iter(values))\n"
        "    except StopIteration:\n"
        "        return None\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.empty = first([])\n"
        "        self.one = first([1])\n"
        "        self.copied = copy.copy([self.one])\n"
    )
    policy = load_policy(source)
    assert policy.empty is None
    assert policy.one == 1
    assert policy.copied == [1]


def test_policy_may_read_parameters_through_globals():
    source = (
        "PARAMETERS = globals().get('PARAMETERS', None)\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.value = PARAMETERS['gain']\n"
    )
    policy = load_policy(source, '{"gain": 3}')
    assert policy.value == 3


def test_fit_may_import_io():
    load_fit(
        "import io\nfrom policy import Policy\n",
        "class Policy:\n    pass\n",
    )
    with pytest.raises(PolicyRejected, match="io"):
        load_policy("import io\n\nclass Policy:\n    pass\n")


def test_policy_may_call_id_on_parameters():
    source = (
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.key = id(PARAMETERS)\n"
        "    def predict(self, observation, horizon):\n"
        "        return id(PARAMETERS) == self.key\n"
    )
    policy = load_policy(source, '{"gain": 3}')
    assert isinstance(policy.key, int)
    assert policy.predict({}, 1) is True
    load_fit("from policy import Policy\n", source, '{"gain": 3}')


def test_policy_reads_injected_parameters():
    source = (
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.value = PARAMETERS['gain']\n"
    )
    policy = load_policy(source, '{"gain": 3}')
    assert policy.value == 3


def test_a_default_assignment_does_not_replace_fitted_constants():
    source = (
        "PARAMETERS = {'gain': 0}\n"
        "class Policy:\n"
        "    def __init__(self):\n"
        "        self.value = PARAMETERS['gain']\n"
    )
    policy = load_policy(source, '{"gain": 3}')
    assert policy.value == 3
