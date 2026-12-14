"""Tests for finding trainable parameters that receive no gradient."""

import random
import shutil
from pathlib import Path

import torch
from torch import nn

from neuracore.ml.utils.gradient_checks import (
    MAX_UNUSED_PARAMETERS_SHOWN,
    describe_parameters_without_gradients,
    find_parameters_without_gradients,
)
from neuracore.ml.utils.validate import run_validation

ALL_TYPES_MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "integration"
    / "ml"
    / "fixtures"
    / "all_types_model"
)
GRADIENT_ANCHOR = "        self.offset = nn.Parameter(torch.ones(1))\n"


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.used = nn.Linear(2, 1)
        self.unused = nn.Linear(2, 1)


def _backward_through_used(model: _Model) -> None:
    model.used(torch.ones(1, 2)).sum().backward()


def test_finds_parameters_left_out_of_the_loss():
    model = _Model()
    _backward_through_used(model)

    assert find_parameters_without_gradients(model) == [
        "unused.weight",
        "unused.bias",
    ]


def test_ignores_frozen_parameters():
    model = _Model()
    model.unused.requires_grad_(False)
    _backward_through_used(model)

    assert find_parameters_without_gradients(model) == []


def test_description_lists_names_and_the_fix():
    message = describe_parameters_without_gradients(["a.weight", "a.bias"])

    assert message.startswith("2 trainable parameter(s) received no gradient")
    assert "  - a.weight\n  - a.bias" in message
    assert "requires_grad=False" in message


def test_description_truncates_long_lists():
    names = [f"layer{i}.weight" for i in range(MAX_UNUSED_PARAMETERS_SHOWN + 5)]

    message = describe_parameters_without_gradients(names)

    assert f"  - layer{MAX_UNUSED_PARAMETERS_SHOWN - 1}.weight" in message
    assert f"  - layer{MAX_UNUSED_PARAMETERS_SHOWN}.weight" not in message
    assert "... and 5 more" in message


def test_validation_rejects_an_algorithm_with_unused_parameters(
    tmp_path: Path, mock_login
):
    """An upload whose model has a layer outside the loss must fail validation."""
    algorithm_dir = tmp_path / "algorithm"
    shutil.copytree(
        ALL_TYPES_MODEL_DIR,
        algorithm_dir,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    model_file = algorithm_dir / "model.py"
    source = model_file.read_text()
    assert source.count(GRADIENT_ANCHOR) == 1
    model_file.write_text(
        source.replace(
            GRADIENT_ANCHOR, GRADIENT_ANCHOR + "        self.unused = nn.Linear(2, 2)\n"
        )
    )

    algo_check, error_msg = run_validation(
        output_dir=tmp_path / "output",
        algorithm_dir=algorithm_dir,
        port=random.randint(10000, 20000),
        skip_endpoint_check=True,
        device=torch.device("cpu"),
    )

    assert "2 trainable parameter(s) received no gradient" in error_msg
    assert "  - unused.weight" in error_msg
    assert algo_check.successfully_forward_pass
    assert not algo_check.successfully_backward_pass
