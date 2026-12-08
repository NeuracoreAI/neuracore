"""Every algorithm trains and infers on a multi-frame observation window.

Inputs carry ``H_obs`` frames of RGB and joint/gripper history, so this covers
both image history and joint-position history.
"""

import os
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from huggingface_hub import get_token
from neuracore_types import (
    BatchedNCData,
    BatchedRGBData,
    CrossEmbodimentDescription,
    DataType,
    ModelInitDescription,
)
from ordered_set import OrderedSet
from torch.utils.data import DataLoader

from neuracore.ml import BatchedInferenceInputs, BatchedTrainingSamples
from neuracore.ml.datasets.pytorch_dummy_dataset import PytorchDummyDataset
from neuracore.ml.utils.algorithm_loader import AlgorithmLoader

H_OBS = 3
BS = 2
OUTPUT_PREDICTION_HORIZON = 4
# CPU keeps the VLA models within memory and makes the tests deterministic.
DEVICE = torch.device("cpu")
ALGORITHMS_DIR = Path(__file__).resolve().parents[4] / "neuracore/ml/algorithms"

HISTORY_INPUTS = (
    DataType.JOINT_POSITIONS,
    DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
    DataType.RGB_IMAGES,
)

requires_hf_auth = pytest.mark.skipif(
    os.environ.get("CI", "false").lower() == "true" and get_token() is None,
    reason="CI without Hugging Face auth cannot access gated paligemma tokenizer",
)


def _act() -> type:
    from neuracore.ml.algorithms.act.act import ACT

    return ACT


def _cnnmlp() -> type:
    from neuracore.ml.algorithms.cnnmlp.cnnmlp import CNNMLP

    return CNNMLP


def _diffusion_policy() -> type:
    from neuracore.ml.algorithms.diffusion_policy.diffusion_policy import (
        DiffusionPolicy,
    )

    return DiffusionPolicy


def _pi0() -> type:
    AlgorithmLoader(ALGORITHMS_DIR / "pi0").install_requirements()
    from neuracore.ml.algorithms.pi0.pi0 import Pi0

    return Pi0


def _pi05() -> type:
    AlgorithmLoader(ALGORITHMS_DIR / "pi05").install_requirements()
    from neuracore.ml.algorithms.pi05.pi05 import Pi05

    return Pi05


def _groot() -> type:
    AlgorithmLoader(ALGORITHMS_DIR / "groot").install_requirements()
    from neuracore.ml.algorithms.groot.groot import Groot

    return Groot


GEMMA_TINY: dict[str, Any] = {
    "paligemma_variant": "gemma_tiny",
    "action_expert_variant": "gemma_tiny",
    "use_pretrained_weights": False,
    "num_inference_steps": 1,
    "vlm_max_text_tokens": 4,
    "compile_model": False,
    "gradient_checkpointing": False,
    "dtype": "float32",
}

ALGORITHMS = [
    pytest.param(_act, {}, id="act"),
    pytest.param(_cnnmlp, {}, id="cnnmlp"),
    pytest.param(
        _diffusion_policy,
        {
            "num_train_timesteps": 1,
            "num_inference_steps": 1,
            "hidden_dim": 64,
            "unet_n_groups": 4,
            "unet_down_dims": [128, 256],
        },
        id="diffusion_policy",
    ),
    pytest.param(_pi0, GEMMA_TINY, id="pi0", marks=pytest.mark.slow),
    pytest.param(
        _pi05,
        {**GEMMA_TINY, "discrete_state_input": True},
        id="pi05",
        marks=[pytest.mark.slow, requires_hf_auth],
    ),
    pytest.param(
        _groot,
        {
            "use_pretrained_weights": False,
            "use_tiny_vlm": True,
            "num_denoising_steps": 1,
            "num_dit_layers": 2,
            "num_attention_heads": 2,
            "attention_head_dim": 16,
            "dit_output_dim": 32,
            "backbone_embedding_dim": 64,
            "gradient_checkpointing": False,
        },
        id="groot",
        marks=pytest.mark.slow,
    ),
]


def _build(
    model_cls: type, model_config: dict
) -> tuple[torch.nn.Module, BatchedTrainingSamples]:
    supported = model_cls.get_supported_input_data_types()
    input_types = [t for t in HISTORY_INPUTS if t in supported]
    output_types = [DataType.JOINT_TARGET_POSITIONS]
    input_description: CrossEmbodimentDescription = {
        "robot_1": {data_type: {} for data_type in input_types}
    }
    output_description: CrossEmbodimentDescription = {
        "robot_1": {data_type: {} for data_type in output_types}
    }
    dataset = PytorchDummyDataset(
        num_samples=4,
        input_cross_embodiment_description=input_description,
        output_cross_embodiment_description=output_description,
        input_observation_horizon=H_OBS,
        output_prediction_horizon=OUTPUT_PREDICTION_HORIZON,
    )
    model = model_cls(
        model_init_description=ModelInitDescription(
            input_data_types=OrderedSet(input_types),
            output_data_types=OrderedSet(output_types),
            input_dataset_statistics=dataset.dataset_statistics["input"],
            output_dataset_statistics=dataset.dataset_statistics["output"],
            input_observation_horizon=H_OBS,
            output_prediction_horizon=OUTPUT_PREDICTION_HORIZON,
        ),
        **model_config,
    )
    loader = DataLoader(dataset, batch_size=BS, collate_fn=dataset.collate_fn)
    # ``.to`` also converts uint8 dummy frames to float, as training does.
    batch = cast(BatchedTrainingSamples, next(iter(loader))).to(DEVICE)
    return model.to(DEVICE), batch


@pytest.mark.parametrize("model_factory, model_config", ALGORITHMS)
def test_forward_backward_with_observation_history(
    model_factory, model_config: dict
) -> None:
    model, batch = _build(model_factory(), model_config)

    # The window really is H_obs frames long for every history input.
    for data_type in HISTORY_INPUTS:
        for item in batch.inputs.get(data_type, []):
            tensor = next(
                value
                for value in vars(item).values()
                if isinstance(value, torch.Tensor)
            )
            assert tensor.shape[1] == H_OBS, (data_type, tensor.shape)

    model.eval()
    with torch.no_grad():
        prediction = model(
            BatchedInferenceInputs(
                inputs=batch.inputs, inputs_mask=batch.inputs_mask, batch_size=BS
            )
        )
    for tensors in prediction.values():
        for tensor in tensors:
            assert isinstance(tensor, BatchedNCData)

    model.train()
    output = model.training_step(batch)
    loss = sum(output.losses.values())
    assert torch.isfinite(loss)
    loss.backward()


def test_act_distinguishes_frame_order() -> None:
    """Reversing the RGB history must change what ACT encodes.

    Without a temporal embedding the image tokens of all frames share the
    same positional encoding, so self-attention is invariant to frame order
    and the model cannot tell which way an object is moving.
    """
    model, batch = _build(_act(), {"dropout": 0.0})
    model.eval()
    assert model.temporal_pos_embed is not None
    assert model.temporal_pos_embed.shape[0] == H_OBS

    def encode(rgb: list[BatchedRGBData]) -> torch.Tensor:
        """Encoder output at the latent and state tokens, which every action
        query attends to. Dummy output statistics make decoded actions all
        zero, so the comparison is made before decoding."""
        latent = torch.zeros(BS, model.hidden_dim)
        # The dummy embodiment names no cameras, so its mask is all zeros.
        camera_mask = torch.ones_like(batch.inputs_mask[DataType.RGB_IMAGES])
        states = model._combine_proprio(
            BatchedInferenceInputs(
                inputs=batch.inputs, inputs_mask=batch.inputs_mask, batch_size=BS
            )
        )
        with torch.no_grad():
            memory, _vision_cond = model._encode_visual(
                states, rgb, camera_mask, latent
            )
        return memory[:2]

    # Dummy frames are blank, so give each frame distinct content.
    generator = torch.Generator().manual_seed(0)
    rgb = [
        item.model_copy(
            update={"frame": torch.rand(item.frame.shape, generator=generator)}
        )
        for item in cast(list[BatchedRGBData], batch.inputs[DataType.RGB_IMAGES])
    ]
    reversed_rgb = [
        item.model_copy(update={"frame": item.frame.flip(1)}) for item in rgb
    ]
    assert not torch.allclose(encode(rgb), encode(reversed_rgb))

    # Sanity check: without the temporal embedding the order is invisible.
    model.temporal_pos_embed = None
    assert torch.allclose(encode(rgb), encode(reversed_rgb), atol=1e-5)


def test_act_rejects_wrong_frame_count() -> None:
    model, batch = _build(_act(), {})
    model.eval()
    rgb = cast(list[BatchedRGBData], batch.inputs[DataType.RGB_IMAGES])
    inputs = dict(batch.inputs)
    inputs[DataType.RGB_IMAGES] = [
        item.model_copy(update={"frame": item.frame[:, -1:]}) for item in rgb
    ]
    with pytest.raises(ValueError, match="input_observation_horizon"):
        with torch.no_grad():
            model(
                BatchedInferenceInputs(
                    inputs=inputs, inputs_mask=batch.inputs_mask, batch_size=BS
                )
            )
