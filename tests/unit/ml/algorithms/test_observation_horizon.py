"""Every algorithm trains and infers on a multi-frame observation window.

Inputs carry ``H_obs`` frames of every observation the algorithm supports in
this test. Action encoders read that history. Done heads read the current
frame only.
"""

import os
from copy import deepcopy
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
    model_cls: type, model_config: dict, *, with_done: bool = False
) -> tuple[torch.nn.Module, BatchedTrainingSamples]:
    supported = model_cls.get_supported_input_data_types()
    input_types = [t for t in HISTORY_INPUTS if t in supported]
    output_types = [DataType.JOINT_TARGET_POSITIONS]
    robot_outputs: dict[DataType, dict] = {data_type: {} for data_type in output_types}
    if with_done:
        output_types = [*output_types, DataType.DONE]
        # A robot logs exactly one done flag.
        robot_outputs[DataType.DONE] = {0: "done"}
    input_description: CrossEmbodimentDescription = {
        "robot_1": {data_type: {} for data_type in input_types}
    }
    output_description: CrossEmbodimentDescription = {"robot_1": robot_outputs}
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
    _assert_early_frame_reaches_the_action_encoder(model, batch)


def _with_early_joint(
    batch: BatchedTrainingSamples, early: float
) -> BatchedTrainingSamples:
    """Copy the batch with a new oldest joint frame and a shared current frame.

    The dummy masks are zero, which would hide the values, so joint and gripper
    masks are set present.
    """
    batch = deepcopy(batch)
    joints = []
    for item in batch.inputs[DataType.JOINT_POSITIONS]:
        value = item.value.clone()
        value[:, 0, :] = early
        value[:, -1, :] = 0.25
        joints.append(item.model_copy(update={"value": value}))
    batch.inputs[DataType.JOINT_POSITIONS] = joints
    for data_type in (
        DataType.JOINT_POSITIONS,
        DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS,
    ):
        if data_type in batch.inputs_mask:
            batch.inputs_mask[data_type] = torch.ones_like(batch.inputs_mask[data_type])
    return batch


def _inference(batch: BatchedTrainingSamples) -> BatchedInferenceInputs:
    return BatchedInferenceInputs(
        inputs=batch.inputs, inputs_mask=batch.inputs_mask, batch_size=BS
    )


def _assert_early_frame_reaches_the_action_encoder(
    model: torch.nn.Module, batch: BatchedTrainingSamples
) -> None:
    """An early frame must change conditioning while the current frame stays."""
    early = _with_early_joint(batch, 0.0)
    changed = _with_early_joint(batch, 1.0)
    if hasattr(model, "_encode_proprio") and not hasattr(model, "_combine_proprio"):
        features_a, state_a = model._encode_proprio(_inference(early))
        features_b, state_b = model._encode_proprio(_inference(changed))
        assert state_a.shape[0] == BS and state_a.dim() == 2
        assert torch.allclose(state_a, state_b)
        assert not torch.allclose(
            features_a[DataType.JOINT_POSITIONS],
            features_b[DataType.JOINT_POSITIONS],
        )
        return

    state_a = model._combine_proprio(_inference(early))
    state_b = model._combine_proprio(_inference(changed))
    assert not torch.allclose(state_a, state_b)
    if state_a.dim() == 3:
        assert state_a.shape[1] == H_OBS
        assert torch.allclose(state_a[:, -1], state_b[:, -1])
        assert not torch.allclose(state_a[:, 0], state_b[:, 0])
    else:
        width = model.proprio_dim
        assert torch.allclose(state_a[:, -width:], state_b[:, -width:])
        assert not torch.allclose(state_a[:, :width], state_b[:, :width])
    if hasattr(model, "hidden_dim") and hasattr(model, "_proprio_token_sequence"):
        reference = torch.zeros(BS, model.hidden_dim, device=DEVICE)
        tokens, _positions = model._proprio_token_sequence(state_a, BS, reference)
        assert tokens.shape[0] == H_OBS
    if hasattr(model, "proprio_mlp"):
        tokens = model._proprio_token_sequence(_inference(early), augment=False)
        assert tokens.shape[1] == H_OBS


def _sensitize_done_head(model: torch.nn.Module) -> None:
    """Give the done head a nonzero response to every input it reads."""
    torch.nn.init.zeros_(model.done_token_score.weight)
    torch.nn.init.zeros_(model.done_token_score.bias)
    for module in model.done_head:
        if isinstance(module, torch.nn.Linear):
            torch.nn.init.constant_(module.weight, 0.01)
            torch.nn.init.zeros_(module.bias)
    torch.nn.init.constant_(model.done_proprio_to_logits.weight, 0.1)
    torch.nn.init.zeros_(model.done_proprio_to_logits.bias)


def _views_with(
    num_cameras: int,
    time_steps: int,
    width: int,
    camera: int,
    step: int,
    value: float,
) -> list[torch.Tensor]:
    """One embedding per view, with a single camera frame set to ``value``."""
    views = [torch.zeros(BS, 2, width) for _ in range(num_cameras * time_steps)]
    views[camera * time_steps + step] = torch.full((BS, 2, width), value)
    return views


def _assert_pi_done_head_ignores_earlier_frames(model: torch.nn.Module) -> None:
    """Pi0 and Pi05 pool the last step of each camera, not a suffix of views."""
    num_cameras = len(model.rgb_input_statistics)
    time_steps = model.input_observation_horizon
    assert num_cameras >= 2
    assert time_steps >= 2
    width = model.done_token_score.in_features
    _sensitize_done_head(model)
    masks = [torch.ones(BS) for _ in range(num_cameras * time_steps)]
    proprio = torch.zeros(BS, time_steps, model.max_state_dim)
    proprio[:, -1] = 0.25
    zeros = [torch.zeros(BS, 2, width) for _ in range(num_cameras * time_steps)]

    def predict(views: list[torch.Tensor], state: torch.Tensor) -> torch.Tensor:
        return model._predict_done_logits(views, masks, state)

    model.eval()
    with torch.no_grad():
        base = predict(zeros, proprio)
        early_image = predict(
            _views_with(num_cameras, time_steps, width, 0, 0, 5.0), proprio
        )
        # The last camera's previous frame sits in a suffix of one view per
        # camera. The current frame of camera 0 does not.
        suffix_image = predict(
            _views_with(
                num_cameras, time_steps, width, num_cameras - 1, time_steps - 2, 5.0
            ),
            proprio,
        )
        current_image = predict(
            _views_with(num_cameras, time_steps, width, 0, time_steps - 1, 5.0),
            proprio,
        )
        early_state = proprio.clone()
        early_state[:, 0] = 1.0
        current_state = proprio.clone()
        current_state[:, -1] = 0.9
        early_proprio = predict(zeros, early_state)
        current_proprio = predict(zeros, current_state)

    assert torch.allclose(base, early_image)
    assert torch.allclose(base, suffix_image)
    assert not torch.allclose(base, current_image)
    assert torch.allclose(base, early_proprio)
    assert not torch.allclose(base, current_proprio)


def _assert_groot_done_head_ignores_earlier_frames(model: torch.nn.Module) -> None:
    """Groot's current frame is the last step of each camera's token block."""
    from neuracore.ml.algorithms.groot.image_processor import NUM_IMAGE_TOKENS_PER_IMAGE

    num_cameras = len(model.input_dataset_statistics[DataType.RGB_IMAGES])
    time_steps = model.input_observation_horizon
    assert num_cameras >= 2
    assert time_steps >= 2
    width = model.done_token_score.in_features
    tokens = NUM_IMAGE_TOKENS_PER_IMAGE
    length = num_cameras * time_steps * tokens + 4
    image_mask = torch.zeros(BS, length, dtype=torch.bool)
    image_mask[:, : num_cameras * time_steps * tokens] = True
    attention = torch.ones(BS, length, dtype=torch.bool)
    _sensitize_done_head(model)
    proprio = torch.zeros(BS, time_steps, model.max_state_dim)
    proprio[:, -1] = 0.25

    def context(camera: int, step: int, value: float) -> torch.Tensor:
        hidden = torch.zeros(BS, length, width)
        start = (camera * time_steps + step) * tokens
        hidden[:, start : start + tokens] = value
        hidden[:, num_cameras * time_steps * tokens :] = 3.0
        return hidden

    def predict(hidden: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return model._predict_done_logits(
            hidden,
            attention,
            image_mask,
            state,
            num_cameras=num_cameras,
            time_steps=time_steps,
        )

    model.eval()
    with torch.no_grad():
        base = predict(context(0, 0, 0.0), proprio)
        early_image = predict(context(0, 0, 5.0), proprio)
        suffix_image = predict(context(num_cameras - 1, time_steps - 2, 5.0), proprio)
        current_image = predict(context(0, time_steps - 1, 5.0), proprio)
        early_state = proprio.clone()
        early_state[:, 0] = 1.0
        current_state = proprio.clone()
        current_state[:, -1] = 0.9
        early_proprio = predict(context(0, 0, 0.0), early_state)
        current_proprio = predict(context(0, 0, 0.0), current_state)

    assert torch.allclose(base, early_image)
    assert torch.allclose(base, suffix_image)
    assert not torch.allclose(base, current_image)
    assert torch.allclose(base, early_proprio)
    assert not torch.allclose(base, current_proprio)


def _record_done_inputs(model: torch.nn.Module) -> list[dict[str, int | None]]:
    """Record the observation window each done-head call receives."""
    recorded: list[dict[str, int | None]] = []
    original = model._predict_done_logits
    if type(model).__name__ == "Groot":

        def wrapped(*args: object, **kwargs: object) -> torch.Tensor:
            image_mask = cast(torch.Tensor, args[2])
            proprio_state = cast(torch.Tensor, args[3])
            recorded.append({
                "num_cameras": cast(int, kwargs["num_cameras"]),
                "time_steps": cast(int, kwargs["time_steps"]),
                "image_tokens": int(image_mask[0].sum()),
                "proprio_dim": proprio_state.dim(),
            })
            return original(*args, **kwargs)

    else:

        def wrapped(
            image_embs: list[torch.Tensor],
            image_masks: list[torch.Tensor],
            proprio_state: torch.Tensor | None = None,
        ) -> torch.Tensor:
            recorded.append({
                "n_views": len(image_embs),
                "proprio_dim": (None if proprio_state is None else proprio_state.dim()),
            })
            return original(image_embs, image_masks, proprio_state)

    model._predict_done_logits = wrapped
    return recorded


@pytest.mark.parametrize("model_factory, model_config", ALGORITHMS)
def test_done_head_uses_the_current_frame_of_the_window(
    model_factory, model_config: dict
) -> None:
    model, batch = _build(
        model_factory(),
        {**model_config, "done_use_proprio": True},
        with_done=True,
    )
    assert model.done_head is not None
    assert model.done_proprio_to_logits is not None

    name = type(model).__name__
    if name in {"Pi0", "Pi05"}:
        _assert_pi_done_head_ignores_earlier_frames(model)
    elif name == "Groot":
        _assert_groot_done_head_ignores_earlier_frames(model)
    recorded = _record_done_inputs(model) if name in {"Pi0", "Pi05", "Groot"} else None

    model.eval()
    with torch.no_grad():
        prediction = model(_inference(batch))
    done = prediction[DataType.DONE][0].done
    assert done.shape == (BS, 1, 1)
    assert ((done >= 0) & (done <= 1)).all()

    model.train()
    output = model.training_step(batch)
    assert torch.isfinite(sum(output.losses.values()))
    sum(output.losses.values()).backward()

    if recorded is None:
        return
    assert len(recorded) == 2
    num_cameras = len(batch.inputs[DataType.RGB_IMAGES])
    if name == "Groot":
        from neuracore.ml.algorithms.groot.image_processor import (
            NUM_IMAGE_TOKENS_PER_IMAGE,
        )

        expected_tokens = num_cameras * H_OBS * NUM_IMAGE_TOKENS_PER_IMAGE
        assert all(
            call["num_cameras"] == num_cameras
            and call["time_steps"] == H_OBS
            and call["image_tokens"] == expected_tokens
            and call["proprio_dim"] == 3
            for call in recorded
        )
    else:
        assert all(
            call["n_views"] == num_cameras * H_OBS and call["proprio_dim"] == 3
            for call in recorded
        )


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
