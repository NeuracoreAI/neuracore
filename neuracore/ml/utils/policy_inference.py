"""Policy Inference Module."""

import inspect
import logging
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from neuracore_types import (
    DATA_TYPE_TO_BATCHED_NC_DATA_CLASS,
    DATA_TYPE_TO_NC_DATA_CLASS,
    BatchedNCData,
    DataType,
    EmbodimentDescription,
    SynchronizedPoint,
)

from neuracore.core.auth import get_auth
from neuracore.core.const import API_URL
from neuracore.core.utils.download import download_to_cache
from neuracore.core.utils.embodiment_description_utils import (
    resolve_embodiment_descriptions_with_override,
)
from neuracore.core.utils.http_session import thread_local_session
from neuracore.ml import BatchedInferenceInputs
from neuracore.ml.preprocessing.base import PreprocessingConfiguration
from neuracore.ml.utils.device_utils import get_default_device
from neuracore.ml.utils.embodiment_names import assign_names_to_batches
from neuracore.ml.utils.nc_archive import load_model_from_nc_archive
from neuracore.ml.utils.observation_history import (
    SINGLE_POINT_HORIZON_ERROR,
    observation_horizon_from_description,
)
from neuracore.ml.utils.preprocessing import (
    apply_preprocessing_methods,
    validate_preprocessing_configuration,
)

if TYPE_CHECKING:
    from neuracore.ml.utils.real_time_chunking import RTCConfig

logger = logging.getLogger(__name__)


def _embodiment_name(indexed: object, index: int) -> str | None:
    """Return the sensor name at ``index`` from an embodiment spec."""
    if isinstance(indexed, dict):
        name = indexed.get(index)
        if name is None:
            name = indexed.get(str(index))
        return name
    if isinstance(indexed, list) and 0 <= index < len(indexed):
        return indexed[index]
    return None


def _custom_1d_traces(
    outputs: dict[DataType, list[BatchedNCData]],
    embodiment: EmbodimentDescription,
) -> dict[str, np.ndarray]:
    """CUSTOM_1D series keyed by embodiment name, each shape ``(T,)``."""
    items = outputs.get(DataType.CUSTOM_1D) or []
    names = embodiment.get(DataType.CUSTOM_1D) or {}
    traces: dict[str, np.ndarray] = {}
    for index, name in names.items():
        slot = int(index)
        if not name or slot >= len(items):
            continue
        traces[name] = items[slot].data[0, :, 0].detach().float().cpu().numpy()
    return traces


def _tensor_from_action_item(item: BatchedNCData, data_type: DataType) -> torch.Tensor:
    """Extract the action tensor from a batched NC item, including EE poses."""
    for attr in ("value", "open_amount", "data", "pose"):
        tensor = getattr(item, attr, None)
        if tensor is not None:
            return tensor
    raise ValueError(f"Cannot pack {type(item).__name__} for {data_type}")


class PolicyInference:
    """PolicyInference class for handling model inference.

    This class is responsible for loading a model from a Neuracore archive,
    processing incoming data from SynchronizedPoints, and running inference to
    generate predictions.
    """

    def __init__(
        self,
        model_file: Path,
        org_id: str,
        input_embodiment_description: EmbodimentDescription | None = None,
        output_embodiment_description: EmbodimentDescription | None = None,
        input_preprocessing_config: PreprocessingConfiguration | None = None,
        job_id: str | None = None,
        device: str | None = None,
        robot_id: str | None = None,
    ) -> None:
        """Initialize the policy inference.

        Args:
            model_file: Path to the model file to load.
            org_id: ID of the organization for loading checkpoints.
            input_embodiment_description: Input mapping per supported robot type.
            output_embodiment_description: Output mapping per supported robot type.
            job_id: ID of the training job for loading checkpoints.
            device: Torch device to run the model inference on.
            robot_id: Robot ID used to select embodiments from cross-embodiment
                metadata in the model archive when explicit embodiments are not
                provided.
            input_preprocessing_config: preprocessing configuration for the input data.
                When None, values are loaded from the model archive.
        """
        self.org_id = org_id
        self.job_id = job_id
        (
            self.model,
            input_cross_embodiment_description,
            output_cross_embodiment_description,
            archive_input_preprocessing_config,
            _,
        ) = load_model_from_nc_archive(model_file, device=device)
        self.model.eval()
        self.input_dataset_statistics = (
            self.model.model_init_description.input_dataset_statistics
        )
        self.device = torch.device(device) if device else get_default_device()
        (
            self.input_embodiment_description,
            self.output_embodiment_description,
        ) = resolve_embodiment_descriptions_with_override(
            input_embodiment_description=input_embodiment_description,
            output_embodiment_description=output_embodiment_description,
            robot_id=robot_id,
            job_id=job_id,
            model_file=model_file,
            input_cross_embodiment_description=input_cross_embodiment_description,
            output_cross_embodiment_description=output_cross_embodiment_description,
        )

        self.input_preprocessing_config = (
            input_preprocessing_config or archive_input_preprocessing_config
        )
        if not self.input_preprocessing_config:
            raise ValueError(
                "Input preprocessing configuration is missing "
                "from policy initialization and not found in the model archive! "
                "Please provide a input preprocessing configuration."
            )
        if input_preprocessing_config:
            validate_preprocessing_configuration(
                preprocessing_config=self.input_preprocessing_config
            )

        self.prediction_horizon = (
            self.model.model_init_description.output_prediction_horizon
        )
        (
            self.input_observation_horizon,
            self.input_observation_stride,
            self.observation_frequency,
        ) = observation_horizon_from_description(self.model.model_init_description)

    @property
    def supports_real_time_chunking(self) -> bool:
        """Whether the loaded model exposes the hooks real-time chunking needs."""
        from neuracore.ml.utils.real_time_chunking import supports_real_time_chunking

        return supports_real_time_chunking(self.model)

    def _action_output_data_types(self) -> list[DataType]:
        """Data types that occupy columns in a raw action chunk.

        Continuous action heads live in ``model.output_dims``. Classification
        outputs such as a ``CUSTOM_1D`` done flag are listed in
        ``ordered_output_data_types`` but are produced by a separate head and
        must not appear in the chunk layout.
        """
        model = self.model
        preferred = getattr(model, "action_output_data_types", None)
        if preferred:
            return list(preferred)
        return [
            data_type
            for data_type in model.ordered_output_data_types
            if data_type in model.output_dims
        ]

    def output_action_names(self) -> list[tuple[DataType, str | None]]:
        """Describe the column layout of a raw action chunk.

        Entry ``i`` names the sensor that column ``i`` of the ``(T, action_dim)``
        array produced by :meth:`predict_action_chunk` belongs to. ``None`` marks
        a cross-embodiment padding column with no sensor in this embodiment.

        ``output_dims`` is a scalar-column range. Pose (and other wide) items
        occupy several columns; ``output_item_dims`` is the per-slot width, and
        the embodiment name is the slot index, not the column index.

        Returns:
            list[tuple[DataType, str | None]]: One entry per action column.
        """
        names: list[tuple[DataType, str | None]] = []
        for data_type, width, name in self._action_slot_layout():
            names.extend([(data_type, name)] * width)
        return names

    def predict_action_chunk(
        self,
        sync_point: SynchronizedPoint,
        prev_chunk: np.ndarray | None = None,
        rtc_config: "RTCConfig | None" = None,
        num_inference_steps: int | None = None,
    ) -> np.ndarray:
        """Predict one action chunk as a plain array.

        Bypasses the per-sensor dict that :meth:`__call__` builds, which matters
        when a real-time control loop replans several times a second. Column
        order is described by :meth:`output_action_names`.

        Without ``prev_chunk`` / ``rtc_config``, runs the model's ordinary
        unguided sampler (any policy exposing ``_predict_action`` and an action
        normalizer). With RTC arguments, requires a diffusion/flow model with
        real-time chunking hooks.

        Args:
            sync_point: Observation to condition on.
            prev_chunk: Previously predicted chunk with shape
                ``(prediction_horizon, action_dim)``, already aligned to the new
                chunk's timeline. ``None`` predicts without guidance.
            rtc_config: Real-time chunking configuration. Required whenever
                ``prev_chunk`` is given; when given alone, applies RTC sampler
                overrides to an unguided bootstrap chunk.
            num_inference_steps: Sampler steps for the unguided path, for models
                that expose a step count. ``None`` uses the model's own setting,
                which for ``DiffusionPolicy`` is the offline default of 100 and
                far too slow for a control loop. Ignored when ``rtc_config`` is
                given, since that carries its own override.

        Returns:
            np.ndarray: Unnormalized actions with shape
            ``(prediction_horizon, action_dim)``.

        Raises:
            ValueError: If ``prev_chunk`` is supplied without ``rtc_config``, or
                the loaded model cannot produce an action chunk.
        """
        sync_point = sync_point.order(self.input_embodiment_description)
        self._validate_input_sync_point(sync_point)
        batch = self._preprocess(sync_point)

        if prev_chunk is None and rtc_config is None:
            return self._unguided_action_chunk(
                batch, num_inference_steps=num_inference_steps
            )

        from neuracore.ml.utils.real_time_chunking import (
            missing_rtc_attributes,
            rtc_predict_actions,
        )

        if prev_chunk is not None and rtc_config is None:
            raise ValueError("rtc_config is required when prev_chunk is provided.")
        missing = missing_rtc_attributes(self.model)
        if missing:
            raise ValueError(
                f"Real-time chunking is not supported for "
                f"{type(self.model).__name__}: it is missing {', '.join(missing)}. "
                "Real-time chunking requires a diffusion policy."
            )

        prev_tensor = None
        if prev_chunk is not None:
            prev_tensor = torch.as_tensor(
                prev_chunk, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

        chunk = rtc_predict_actions(self.model, batch, prev_tensor, rtc_config)
        return chunk[0].detach().cpu().numpy()

    def _pack_action_outputs(
        self, outputs: dict[DataType, list[BatchedNCData]]
    ) -> torch.Tensor:
        """Assemble ``(B, H, A)`` from per-sensor model outputs.

        Only types in :meth:`_action_output_data_types` are packed, matching the
        column layout of :meth:`output_action_names`.

        Args:
            outputs: Model ``forward`` outputs keyed by data type.

        Returns:
            torch.Tensor: Unnormalized action chunk with shape ``(B, H, A)``.
        """
        pieces: list[torch.Tensor] = []
        for data_type in self._action_output_data_types():
            for item in outputs[data_type]:
                pieces.append(_tensor_from_action_item(item, data_type))
        if not pieces:
            raise ValueError("model produced no packable action outputs")
        return torch.cat(pieces, dim=-1)

    def _action_slot_layout(self) -> list[tuple[DataType, int, str | None]]:
        """Return ``(data_type, column_width, sensor_name)`` per action slot."""
        layout: list[tuple[DataType, int, str | None]] = []
        item_dims = getattr(self.model, "output_item_dims", None) or {}
        for data_type in self._action_output_data_types():
            indexed = self.output_embodiment_description.get(data_type, {}) or {}
            widths = item_dims.get(data_type) if isinstance(item_dims, dict) else None
            if widths:
                for slot_index, width in enumerate(widths):
                    layout.append(
                        (data_type, int(width), _embodiment_name(indexed, slot_index))
                    )
                continue
            start_idx, end_idx = self.model.output_dims[data_type]
            for index in range(end_idx - start_idx):
                layout.append((data_type, 1, _embodiment_name(indexed, index)))
        return layout

    @contextmanager
    def _sampler_steps(self, num_inference_steps: int | None) -> Iterator[None]:
        """Temporarily override the model's sampler step count.

        ``DiffusionPolicy._conditional_sample`` and ``_flow_matching_sample``
        read ``self.num_inference_steps`` directly and take no parameter, so an
        attribute swap is the only lever. Restored unconditionally; a no-op for
        models with no step count (ACT, CNNMLP).

        Args:
            num_inference_steps: Steps to use, or ``None`` to leave the model
                untouched.

        Yields:
            None: For the duration of the override.
        """
        model = self.model
        if num_inference_steps is None or not hasattr(model, "num_inference_steps"):
            yield
            return
        previous = model.num_inference_steps
        model.num_inference_steps = num_inference_steps
        try:
            yield
        finally:
            model.num_inference_steps = previous

    def _unguided_action_chunk(
        self,
        batch: BatchedInferenceInputs,
        num_inference_steps: int | None = None,
    ) -> np.ndarray:
        """Run the model's ordinary sampler and return a flat action chunk.

        Prefers the diffusion-style ``_predict_action(batch, horizon)`` tensor
        path when available. Otherwise runs ``model(batch)`` and packs continuous
        action outputs (ACT / ACT-with-done and similar).

        Args:
            batch: Preprocessed inference batch.
            num_inference_steps: Sampler step override; ``None`` keeps the
                model's own setting.

        Returns:
            np.ndarray: Unnormalized actions with shape ``(H, A)``.

        Raises:
            ValueError: If the model lacks the hooks needed to produce a chunk.
        """
        model = self.model
        if not getattr(model, "output_dims", None):
            raise ValueError(
                f"{type(model).__name__} cannot produce a raw action chunk: "
                "it has no output_dims."
            )

        self.custom_1d_traces: dict[str, np.ndarray] = {}
        with torch.no_grad(), self._sampler_steps(num_inference_steps):
            if self._takes_chunk_args(getattr(model, "_predict_action", None)):
                normalized = model._predict_action(batch, self.prediction_horizon)
                # A matching signature does not guarantee a bare tensor back;
                # anything else (e.g. an (actions, aux) pair) goes the long way
                # rather than reaching the normalizer as a tuple.
                if isinstance(normalized, torch.Tensor):
                    chunk = model.action_normalizer.unnormalize(normalized)
                    return chunk[0].detach().cpu().numpy()

            outputs = model(batch)
            self.custom_1d_traces = _custom_1d_traces(
                outputs, self.output_embodiment_description
            )
            packed = self._pack_action_outputs(outputs)
        return packed[0].detach().cpu().numpy()

    def _takes_chunk_args(self, predict: object) -> bool:
        """Whether ``predict`` is the ``(batch, prediction_horizon)`` tensor hook.

        ``_predict_action`` means different things across the algorithms:
        ``DiffusionPolicy`` takes ``(batch, prediction_horizon)`` and returns a
        normalized tensor, ``ACT`` takes ``(mu, logvar, batch)``, and
        ``CNNMLP`` / ``Pi0`` / ``Pi05`` take ``(batch)`` alone. Only the first
        can be called here; the rest go through ``model(batch)``.

        Dispatching on the signature rather than on a ``TypeError`` from the
        call matters: a genuine ``TypeError`` raised *inside* a correctly
        matched ``_predict_action`` would otherwise be swallowed and silently
        retried as a second full forward pass.

        Args:
            predict: The model's ``_predict_action``, or ``None``.

        Returns:
            bool: True if it can be called as ``predict(batch, horizon)``.
        """
        if predict is None or not callable(predict):
            return False
        if not hasattr(self.model, "action_normalizer"):
            return False
        try:
            signature = inspect.signature(predict)
        except (TypeError, ValueError):  # C-implemented or otherwise opaque
            return False
        try:
            signature.bind(object(), object())
        except TypeError:
            return False
        return True

    def _preprocess(self, sync_point: SynchronizedPoint) -> BatchedInferenceInputs:
        """Preprocess incoming sync point into model-compatible format.

        Converts a single SynchronizedPoint data into batched tensors suitable
        for model inference.
        Handles multiple data modalities including joint states,
        images, and language instructions.

        Args:
            sync_point: SynchronizedPoint containing data from a single time step.

        Returns:
            BatchedInferenceSamples object ready for model inference.
        """
        inputs: dict[DataType, list[BatchedNCData]] = {}
        inputs_mask: dict[DataType, torch.Tensor] = {}  # Dict[DataType, (B, MAX_LEN)]
        # We need to go from sync_point (single time step) to BatchedNCData
        for data_type in sync_point.data.keys():
            inputs[data_type] = []
            embodiment_names = self.input_embodiment_description[data_type]
            trained_statistics = self.input_dataset_statistics.get(data_type)
            if trained_statistics is None:
                raise ValueError(
                    f"Model was not trained with input statistics for {data_type}."
                )
            max_items_trained_on = len(trained_statistics)
            max_items_received = len(sync_point.data[data_type])
            if max_items_received > max_items_trained_on:
                raise ValueError(
                    f"Received {max_items_received} items for data type "
                    f"{data_type}, but model was trained on maximum of "
                    f"{max_items_trained_on} items."
                )

            mask: list[float] = [0.0] * max_items_trained_on
            batched_nc_data_class: type[BatchedNCData] = (
                DATA_TYPE_TO_BATCHED_NC_DATA_CLASS[data_type]
            )
            preprocessing_methods = self.input_preprocessing_config.get(data_type, [])

            for index in range(max_items_trained_on):
                name = embodiment_names.get(index)
                if name is None or name not in sync_point.data[data_type]:
                    tensor = batched_nc_data_class.sample(batch_size=1, time_steps=1)
                else:
                    nc_data = sync_point.data[data_type][name]
                    tensor = batched_nc_data_class.from_nc_data(nc_data)
                    mask[index] = 1.0

                tensor = apply_preprocessing_methods(
                    batched_data=tensor,
                    methods=preprocessing_methods,
                )
                inputs[data_type].append(tensor)

            inputs_mask[data_type] = torch.tensor(mask, dtype=torch.float32).unsqueeze(
                0
            )
        return BatchedInferenceInputs(
            inputs=inputs,
            inputs_mask=inputs_mask,
            batch_size=1,
        ).to(self.device)

    def set_checkpoint(
        self, epoch: int | None = None, checkpoint_file: str | None = None
    ) -> None:
        """Set the model checkpoint to use for inference.

        Args:
            epoch: The epoch number of the checkpoint to load.
                -1 to load the latest checkpoint.
            checkpoint_file: Optional path to a specific checkpoint file.
                If provided, overrides the epoch setting.
        """
        if epoch is not None:
            if epoch < -1:
                raise ValueError("Epoch must be -1 (latest) or a non-negative integer.")
            if self.org_id is None or self.job_id is None:
                raise ValueError(
                    "Organization ID and Job ID must be set to load checkpoints."
                )
            if epoch == -1:
                checkpoint_url, checkpoint_name = self._get_latest_checkpoint_url()
            else:
                checkpoint_name = f"checkpoint_{epoch}.pt"
                checkpoint_url = self._get_checkpoint_url(checkpoint_name)
            checkpoint_path = download_to_cache(
                checkpoint_url,
                Path(tempfile.gettempdir()) / self.job_id / checkpoint_name,
                f"Downloading checkpoint {checkpoint_name}",
            )
        elif checkpoint_file is not None:
            checkpoint_path = Path(checkpoint_file)
        else:
            raise ValueError("Must specify either epoch or checkpoint_file.")

        self.model.load_state_dict(
            torch.load(checkpoint_path, map_location=self.device, weights_only=True),
            strict=False,
        )

    def _get_checkpoint_url(self, checkpoint_name: str) -> str:
        """Get a signed download URL for a specific checkpoint.

        Args:
            checkpoint_name: Name of the checkpoint file, e.g. "checkpoint_5.pt".

        Returns:
            The signed download URL.

        Raises:
            ValueError: If the checkpoint does not exist.
        """
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{self.org_id}/training/jobs/{self.job_id}"
            f"/checkpoint_url/{checkpoint_name}",
            headers=get_auth().get_headers(),
            timeout=30,
        )
        if response.status_code == 404:
            raise ValueError(f"Checkpoint {checkpoint_name} does not exist.")
        return response.json()["url"]

    def _get_latest_checkpoint_url(self) -> tuple[str, str]:
        """Get a signed download URL for the job's latest checkpoint.

        "Latest" is resolved server-side by listing checkpoints in storage,
        not by a separately-maintained pointer file.

        Returns:
            A ``(download_url, checkpoint_name)`` tuple.

        Raises:
            ValueError: If the job has no checkpoints.
        """
        session = thread_local_session()
        response = session.get(
            f"{API_URL}/org/{self.org_id}/training/jobs/{self.job_id}"
            "/latest_checkpoint_url",
            headers=get_auth().get_headers(),
            timeout=30,
        )
        if response.status_code == 404:
            raise ValueError(f"No checkpoints found for job {self.job_id}.")
        body = response.json()
        return body["url"], body["checkpoint_name"]

    def _validate_input_sync_point(self, sync_point: SynchronizedPoint) -> None:
        """Validate the sync point with what the model had as input.

        Ensures that the sync point contains all required data types
        as specified in the model's input data types.

        Args:
            sync_point: SynchronizedPoint containing data from a single time step.

        Raises:
            ValueError: If the sync point does not contain required data types.
        """
        input_cross_embodiment_description = (
            self.model.model_init_description.input_data_types
        )
        missing_data_types = []
        for data_type in input_cross_embodiment_description:
            # Convert string to DataType enum if needed
            # (can happen after JSON deserialization)
            if isinstance(data_type, str):
                data_type = DataType(data_type)
            if data_type not in sync_point.data:
                missing_data_types.append(data_type)
        if missing_data_types:
            raise ValueError(
                "SynchronizedPoint is missing required data types: "
                f"{', '.join(missing_data_types)}"
            )

    def stack_observations(
        self, points: Sequence[SynchronizedPoint]
    ) -> BatchedInferenceInputs:
        """Stack a list of sync points of length ``H_obs`` into model tensors."""
        horizon = self.input_observation_horizon
        if len(points) != horizon:
            raise ValueError(
                SINGLE_POINT_HORIZON_ERROR.format(horizon=horizon)
                if horizon > 1
                else f"Expected {horizon} observation(s), got {len(points)}."
            )
        last_point = points[-1]
        data_types = set(last_point.data.keys())
        for point in points:
            data_types.update(point.data.keys())

        inputs: dict[DataType, list[BatchedNCData]] = {}
        inputs_mask: dict[DataType, torch.Tensor] = {}
        for data_type in data_types:
            if data_type not in self.input_embodiment_description:
                continue
            inputs[data_type] = []
            embodiment_names = self.input_embodiment_description[data_type]
            trained_statistics = self.input_dataset_statistics.get(data_type)
            if trained_statistics is None:
                raise ValueError(
                    f"Model was not trained with input statistics for {data_type}."
                )
            max_items_trained_on = len(trained_statistics)
            last_received = len(last_point.data.get(data_type, {}))
            if last_received > max_items_trained_on:
                raise ValueError(
                    f"Received {last_received} items for data type "
                    f"{data_type}, but model was trained on maximum of "
                    f"{max_items_trained_on} items."
                )

            mask: list[float] = [0.0] * max_items_trained_on
            batched_nc_data_class: type[BatchedNCData] = (
                DATA_TYPE_TO_BATCHED_NC_DATA_CLASS[data_type]
            )
            nc_data_class = DATA_TYPE_TO_NC_DATA_CLASS[data_type]
            preprocessing_methods = self.input_preprocessing_config.get(data_type, [])

            for index in range(max_items_trained_on):
                name = embodiment_names.get(index)
                if name is None:
                    tensor = batched_nc_data_class.sample(
                        batch_size=1, time_steps=horizon
                    )
                else:
                    nc_data_list = []
                    for point in points:
                        slot = point.data.get(data_type, {})
                        if name in slot:
                            nc_data_list.append(slot[name])
                        else:
                            nc_data_list.append(nc_data_class.sample())
                    tensor = batched_nc_data_class.from_nc_data_list(nc_data_list)
                    if name in last_point.data.get(data_type, {}):
                        mask[index] = 1.0

                tensor = apply_preprocessing_methods(
                    batched_data=tensor,
                    methods=preprocessing_methods,
                )
                inputs[data_type].append(tensor)

            inputs_mask[data_type] = torch.tensor(mask, dtype=torch.float32).unsqueeze(
                0
            )
        return BatchedInferenceInputs(
            inputs=inputs,
            inputs_mask=inputs_mask,
            batch_size=1,
        ).to(self.device)

    def _coerce_sync_points(
        self,
        sync_point: SynchronizedPoint | Sequence[SynchronizedPoint],
    ) -> list[SynchronizedPoint]:
        """Normalize a single point or a list into a window of length ``H_obs``."""
        if isinstance(sync_point, SynchronizedPoint):
            points = [sync_point]
        else:
            points = list(sync_point)
        horizon = self.input_observation_horizon
        if len(points) != horizon:
            raise ValueError(SINGLE_POINT_HORIZON_ERROR.format(horizon=horizon))
        return points

    def __call__(
        self,
        sync_point: SynchronizedPoint | Sequence[SynchronizedPoint],
    ) -> dict[DataType, dict[str, BatchedNCData]]:
        """Process a window of sync points and run inference.

        A single ``SynchronizedPoint`` is accepted when ``H_obs == 1``.
        """
        points = self._coerce_sync_points(sync_point)
        ordered = [point.order(self.input_embodiment_description) for point in points]
        self._validate_input_sync_point(ordered[-1])
        batch = self.stack_observations(ordered)
        with torch.no_grad():
            batch_output: dict[DataType, list[BatchedNCData]] = self.model(batch)
            return assign_names_to_batches(
                batch_output, self.output_embodiment_description
            )
