"""Policy Inference Module."""

import logging
import tempfile
from collections.abc import Sequence
from pathlib import Path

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
    ObservationWindowError,
    observation_horizon_from_description,
)
from neuracore.ml.utils.preprocessing import (
    apply_preprocessing_methods,
    validate_preprocessing_configuration,
)

logger = logging.getLogger(__name__)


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
            raise ObservationWindowError(
                SINGLE_POINT_HORIZON_ERROR.format(horizon=horizon)
            )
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
