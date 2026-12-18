"""Abstract base class for training loggers."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


class TrainingLogger(ABC):
    """Abstract base class for training loggers."""

    @property
    def supports_histograms(self) -> bool:
        """Whether ``log_histogram`` persists anything.

        Callers use this to skip building histogram inputs when the backend
        would discard them. For model weights and gradients that means walking
        every parameter and copying it off the device, which is far from free.
        """
        return True

    @abstractmethod
    def log_scalar(self, name: str, value: float, step: int) -> None:
        """Log a scalar metric.

        Args:
            name: Name of the scalar metric.
            value: Value of the scalar metric.
            step: Training step.
        """
        pass

    def log_scalars(self, scalars: dict[str, float], step: int) -> None:
        """Log multiple scalar metrics.

        Args:
            scalars: Dictionary of scalar metrics where keys are
                names and values are the metric values.
            step: Training step.
        """
        for name, value in scalars.items():
            self.log_scalar(name, value, step)

    @abstractmethod
    def log_image(
        self,
        name: str,
        image: np.ndarray | torch.Tensor,
        step: int,
        dataformats: str = "CHW",
    ) -> None:
        """Log an image.

        Args:
            name: Name for the image.
            image: Image data as numpy array or torch tensor.
            step: Training step.
            dataformats: Format of the image data (e.g., "CHW", "HWC").
        """
        pass

    @abstractmethod
    def log_images(
        self,
        name: str,
        images: np.ndarray | torch.Tensor,
        step: int,
        dataformats: str = "NCHW",
    ) -> None:
        """Log multiple images as a grid.

        Args:
            name: Name for the image grid.
            images: Batch of images as numpy array or torch tensor.
            step: Training step.
            dataformats: Format of the image data (e.g., "NCHW").
        """
        pass

    @abstractmethod
    def log_histogram(
        self,
        name: str,
        values: np.ndarray | torch.Tensor | Mapping[str, torch.Tensor],
        step: int,
    ) -> None:
        """Log a histogram of values, or one histogram per tensor of a mapping.

        A mapping logs the histogram of each tensor under the name
        "<name>/<key>".

        Args:
            name: Name for the histogram, or the prefix of the histogram names when
                values is a mapping.
            values: Values to create the histogram from, as numpy array or torch
                tensor, or a mapping from histogram name suffix to tensor.
            step: Training step.
        """
        pass

    @abstractmethod
    def log_text(self, name: str, text: str, step: int) -> None:
        """Log text data.

        Args:
            name: Name for the text data.
            text: Text content to log.
            step: Training step.
        """
        pass

    @abstractmethod
    def log_hyperparameters(self, hparams: dict[str, Any]) -> None:
        """Log hyperparameters.

        Args:
            hparams: Dictionary of hyperparameters where keys are
                names and values are the hyperparameter values.
        """
        pass

    @abstractmethod
    def log_model_graph(
        self, model: torch.nn.Module, input_to_model: torch.Tensor | None = None
    ) -> None:
        """Log the model computational graph.

        Args:
            model: PyTorch model to log.
            input_to_model: Example input tensor for the model.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Close the logger and clean up resources."""
        pass

    def wait_until_training_may_continue(self) -> None:
        """Return when training may take its next step.

        A logger that reports the run can pause training here, or raise the
        error that stops it.
        """

    def end_training(self, error: BaseException | None) -> None:
        """Record how training ended, then close the logger.

        Args:
            error: The exception that stopped training, or None when training
                ended normally.
        """
        self.close()

    def __enter__(self) -> "TrainingLogger":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit."""
        self.close()
