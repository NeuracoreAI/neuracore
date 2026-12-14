"""Checks that every trainable parameter takes part in the loss.

Multi-GPU training wraps the model in DDP with ``find_unused_parameters=False``.
A trainable parameter that does not contribute to the loss then makes the
second training step fail with "Expected to have finished reduction in the
prior iteration", which names parameters by index only. These helpers find
such parameters by name after a backward pass.
"""

from torch import nn

# Cap on how many parameter names a message lists, so a model with a large
# dead submodule does not flood the log.
MAX_UNUSED_PARAMETERS_SHOWN = 20


def find_parameters_without_gradients(model: nn.Module) -> list[str]:
    """Return the names of trainable parameters that received no gradient.

    Call this after a backward pass, before the gradients are cleared.
    Parameters with ``requires_grad=False`` are ignored.

    Args:
        model: The model the backward pass ran through.

    Returns:
        The names of the trainable parameters whose ``grad`` is ``None``, in
        ``named_parameters`` order.
    """
    return [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is None
    ]


def describe_parameters_without_gradients(names: list[str]) -> str:
    """Describe parameters without gradients and how to fix them.

    Args:
        names: Names returned by ``find_parameters_without_gradients``.

    Returns:
        A message listing up to ``MAX_UNUSED_PARAMETERS_SHOWN`` names.
    """
    shown = names[:MAX_UNUSED_PARAMETERS_SHOWN]
    listed = "\n".join(f"  - {name}" for name in shown)
    if len(names) > len(shown):
        listed += f"\n  ... and {len(names) - len(shown)} more"
    return (
        f"{len(names)} trainable parameter(s) received no gradient:\n{listed}\n"
        "They do not contribute to the loss, which makes multi-GPU (DDP) "
        "training fail. Set requires_grad=False on them or remove them from "
        "the model."
    )
