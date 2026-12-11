"""Load and run a generated policy without giving it the network."""

from __future__ import annotations

import builtins
import re
import types
from typing import Any

_ALLOWED_MODULES = frozenset({
    "math",
    "json",
    "collections",
    "statistics",
    "functools",
    "itertools",
    "numpy",
    "PIL",
    "scipy",
})
_POLICY_IMPORT = re.compile(r"^\s*(?:import policy\b|from policy import\b)", re.M)

_FORBIDDEN = (
    "import os",
    "import sys",
    "import subprocess",
    "import socket",
    "import urllib",
    "import requests",
    "import http",
    "import torch",
    "import tensorflow",
    "import jax",
    "import neuracore",
    "import pickle",
    "from os",
    "from sys",
    "from subprocess",
    "from socket",
    "from urllib",
    "from requests",
    "__import__",
    "eval(",
    "exec(",
    "open(",
    "compile(",
)


class PolicyRejected(Exception):
    """A candidate program is not allowed to run."""


def _restricted_import(
    name: str,
    globals: dict[str, Any] | None = None,
    locals: dict[str, Any] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> Any:
    root = name.split(".", 1)[0]
    if level or root not in _ALLOWED_MODULES:
        raise ImportError(f"{name} is not allowed in a code policy")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _builtins() -> dict[str, Any]:
    allowed = (
        "None",
        "True",
        "False",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "Exception",
        "ValueError",
        "TypeError",
        "__build_class__",
    )
    safe = {name: getattr(builtins, name) for name in allowed}
    safe["__import__"] = _restricted_import
    return safe


def extract_python(text: str) -> str:
    """Take the Python program out of a model reply.

    Args:
        text: The model reply, optionally wrapped in a markdown fence.

    Returns:
        The program source.
    """
    fenced = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text.strip()


def forbidden_reason(source: str) -> str | None:
    """Why a program imports something the runtime will not run.

    Args:
        source: A policy or a fitting script.

    Returns:
        The reason, or None when every import is allowed.
    """
    lowered = source.lower()
    for token in _FORBIDDEN:
        if token in lowered:
            return f"The program uses {token}, which a code policy cannot."
    return None


def reject_reason(source: str) -> str | None:
    """Why a program must not be loaded, or None when it may.

    Args:
        source: The candidate program.

    Returns:
        The reason, or None.
    """
    reason = forbidden_reason(source)
    if reason:
        return reason
    if "class Policy" not in source and "class policy" not in source.lower():
        return "The program does not define Policy."
    return None


def _policy_module(policy_source: str) -> types.ModuleType:
    namespace: dict[str, Any] = {"__builtins__": _builtins(), "__name__": "policy"}
    exec(policy_source, namespace, namespace)  # noqa: S102
    module = types.ModuleType("policy")
    module.__dict__.update(namespace)
    return module


def load_fit(fit_source: str, policy_source: str) -> None:
    """Load the fitting script with the same modules the policy may use.

    The script must import its feature functions from ``policy.py``. Any other
    import is rejected, so the features fitted in Bash are the ones ``predict``
    runs.

    Args:
        fit_source: The fitting script.
        policy_source: The policy the script imports.

    Raises:
        PolicyRejected: The script imports a forbidden module, does not import
            the policy, or fails to load.
    """
    reason = forbidden_reason(fit_source) or reject_reason(policy_source)
    if reason:
        raise PolicyRejected(reason)
    if _POLICY_IMPORT.search(fit_source) is None:
        raise PolicyRejected("fit.py must import its feature functions from policy.py.")
    try:
        module = _policy_module(policy_source)
    except Exception as error:
        raise PolicyRejected(f"The program failed to load: {error}") from error

    def allow(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name.split(".", 1)[0] == "policy":
            return module
        return _restricted_import(name, globals, locals, fromlist, level)

    namespace: dict[str, Any] = {
        "__builtins__": {**_builtins(), "__import__": allow},
        "__name__": "fit",
    }
    try:
        exec(fit_source, namespace, namespace)  # noqa: S102
    except Exception as error:
        raise PolicyRejected(f"fit.py failed to load: {error}") from error


def load_policy(source: str) -> Any:
    """Execute a candidate and return an instance of its Policy.

    Args:
        source: The program.

    Returns:
        A Policy instance.

    Raises:
        PolicyRejected: The program imports the network or has no Policy.
    """
    reason = reject_reason(source)
    if reason:
        raise PolicyRejected(reason)
    namespace: dict[str, Any] = {"__builtins__": _builtins(), "__name__": "code_policy"}
    try:
        exec(source, namespace, namespace)  # noqa: S102
    except Exception as error:
        raise PolicyRejected(f"The program failed to load: {error}") from error
    policy_type = namespace.get("Policy")
    if policy_type is None:
        raise PolicyRejected("The program does not define Policy.")
    try:
        return policy_type()
    except Exception as error:
        raise PolicyRejected(f"Policy() failed: {error}") from error
