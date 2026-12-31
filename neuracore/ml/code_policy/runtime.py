"""Load and run a generated policy without giving it the network."""

from __future__ import annotations

import builtins
import io
import json
import re
import tokenize
import types
from typing import Any

_ALLOWED_MODULES = frozenset({
    "math",
    "json",
    "re",
    "collections",
    "statistics",
    "functools",
    "itertools",
    "copy",
    "dataclasses",
    "enum",
    "numpy",
    "PIL",
    "scipy",
})
# fit.py reads the workspace, so it may import os and io. policy.py receives
# those results as PARAMETERS and may not import either.
_FIT_MODULES = _ALLOWED_MODULES | {"os", "io"}
_POLICY_IMPORT = re.compile(r"^\s*(?:import policy\b|from policy import\b)", re.M)

_FILE_ACCESS = (
    "import os",
    "from os",
    "open(",
)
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
_FIT_FORBIDDEN = tuple(token for token in _FORBIDDEN if token not in _FILE_ACCESS)
_FORBIDDEN_MODULES = frozenset({
    "os",
    "sys",
    "subprocess",
    "socket",
    "urllib",
    "requests",
    "http",
    "torch",
    "tensorflow",
    "jax",
    "neuracore",
    "pickle",
})
_FORBIDDEN_CALLS = frozenset({"open", "eval", "exec", "compile"})
# cspell:ignore FSTRING
_IGNORED_TOKENS = {
    tokenize.COMMENT,
    tokenize.STRING,
    tokenize.NL,
    tokenize.ENCODING,
    tokenize.ENDMARKER,
    tokenize.INDENT,
    tokenize.DEDENT,
    getattr(tokenize, "FSTRING_START", tokenize.STRING),
    getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING),
    getattr(tokenize, "FSTRING_END", tokenize.STRING),
}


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
        "id",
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
        "slice",
        "iter",
        "next",
        "reversed",
        "pow",
        "divmod",
        "complex",
        "getattr",
        "globals",
        "hasattr",
        "setattr",
        "issubclass",
        "callable",
        "super",
        "object",
        "property",
        "staticmethod",
        "classmethod",
        "print",
        "repr",
        "Exception",
        "StopIteration",
        "IndexError",
        "KeyError",
        "AttributeError",
        "ZeroDivisionError",
        "OverflowError",
        "RuntimeError",
        "AssertionError",
        "NotImplementedError",
        "OSError",
        "FileNotFoundError",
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


def _substring_token(source: str, *, fitting: bool) -> str | None:
    """A forbidden substring, used when the source does not tokenize."""
    lowered = source.lower()
    tokens = _FIT_FORBIDDEN if fitting else _FORBIDDEN
    for token in tokens:
        if token in lowered:
            return token
    return None


def _forbidden_token(source: str, *, fitting: bool) -> str | None:
    """The forbidden call or import in ``source``, ignoring comments and strings.

    A docstring may say ``open()``. That mention is not a call. A real call,
    including ``Image.open(...)``, still counts.
    """
    modules = _FORBIDDEN_MODULES - {"os"} if fitting else _FORBIDDEN_MODULES
    calls = _FORBIDDEN_CALLS - {"open"} if fitting else _FORBIDDEN_CALLS
    try:
        parsed = tokenize.generate_tokens(io.StringIO(source).readline)
        kept = [tok for tok in parsed if tok.type not in _IGNORED_TOKENS]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return _substring_token(source, fitting=fitting)

    for index, tok in enumerate(kept):
        if tok.type != tokenize.NAME:
            continue
        name = tok.string.lower()
        if name == "__import__":
            return "__import__"
        nxt = kept[index + 1] if index + 1 < len(kept) else None
        if name in calls and nxt is not None and nxt.string == "(":
            return f"{name}("
        if name == "import":
            found = _imported_name(kept, index, modules)
            if found:
                return f"import {found}"
        if name == "from" and nxt is not None and nxt.string.lower() in modules:
            return f"from {nxt.string.lower()}"
    return None


def _imported_name(
    tokens: list[tokenize.TokenInfo], index: int, modules: frozenset[str]
) -> str | None:
    """The forbidden module in an ``import`` statement, or None."""
    cursor = index + 1
    while cursor < len(tokens) and tokens[cursor].type != tokenize.NEWLINE:
        tok = tokens[cursor]
        prev = tokens[cursor - 1]
        if tok.type == tokenize.OP and tok.string == ";":
            break
        root = (prev.type == tokenize.NAME and prev.string.lower() == "import") or (
            prev.type == tokenize.OP and prev.string == ","
        )
        if tok.type == tokenize.NAME and tok.string.lower() in modules and root:
            return tok.string.lower()
        cursor += 1
    return None


def forbidden_reason(source: str, *, fitting: bool = False) -> str | None:
    """Why a program imports something the runtime will not run.

    A fitting script may import ``os`` and call ``open`` to read the workspace.
    A policy may not: its fitted constants arrive as ``PARAMETERS``.
    Comments and string literals are skipped, so mentioning ``open()`` is
    allowed.

    Args:
        source: A policy or a fitting script.
        fitting: Whether this source is the fitting script.

    Returns:
        The reason, or None when every import is allowed.
    """
    token = _forbidden_token(source, fitting=fitting)
    if token:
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


def _parameters(parameters: str | Any | None) -> Any:
    """The object ``parameters.json`` holds, or an empty object when it is absent."""
    if parameters is None or parameters == "":
        return {}
    if isinstance(parameters, str):
        try:
            return json.loads(parameters)
        except json.JSONDecodeError as error:
            raise PolicyRejected("parameters.json is not JSON.") from error
    return parameters


def _policy_module(policy_source: str, parameters: Any) -> types.ModuleType:
    namespace: dict[str, Any] = {
        "__builtins__": _builtins(),
        "__name__": "policy",
        "PARAMETERS": parameters,
    }
    exec(policy_source, namespace, namespace)  # noqa: S102
    # A default assignment while the module loads must not discard the fit.
    namespace["PARAMETERS"] = parameters
    module = types.ModuleType("policy")
    module.__dict__.update(namespace)
    return module


def load_fit(
    fit_source: str, policy_source: str, parameters: str | Any | None = None
) -> None:
    """Load the fitting script and check that it imports the policy.

    The script may import ``os`` and call ``open`` so it can read the workspace
    while fitting. That reading belongs under ``if __name__ == "__main__"``:
    loading the script does not run it. ``__file__`` is ``fit.py``, so the
    script can build paths at import time. The policy it imports still cannot
    touch the filesystem.

    Args:
        fit_source: The fitting script.
        policy_source: The policy the script imports.
        parameters: The fitted constants, injected as ``PARAMETERS`` while the
            policy module loads.

    Raises:
        PolicyRejected: The script imports a forbidden module, does not import
            the policy, or fails to load.
    """
    reason = forbidden_reason(fit_source, fitting=True) or reject_reason(policy_source)
    if reason:
        raise PolicyRejected(reason)
    if _POLICY_IMPORT.search(fit_source) is None:
        raise PolicyRejected("fit.py must import its feature functions from policy.py.")
    try:
        module = _policy_module(policy_source, _parameters(parameters))
    except PolicyRejected:
        raise
    except Exception as error:
        raise PolicyRejected(f"The program failed to load: {error}") from error

    def allow(
        name: str,
        globals: dict[str, Any] | None = None,
        locals: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        root = name.split(".", 1)[0]
        if root == "policy":
            return module
        if level or root not in _FIT_MODULES:
            raise ImportError(f"{name} is not allowed in a code policy")
        return builtins.__import__(name, globals, locals, fromlist, level)

    namespace: dict[str, Any] = {
        "__builtins__": {**_builtins(), "open": open, "__import__": allow},
        "__name__": "fit",
        "__file__": "fit.py",
    }
    try:
        exec(fit_source, namespace, namespace)  # noqa: S102
    except Exception as error:
        raise PolicyRejected(f"fit.py failed to load: {error}") from error


def load_policy(source: str, parameters: str | Any | None = None) -> Any:
    """Execute a candidate and return an instance of its Policy.

    ``parameters.json`` is the global ``PARAMETERS`` inside the program, after
    the program has loaded. A default assignment in the program does not
    replace it. The policy reads that name. It does not open the file.

    Args:
        source: The program.
        parameters: The fitted constants, as JSON text or an already parsed
            value.

    Returns:
        A Policy instance.

    Raises:
        PolicyRejected: The program imports the network, has no Policy, or the
            constants are not JSON.
    """
    reason = reject_reason(source)
    if reason:
        raise PolicyRejected(reason)
    constants = _parameters(parameters)
    namespace: dict[str, Any] = {
        "__builtins__": _builtins(),
        "__name__": "code_policy",
        "PARAMETERS": constants,
    }
    try:
        exec(source, namespace, namespace)  # noqa: S102
    except Exception as error:
        raise PolicyRejected(f"The program failed to load: {error}") from error
    namespace["PARAMETERS"] = constants
    policy_type = namespace.get("Policy")
    if policy_type is None:
        raise PolicyRejected("The program does not define Policy.")
    try:
        return policy_type()
    except Exception as error:
        raise PolicyRejected(f"Policy() failed: {error}") from error
