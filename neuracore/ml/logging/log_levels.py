"""Shared logging severity constants and level helpers."""

import logging
from collections.abc import Iterable

LOG_SEVERITY_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

NEURACORE_LOGGER_NAME = "neuracore"


def enable_neuracore_debug_logs(
    console_handlers: Iterable[logging.Handler],
    console_level: int = logging.INFO,
) -> None:
    """Send neuracore DEBUG records to log files but not to the console.

    The ``neuracore`` logger is set to DEBUG, so its records skip the root
    level check and reach every root handler. Third-party loggers still
    inherit the root level. Console handlers are raised to at least
    ``console_level`` so DEBUG output only lands in the uploaded log files.

    Args:
        console_handlers: Handlers that write to stdout or stderr.
        console_level: Lowest level the console handlers should emit.
    """
    logging.getLogger(NEURACORE_LOGGER_NAME).setLevel(logging.DEBUG)
    for handler in console_handlers:
        handler.setLevel(max(handler.level, console_level))
