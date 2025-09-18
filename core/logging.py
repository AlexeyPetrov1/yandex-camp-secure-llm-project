"""
Logging configuration for the secure RAG bot.

This module centralises the logging setup for the entire application. It
configures a root logger with a consistent format and logging level. When
imported, it does not immediately configure logging; call
`configure_logging()` early in your application's entry point to set up
logging. You can control the log level via the `LOG_LEVEL` environment
variable.
"""

import logging
import os


def configure_logging() -> None:
    """Configure the root logger with a sensible default format and level.

    The log level can be overridden via the `LOG_LEVEL` environment
    variable. Supported values include DEBUG, INFO, WARNING, ERROR and
    CRITICAL. If no level is specified the default is INFO. The format
    includes timestamp, module name, log level and message.
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    try:
        level = getattr(logging, level_name)
    except AttributeError:
        level = logging.INFO

    root = logging.getLogger()
    if root.handlers:
        # Logging has already been configured; do not reconfigure.
        return

    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(level)
