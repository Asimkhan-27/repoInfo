"""Logging configuration."""

import logging


def configure_logging(level: str) -> None:
    """Configure the root logger once without accumulating handlers."""
    root_logger = logging.getLogger()
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)
