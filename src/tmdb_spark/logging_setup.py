"""Logging configuration, called once from the entrypoint.

Library modules use `logging.getLogger(__name__)` and never `print()` — a library
that prints has no levels and no way for the caller to silence or capture it.
"""

from __future__ import annotations

import logging
import os

# Extremely chatty at INFO; our own logs are the signal.
NOISY_LOGGERS = ("py4j", "py4j.java_gateway", "py4j.clientserver", "pyspark")


def setup_logging(level: str = "INFO", fmt: str | None = None) -> None:
    """Configure root logging for a pipeline run. Idempotent."""
    fmt = fmt or "%(asctime)s %(levelname)-8s %(name)-24s %(message)s"
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt="%H:%M:%S",
        force=True,   # replace handlers a notebook or Spark may have installed first
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def stage_banner(log: logging.Logger, name: str) -> None:
    """Mark a stage boundary so a long run is readable after the fact."""
    log.info("%s", f"─── {name} ".ljust(72, "─"))


def load_dotenv_if_present() -> None:
    """Load .env if python-dotenv and the file are present.

    Optional: CI supplies these variables directly and has no .env file.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    from tmdb_spark.config import REPO_ROOT

    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path)
        # Spark needs these before the JVM starts, and .env is where they live.
        for var in ("JAVA_HOME", "PYSPARK_PYTHON"):
            if os.environ.get(var):
                logging.getLogger(__name__).debug("%s=%s", var, os.environ[var])
