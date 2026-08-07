"""Logging configuration, called once from the entrypoint.

Library modules do `log = logging.getLogger(__name__)` and never call
`print()` or `basicConfig()`. A library that prints has no levels, no
timestamps, and gives the caller no way to silence or capture it — which is
exactly what you need when a stage runs unattended.
"""

from __future__ import annotations

import logging
import os

# Spark's Py4J bridge and its Arrow/pandas conversion layer are extremely chatty
# at INFO. Our own logs are the signal; these are noise.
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
    """Load .env into the environment if python-dotenv and the file are available.

    Optional on purpose: in CI the variables come from the environment directly
    and there is no .env file, which must not be an error.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    from tmdb_spark.config import REPO_ROOT

    env_path = REPO_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path)
        # Spark needs these in os.environ before the JVM starts, and .env is the
        # only place they are declared, so surface them early.
        for var in ("JAVA_HOME", "PYSPARK_PYTHON"):
            if os.environ.get(var):
                logging.getLogger(__name__).debug("%s=%s", var, os.environ[var])
