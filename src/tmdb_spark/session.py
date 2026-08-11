"""SparkSession construction — every Spark setting the project relies on, in one place."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager

from pyspark.sql import SparkSession

from tmdb_spark.config import SparkConfig

log = logging.getLogger(__name__)


def _pin_worker_python() -> None:
    """Point Spark's workers at the interpreter running this driver.

    Spark rejects a worker/driver minor-version mismatch, and `sys.executable` is the
    driver. Set here because a shell exporting `PYSPARK_PYTHON=python3` beats .env,
    which pytest never loads anyway.
    """
    for var in ("PYSPARK_PYTHON", "PYSPARK_DRIVER_PYTHON"):
        if os.environ.get(var) != sys.executable:
            os.environ[var] = sys.executable


def _set_driver_memory(memory: str) -> None:
    """Request driver heap before the JVM starts.

    `builder.config("spark.driver.memory", ...)` is silently ignored in local mode:
    the JVM already exists by then with its -Xmx fixed. PYSPARK_SUBMIT_ARGS is read
    at launch, so it has to be set here. No-op if already set or already running.
    """
    if os.environ.get("PYSPARK_SUBMIT_ARGS") or SparkSession.getActiveSession() is not None:
        return
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {memory} pyspark-shell"


def build_session(cfg: SparkConfig) -> SparkSession:
    """Create (or fetch) the SparkSession this project runs on."""
    _pin_worker_python()
    _set_driver_memory(cfg.driver_memory)
    builder = (
        SparkSession.builder.appName(cfg.app_name)
        .master(cfg.master)
        # Kept ON (Spark 4's default): invalid casts and divide-by-zero raise rather
        # than silently nulling. The transforms use try_cast/try_divide where NULL is
        # the intended result.
        .config("spark.sql.ansi.enabled", str(cfg.ansi_enabled).lower())
        # Explicit, so release_date parsing doesn't vary with the host's timezone.
        .config("spark.sql.session.timeZone", cfg.session_timezone)
        # Sized from config; Spark's default of 200 is wrong for small data.
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        # Default-on since 3.2; explicit because the benchmark reasons about it.
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        # Columnar toPandas() at the plotting boundary.
        .config("spark.sql.execution.arrow.pyspark.enabled", str(cfg.arrow_enabled).lower())
        .config("spark.ui.enabled", str(cfg.ui_enabled).lower())
        # Keep Derby/warehouse scratch out of the repo.
        .config("spark.sql.warehouse.dir", "/tmp/tmdb-spark-warehouse")
        .config("spark.driver.extraJavaOptions", "-Dderby.system.home=/tmp/tmdb-spark-derby")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(cfg.log_level)

    log.info(
        "SparkSession ready — version=%s master=%s shuffle.partitions=%s ansi=%s tz=%s",
        spark.version,
        cfg.master,
        spark.conf.get("spark.sql.shuffle.partitions"),
        spark.conf.get("spark.sql.ansi.enabled"),
        spark.conf.get("spark.sql.session.timeZone"),
    )
    return spark


@contextmanager
def spark_session(cfg: SparkConfig):
    """Session as a context manager so it is always stopped, even on failure."""
    spark = build_session(cfg)
    try:
        yield spark
    finally:
        spark.stop()
        log.debug("SparkSession stopped")
