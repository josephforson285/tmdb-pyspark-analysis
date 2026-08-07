"""SparkSession construction — every Spark setting the project relies on, in one place.

Nothing here is a default we inherited by accident. Each `.config()` below is a
decision, and the comment says why. That is the difference between "it ran" and
"I chose these execution semantics".
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager

from pyspark.sql import SparkSession

from tmdb_spark.config import SparkConfig

log = logging.getLogger(__name__)


def _set_driver_memory(memory: str) -> None:
    """Request driver heap before the JVM starts.

    In local mode the driver *is* the JVM that PySpark launches, and it reads its
    `-Xmx` from the submit arguments at launch time. That means
    `builder.config("spark.driver.memory", ...)` is silently ignored — by the time
    the builder runs, the JVM already exists with its heap fixed. Setting
    PYSPARK_SUBMIT_ARGS before the gateway launches is the way that actually works.

    Skipped if the caller already set PYSPARK_SUBMIT_ARGS (don't clobber it) or if a
    session is already running (too late to matter).
    """
    if os.environ.get("PYSPARK_SUBMIT_ARGS") or SparkSession.getActiveSession() is not None:
        return
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {memory} pyspark-shell"


def build_session(cfg: SparkConfig) -> SparkSession:
    """Create (or fetch) the SparkSession this project runs on."""
    _set_driver_memory(cfg.driver_memory)
    builder = (
        SparkSession.builder.appName(cfg.app_name)
        .master(cfg.master)
        # --- Correctness / reproducibility ---
        #
        # ANSI mode is ON BY DEFAULT in Spark 4.0 (it was off in Spark 3.x). We keep
        # it on. It means an invalid cast raises CAST_INVALID_INPUT and a divide by
        # zero raises DIVIDE_BY_ZERO instead of silently producing NULL.
        #
        # The brief asks for "invalid values -> NaN", and the tempting shortcut is
        # to set this to false. That would disable the safety rail for the whole
        # job to fix two expressions. Instead the transforms use try_cast() and
        # try_divide(), which return NULL for exactly those two cases and leave
        # every other expression strict. See cleaning.py / kpi.py.
        .config("spark.sql.ansi.enabled", str(cfg.ansi_enabled).lower())
        #
        # Without an explicit timezone, to_date/to_timestamp results depend on the
        # host's TZ, so release_date could differ by a day between machines. Pinning
        # UTC makes the pipeline's output machine-independent.
        .config("spark.sql.session.timeZone", cfg.session_timezone)
        #
        # --- Performance ---
        #
        # Spark's default is 200 shuffle partitions regardless of data size. On 18
        # rows that is 200 tasks each holding roughly nothing, and the scheduling
        # overhead dominates the actual work. Sized from config instead; the
        # benchmark stage measures the difference rather than asserting it.
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
        #
        # Adaptive Query Execution (on by default since 3.2, explicit here because
        # the benchmark reasons about it): re-plans at runtime using real statistics,
        # coalescing small post-shuffle partitions and switching to broadcast joins
        # when a side turns out small.
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        #
        # Arrow makes toPandas() a columnar batch transfer instead of row-by-row
        # pickling. Only used at the plotting boundary, but that boundary is where
        # a slow conversion would actually hurt.
        .config("spark.sql.execution.arrow.pyspark.enabled", str(cfg.arrow_enabled).lower())
        #
        # --- Local hygiene ---
        .config("spark.ui.enabled", str(cfg.ui_enabled).lower())
        # Keep Derby/warehouse scratch out of the repo root.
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
