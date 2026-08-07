"""Contract checks at the pipeline boundaries.

Two things distinguish this from the Pandas version's `validate()`:

1. **It raises instead of asserting.** `python -O` strips `assert` statements
   entirely, which would silently turn data validation into a no-op. Asserts are
   for programmer errors; a failed data contract is an operational condition and
   needs a real exception.

2. **It runs as one Spark job, not one per check.** Each `df.filter(...).count()`
   is a separate action that re-executes the plan. Ten checks written that way
   means ten passes over the data. Every check here is expressed as an aggregate
   over the same scan, so `.collect()` is called exactly once and all violations
   are reported together instead of one per run.
"""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType

from tmdb_spark.cleaning import DataQualityError
from tmdb_spark.schema import FINAL_COLUMNS

log = logging.getLogger(__name__)


def _count_if(condition, alias: str):
    """An aggregate that counts rows violating a condition, named for the report."""
    return F.sum(F.when(condition, F.lit(1)).otherwise(F.lit(0))).alias(alias)


def validate_clean(df: DataFrame) -> dict:
    """Validate the cleaned table. Raises DataQualityError listing every violation.

    Returns a summary dict on success so the caller can log or persist it.
    """
    problems: list[str] = []

    # --- schema-level checks: free, no data scan needed -------------------
    if list(df.columns) != FINAL_COLUMNS:
        missing = [c for c in FINAL_COLUMNS if c not in df.columns]
        extra = [c for c in df.columns if c not in FINAL_COLUMNS]
        problems.append(
            f"column contract broken (missing={missing}, unexpected={extra}, "
            f"or wrong order)"
        )

    dtypes = dict(df.dtypes)
    if not isinstance(df.schema["release_date"].dataType, DateType):
        problems.append(f"release_date must be date, got {dtypes.get('release_date')}")
    for money in ("budget_musd", "revenue_musd"):
        if not isinstance(df.schema[money].dataType, DoubleType):
            problems.append(f"{money} must be double, got {dtypes.get(money)}")

    # Bail out before scanning if the shape itself is wrong — the row checks below
    # would fail confusingly on a table with the wrong columns.
    if problems:
        raise DataQualityError(
            "cleaned data failed its contract:\n" + "\n".join(f"  - {p}" for p in problems)
        )

    # --- row-level checks: all of them in a single aggregate --------------
    stats = df.agg(
        F.count(F.lit(1)).alias("n_rows"),
        F.countDistinct("id").alias("n_distinct_ids"),
        _count_if(F.col("id").isNull(), "null_id"),
        _count_if(F.col("title").isNull(), "null_title"),
        # 0 was meant to become NULL in cleaning; a 0 surviving here means that
        # step regressed.
        _count_if(F.col("budget_musd") <= 0, "non_positive_budget"),
        _count_if(F.col("revenue_musd") <= 0, "non_positive_revenue"),
        _count_if(F.col("runtime") <= 0, "non_positive_runtime"),
        # A rating must not survive with zero votes backing it.
        _count_if((F.col("vote_count") == 0) & F.col("vote_average").isNotNull(), "rated_with_no_votes"),
        _count_if(F.col("vote_count") < 0, "negative_vote_count"),
        # Empty strings should have been normalised to NULL by pipe_join.
        _count_if(F.col("genres") == F.lit(""), "empty_string_genres"),
        _count_if(F.col("cast") == F.lit(""), "empty_string_cast"),
        _count_if(F.col("release_date") > F.current_date(), "released_in_the_future"),
    ).collect()[0].asDict()

    if stats["n_rows"] == 0:
        problems.append("cleaned table is empty — every row was filtered out")
    if stats["n_distinct_ids"] != stats["n_rows"]:
        problems.append(
            f"duplicate movie ids: {stats['n_rows']} rows but "
            f"{stats['n_distinct_ids']} distinct ids"
        )
    for key, message in {
        "null_id": "rows with a NULL id",
        "null_title": "rows with a NULL title",
        "non_positive_budget": "rows with budget_musd <= 0 (should be NULL)",
        "non_positive_revenue": "rows with revenue_musd <= 0 (should be NULL)",
        "non_positive_runtime": "rows with runtime <= 0 (should be NULL)",
        "rated_with_no_votes": "rows with a vote_average but vote_count = 0",
        "negative_vote_count": "rows with a negative vote_count",
        "empty_string_genres": "rows where genres is '' instead of NULL",
        "empty_string_cast": "rows where cast is '' instead of NULL",
        "released_in_the_future": "rows with a release_date in the future",
    }.items():
        if stats.get(key):
            problems.append(f"{stats[key]} {message}")

    if problems:
        raise DataQualityError(
            "cleaned data failed its contract:\n" + "\n".join(f"  - {p}" for p in problems)
        )

    log.info(
        "validation passed: %d movies, %d columns, %d distinct ids",
        stats["n_rows"], len(df.columns), stats["n_distinct_ids"],
    )
    return stats


def validate_extraction(requested: list[int], fetched: int, not_found: int, failed: list[int]) -> None:
    """Sanity-check the extract stage's own bookkeeping.

    Failures are reported but not raised: partial data is still useful, and the
    manifest records exactly what is missing. Losing *everything* is a real error.
    """
    if fetched == 0:
        raise DataQualityError(
            f"extraction fetched 0 of {len(requested)} movies "
            f"({not_found} not found, {len(failed)} failed). Check TMDB_API_KEY "
            "and network access."
        )
    if failed:
        log.warning(
            "extraction incomplete: %d/%d fetched, failed ids %s (rerun `extract` to retry)",
            fetched, len(requested), failed,
        )
