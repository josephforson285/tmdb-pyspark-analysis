"""Stage 2 — raw JSONL to a validated, analysis-ready table.

Every transformation is a native Spark expression, so Catalyst can see through all
of it — no Python UDFs, which would be opaque to the optimiser.
"""

from __future__ import annotations

import functools
import logging
import operator
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from tmdb_spark.config import CleaningConfig, Config
from tmdb_spark.io_utils import write_single_csv
from tmdb_spark.schema import CORRUPT_RECORD_COLUMN, FINAL_COLUMNS, MOVIE_SCHEMA

log = logging.getLogger(__name__)

SEP = "|"
MUSD = 1_000_000.0
ROWS_PER_OUTPUT_FILE = 500_000


class DataQualityError(RuntimeError):
    """The data failed a contract check (as opposed to ConfigError: the setup is wrong)."""


# ---------------------------------------------------------------- read


def read_raw(spark: SparkSession, path: Path, cache: bool = True) -> DataFrame:
    """Read the raw JSONL under the declared schema.

    PERMISSIVE over FAILFAST.

    **The result is cached and the caller must unpersist it.** Spark refuses to
    evaluate a query referencing only the corrupt-record column
    (UNSUPPORTED_FEATURE.QUERY_ONLY_CORRUPT_RECORD_COLUMN) and prunes away any extra
    column you project to dodge that, so persisting first is the documented way to
    make the check possible at all.
    """
    if not Path(path).exists():
        raise DataQualityError(
            f"raw data not found: {path}\nRun the extract stage first: "
            "python -m tmdb_spark.pipeline extract"
        )
    df = (
        spark.read.schema(MOVIE_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_RECORD_COLUMN)
        .json(str(path))
    )
    if cache:
        df = df.cache()
    log.info("read %s under declared schema (%d fields)", Path(path).name, len(MOVIE_SCHEMA.fields))
    return df


def check_no_corrupt_records(df: DataFrame) -> DataFrame:
    """Input-side contract check: fail on unparseable lines, then drop the column.

    Requires a cached `df` — see read_raw.
    """
    corrupt = df.filter(F.col(CORRUPT_RECORD_COLUMN).isNotNull())
    n_bad = corrupt.count()
    if n_bad:
        samples = [row[CORRUPT_RECORD_COLUMN][:200] for row in corrupt.limit(3).collect()]
        raise DataQualityError(
            f"{n_bad} unparseable line(s) in the raw data. First {len(samples)}:\n"
            + "\n".join(f"  {s}" for s in samples)
        )
    return df.drop(CORRUPT_RECORD_COLUMN)


# ---------------------------------------------------------------- expressions


def pipe_join(array_col: Column) -> Column:
    """`array<string>` -> `'a|b|c'`, or NULL when there is nothing to join.

    The `when` handles the empty-after-filtering case, where `array_join` would
    return `''` — missing and empty must look the same downstream.
    """
    present = F.filter(array_col, lambda x: x.isNotNull() & (F.length(F.trim(x)) > 0))
    return (
        F.when(F.size(present) > 0, F.array_join(present, SEP))
        .otherwise(F.lit(None).cast("string"))
    )


def directors_expr(crew: Column) -> Column:
    """Every crew member whose job is 'Director', pipe-joined.

    All of them, not just the first: four films here are co-directed, and dropping
    the rest splits a duo's record across two half-rows in any per-director
    aggregate.
    """
    only_directors = F.filter(crew, lambda member: member["job"] == "Director")
    return pipe_join(F.transform(only_directors, lambda member: member["name"]))


def _non_null_count(columns: list[str]) -> Column:
    """How many of `columns` are non-NULL in this row (brief step 8)."""
    return functools.reduce(
        operator.add,
        [F.when(F.col(c).isNotNull(), F.lit(1)).otherwise(F.lit(0)) for c in columns],
    )


# ---------------------------------------------------------------- transform


def clean_movies(df: DataFrame, cfg: CleaningConfig) -> DataFrame:
    """Brief steps 1-11 as one lazy plan; the action happens when the caller writes."""
    # Step 1: drop irrelevant columns.
    df = df.drop(*[c for c in cfg.drop_columns if c in df.columns])

    # Steps 2-3: flatten the nested JSON columns.
    df = df.withColumns({
        # A single struct, not an array — direct field access.
        "belongs_to_collection": F.col("belongs_to_collection.name"),
        "genres": pipe_join(F.col("genres.name")),
        "production_companies": pipe_join(F.col("production_companies.name")),
        "production_countries": pipe_join(F.col("production_countries.name")),
        # `name` is the native spelling (日本語); english_name is the readable one.
        "spoken_languages": pipe_join(F.col("spoken_languages.english_name")),
        "cast": pipe_join(F.col("credits.cast.name")),
        "cast_size": F.coalesce(F.size(F.col("credits.cast")), F.lit(0)),
        "director": directors_expr(F.col("credits.crew")),
        "crew_size": F.coalesce(F.size(F.col("credits.crew")), F.lit(0)),
    }).drop("credits")

    # Step 5: datatypes. try_cast, not cast — under ANSI mode a bad value raises and
    # kills the run, and the brief wants it nulled. A no-op on well-formed responses;
    # this is schema-drift insurance.
    df = df.withColumns({
        "id": F.col("id").try_cast("long"),
        "budget": F.col("budget").try_cast("double"),
        "popularity": F.col("popularity").try_cast("double"),
        "release_date": F.to_date(F.col("release_date"), "yyyy-MM-dd"),
    })

    # Step 6: 0 means "TMDB does not know", not "free to produce". Left in place it
    # drags every mean toward zero and makes ROI meaningless.
    for col_name in ("budget", "revenue", "runtime"):
        df = df.withColumn(
            col_name,
            F.when(F.col(col_name) == 0, F.lit(None)).otherwise(F.col(col_name)),
        )

    df = df.withColumns({
        "budget_musd": F.col("budget") / F.lit(MUSD),
        "revenue_musd": F.col("revenue") / F.lit(MUSD),
        # A rating averaged over zero votes carries no information. Not in the brief.
        "vote_average": F.when(F.col("vote_count") == 0, F.lit(None)).otherwise(F.col("vote_average")),
    }).drop("budget", "revenue")

    for col_name in ("overview", "tagline"):
        df = df.withColumn(
            col_name,
            F.when(F.col(col_name).isin(cfg.placeholders), F.lit(None)).otherwise(F.col(col_name)),
        )

    # Steps 7-9: row filters. dropDuplicates keeps an arbitrary row among genuine
    # conflicts, which is fine because this is a guard, not a merge — the raw layer is
    # append-once-per-id, and validate.py fails if any duplicate survives.
    df = df.dropDuplicates(["id"]).filter(F.col("id").isNotNull() & F.col("title").isNotNull())
    df = df.filter(_non_null_count(FINAL_COLUMNS) >= F.lit(cfg.min_non_null_columns))
    df = df.filter(F.col("status") == F.lit(cfg.keep_status)).drop("status")

    # Steps 10-11. "Reset index" has no Spark equivalent — a DataFrame has no index.
    # Ordering is applied per query in the KPI stage, where it means something.
    return df.select(*FINAL_COLUMNS)


# ---------------------------------------------------------------- write


def write_clean(df: DataFrame, cfg: Config) -> int:
    """Persist the cleaned table as Parquet, plus a single-file CSV mirror.

    Parquet is the real artifact — it round-trips the schema, so downstream stages
    get `release_date` as a date without re-specifying `parse_dates`. The CSV mirror
    is for humans and for the parity test.
    """
    parquet_path, csv_path = cfg.paths.clean, cfg.paths.clean_csv
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    # Cached because df feeds three actions below; without it the nested JSON is
    # re-parsed for each one.
    df = df.cache()
    try:
        n_rows = df.count()

        # dropDuplicates shuffled, so the plan arrives with shuffle.partitions
        # partitions — 8 near-empty Parquet files for 18 rows. Size the output by row
        # count instead: fewer, larger files.
        output_partitions = max(1, -(-n_rows // ROWS_PER_OUTPUT_FILE))
        df.coalesce(output_partitions).write.mode("overwrite").parquet(str(parquet_path))
        log.info("wrote %d rows in %d file(s) -> %s", n_rows, output_partitions, parquet_path)
        write_single_csv(df, csv_path, log_label="clean CSV mirror")
        return n_rows
    finally:
        df.unpersist()


def read_clean(spark: SparkSession, cfg: Config) -> DataFrame:
    """Read the cleaned Parquet — the entry point for every downstream stage.

    Parquet carries its own schema, so nothing here is inferred. What it cannot tell
    us is whether that schema is the one this *version* of the code expects: a
    Parquet left over from an earlier FINAL_COLUMNS survives the `clean` stage's
    skip-if-exists check, and the mismatch then surfaces as an UNRESOLVED_COLUMN
    stack trace from deep inside a downstream aggregate. Checking the contract at the
    boundary costs nothing (schema only, no scan) and names the fix.
    """
    path = cfg.paths.clean
    if not path.exists():
        raise DataQualityError(
            f"cleaned data not found: {path}\nRun: python -m tmdb_spark.pipeline clean"
        )
    df = spark.read.parquet(str(path))
    if list(df.columns) != FINAL_COLUMNS:
        missing = [c for c in FINAL_COLUMNS if c not in df.columns]
        extra = [c for c in df.columns if c not in FINAL_COLUMNS]
        raise DataQualityError(
            f"{path.name} does not match the expected column contract "
            f"(missing={missing}, unexpected={extra}, or wrong order). It was probably "
            "written by an older version of the pipeline.\n"
            "Rebuild it: python -m tmdb_spark.pipeline clean --force"
        )
    return df
