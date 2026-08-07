"""Stage 2 — raw JSONL to a validated, analysis-ready table (brief steps 1-11).

**Not one Python UDF in this module.** That is the central performance decision of
the project, so it is worth being explicit about why.

A Python UDF is a black box to Catalyst. It cannot be reordered, pushed down or
fused into whole-stage codegen, and every row is serialised out of the JVM into a
Python worker and back. The Pandas version of this project leaned on `.apply()`
for exactly these transformations, and the mechanical translation of `.apply()` is
`F.udf` — which would make this the slowest module in a project graded on
efficiency.

Every transformation here is a native Spark expression instead:

    Pandas                                   Spark (native)
    ---------------------------------------  -----------------------------------------
    df['genres'].apply(extract_names)        array_join(col('genres.name'), '|')
    df['credits'].apply(extract_director)    transform(filter(crew, job='Director'), name)
    df['x'].apply(lambda c: len(c))          size(col('credits.cast'))
    coll.apply(extract_collection_name)      col('belongs_to_collection.name')
    pd.to_numeric(x, errors='coerce')        col(x).try_cast('double')

The middle column shrank into the right column because nested data is Spark's home
turf: with the schema declared in schema.py, `genres` is `array<struct<name>>`, so
`col('genres.name')` yields `array<string>` in one expression — no explode, no
regrouping, no UDF.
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

SEP = "|"           # the brief's separator for multi-valued fields
MUSD = 1_000_000.0  # brief step 6: budget and revenue in millions of USD

# Target rows per output Parquet file. Deliberately generous: the cost being
# avoided is many tiny files, and this dataset is far below one file's worth.
ROWS_PER_OUTPUT_FILE = 500_000


class DataQualityError(RuntimeError):
    """Input or output failed a contract check.

    Distinct from ConfigError: this means the *data* is wrong, not the setup.
    """


# ---------------------------------------------------------------- read


def read_raw(spark: SparkSession, path: Path, cache: bool = True) -> DataFrame:
    """Read the raw JSONL under the declared schema.

    PERMISSIVE mode with a corrupt-record column is chosen over the alternatives
    deliberately:

      * FAILFAST aborts on the first bad line, so you fix them one run at a time.
      * DROPMALFORMED discards them silently — the worst option, because the row
        count quietly shrinks and nothing tells you.
      * PERMISSIVE captures every bad line in `_corrupt_record`, which lets the
        validation below fail loudly *and* show all of them at once.

    **The returned DataFrame is cached and the caller must unpersist it.** That is
    not a stylistic choice: Spark refuses to evaluate a query whose referenced
    columns are only the corrupt-record column
    (UNSUPPORTED_FEATURE.QUERY_ONLY_CORRUPT_RECORD_COLUMN), because that column is
    produced by the parse itself and a query touching nothing else has no scan to
    hang it on. Projecting a second column alongside does not help — Catalyst
    prunes it back out. Spark's own error message prescribes persisting the parsed
    result first, which is what `cache=True` does.

    It also happens to be the right performance call: the clean stage scans this
    plan for the corrupt-record check, the row count and two writes, so without a
    cache the 2.5 MB of nested JSON is parsed four times.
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
    """Fail loudly on unparseable input lines, then drop the corrupt column.

    This is the input-side contract check. The Pandas version of this project
    validated its output thoroughly and its input not at all.
    """
    # Requires `df` to be cached — see read_raw's docstring for why Spark demands
    # it before the corrupt-record column can be queried at all.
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

    Mirrors the Pandas helper's contract exactly: blank and missing entries are
    dropped, and an empty result is NULL rather than an empty string — so
    "no genres recorded" and "genres field absent" look the same downstream.

    `array_join` on a NULL array already returns NULL; the `when` is needed for
    the *empty after filtering* case, where `array_join` would return `''`.
    """
    present = F.filter(array_col, lambda x: x.isNotNull() & (F.length(F.trim(x)) > 0))
    return (
        F.when(F.size(present) > 0, F.array_join(present, SEP))
        .otherwise(F.lit(None).cast("string"))
    )


def directors_expr(crew: Column) -> Column:
    """All crew members whose job is 'Director', pipe-joined.

    Co-directed films are common in this data — both Avengers films (the Russo
    brothers) and both Frozen films (Buck & Lee). Keeping only the first credited
    name splits a directing duo's track record across two half-rows in any
    per-director aggregate, which materially changed the director ranking in the
    Pandas version of this project.

    `filter` then `transform` are Spark's higher-order functions: they run inside
    the JVM on the array, so this stays native despite reading like a Python
    list comprehension.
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
    """The full brief step 1-11 transformation, as one lazy plan.

    Nothing here triggers a job: it builds a single logical plan that Catalyst
    optimises as a whole, and the action happens when the caller writes.
    """
    # --- step 1: drop irrelevant columns ---------------------------------
    # Declared in the schema so this is a visible step; Catalyst prunes the
    # projection back to the source, so the parser never materialises them.
    df = df.drop(*[c for c in cfg.drop_columns if c in df.columns])

    # --- steps 2-3: flatten the nested JSON columns -----------------------
    df = df.withColumns({
        # A single struct, not an array — direct field access.
        "belongs_to_collection": F.col("belongs_to_collection.name"),
        "genres": pipe_join(F.col("genres.name")),
        "production_companies": pipe_join(F.col("production_companies.name")),
        "production_countries": pipe_join(F.col("production_countries.name")),
        # `name` is the native spelling (日本語); english_name is the readable one.
        "spoken_languages": pipe_join(F.col("spoken_languages.english_name")),
        # credits -> cast, cast_size, director, crew_size
        "cast": pipe_join(F.col("credits.cast.name")),
        "cast_size": F.coalesce(F.size(F.col("credits.cast")), F.lit(0)),
        "director": directors_expr(F.col("credits.crew")),
        "crew_size": F.coalesce(F.size(F.col("credits.crew")), F.lit(0)),
    }).drop("credits")

    # --- step 5: datatypes -----------------------------------------------
    # try_cast, not cast. Spark 4 runs with ANSI mode ON by default, where
    # cast('abc' AS double) RAISES CAST_INVALID_INPUT and kills the job. The brief
    # asks for invalid values to become NaN, and try_cast is exactly that: NULL on
    # failure, strict everywhere else. The alternative — spark.sql.ansi.enabled=false
    # — would disable the safety rail for the entire job to soften three columns.
    #
    # The declared schema already types these correctly, so on well-formed TMDB
    # responses this is a no-op. It earns its place as schema-drift insurance: the
    # day TMDB returns "N/A" for a budget, this nulls one field instead of failing
    # the run.
    df = df.withColumns({
        "id": F.col("id").try_cast("long"),
        "budget": F.col("budget").try_cast("double"),
        "popularity": F.col("popularity").try_cast("double"),
        "release_date": F.to_date(F.col("release_date"), "yyyy-MM-dd"),
    })

    # --- step 6: unrealistic values and unit conversion -------------------
    # 0 means "TMDB does not know", not "free to produce" / "no one watched".
    # Left in place it drags every mean toward zero and makes ROI meaningless.
    for col_name in ("budget", "revenue", "runtime"):
        df = df.withColumn(
            col_name,
            F.when(F.col(col_name) == 0, F.lit(None)).otherwise(F.col(col_name)),
        )

    df = df.withColumns({
        "budget_musd": F.col("budget") / F.lit(MUSD),
        "revenue_musd": F.col("revenue") / F.lit(MUSD),
        # A rating averaged over zero votes carries no information. Not in the
        # brief; caught by looking at the data.
        "vote_average": F.when(F.col("vote_count") == 0, F.lit(None)).otherwise(F.col("vote_average")),
    }).drop("budget", "revenue")

    # Placeholder prose the API emits when it has nothing to say -> NULL.
    for col_name in ("overview", "tagline"):
        df = df.withColumn(
            col_name,
            F.when(F.col(col_name).isin(cfg.placeholders), F.lit(None)).otherwise(F.col(col_name)),
        )

    # --- steps 7-9: row-level filters ------------------------------------
    # dropDuplicates keeps an arbitrary row among genuine conflicts (unlike Pandas'
    # keep='first'). That is acceptable here because this is a *guard*, not a merge:
    # the raw layer is append-once-per-id, so duplicates mean a rerun anomaly rather
    # than two competing versions. validate.py fails if any survive.
    df = df.dropDuplicates(["id"]).filter(F.col("id").isNotNull() & F.col("title").isNotNull())

    # Brief step 8, counted over the 22 final columns.
    df = df.filter(_non_null_count(FINAL_COLUMNS) >= F.lit(cfg.min_non_null_columns))

    df = df.filter(F.col("status") == F.lit(cfg.keep_status)).drop("status")

    # --- steps 10-11: final shape ----------------------------------------
    # "Reset index" has no Spark equivalent — a DataFrame is an unordered
    # distributed collection with no index to reset. Row order is not part of the
    # contract; the ordering that matters is applied per query in the KPI stage.
    return df.select(*FINAL_COLUMNS)


# ---------------------------------------------------------------- write


def write_clean(df: DataFrame, cfg: Config) -> int:
    """Persist the cleaned table as Parquet, plus a single-file CSV mirror.

    Parquet is the real artifact: it round-trips the schema, so downstream stages
    read `release_date` as a date without every consumer having to re-specify
    `parse_dates`. It is also columnar, so the KPI stage reads only the columns it
    touches.

    The CSV mirror exists for humans (and for the parity test against the Pandas
    implementation). Spark writes a *directory* of part files, so getting one file
    at one path needs `coalesce(1)` and a rename — acceptable here only because the
    output is 18 rows. `coalesce(1)` on a large result funnels everything through a
    single task and is exactly the wrong move at scale.
    """
    parquet_path, csv_path = cfg.paths.clean, cfg.paths.clean_csv
    parquet_path.parent.mkdir(parents=True, exist_ok=True)

    # Cache because df feeds three actions: the row count, the Parquet write and
    # the CSV write. Without it, the entire plan — including re-reading and
    # re-parsing 3.5 MB of nested JSON — runs three times. Unpersisted in `finally`
    # so a failure does not leak a cached block for the rest of the session.
    df = df.cache()
    try:
        n_rows = df.count()

        # `dropDuplicates` shuffles, so the plan arrives here with
        # spark.sql.shuffle.partitions partitions — which for 18 rows means 8
        # Parquet files of a few hundred bytes each. That is the small-files
        # problem: every file carries footer/metadata overhead and costs a task to
        # read, so thousands of tiny files can make a read slower than the data
        # justifies. Sizing the output by row count fixes it here and states the
        # rule that generalises: aim for fewer, larger files (~128 MB is the usual
        # target), not one per shuffle partition.
        output_partitions = max(1, -(-n_rows // ROWS_PER_OUTPUT_FILE))
        df.coalesce(output_partitions).write.mode("overwrite").parquet(str(parquet_path))
        log.info("wrote %d rows in %d file(s) -> %s", n_rows, output_partitions, parquet_path)
        write_single_csv(df, csv_path, log_label="clean CSV mirror")
        return n_rows
    finally:
        df.unpersist()


def read_clean(spark: SparkSession, cfg: Config) -> DataFrame:
    """Read the cleaned Parquet — the entry point for every downstream stage."""
    path = cfg.paths.clean
    if not path.exists():
        raise DataQualityError(
            f"cleaned data not found: {path}\nRun: python -m tmdb_spark.pipeline clean"
        )
    return spark.read.parquet(str(path))
