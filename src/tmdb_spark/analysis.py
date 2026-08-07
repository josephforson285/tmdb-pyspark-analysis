"""Stage 3b — EDA and the franchise / director aggregations (brief steps 2.4, 3.3-3.5).

Every table this module produces is written to `reports/tables/` as a CSV.

That is a direct response to review feedback on the Pandas version of this
project: the franchise comparison and director ranking existed only as rendered
output inside a notebook, so the numbers quoted in the final report were not
traceable to any artifact. Nothing could diff them, test them, or regenerate them
without a human re-running a notebook. Results that matter are files.
"""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from tmdb_spark.cleaning import read_clean
from tmdb_spark.config import Config
from tmdb_spark.io_utils import clear_dir, write_ranked_csv, write_single_csv
from tmdb_spark.kpi import (
    PIPE_SPLIT,
    RANKINGS,
    SEARCHES,
    add_financial_metrics,
    rank_movies,
    run_search,
    top_n_per_group,
)

log = logging.getLogger(__name__)

# Columns carried into the ranking artifacts — enough to justify the ranking
# without dumping the full overview text into every CSV.
RANKING_COLUMNS = [
    "id", "title", "release_date", "budget_musd", "revenue_musd",
    "profit_musd", "roi", "vote_count", "vote_average", "popularity",
]


def add_franchise_flag(df: DataFrame) -> DataFrame:
    """Label each movie Franchise or Standalone by collection membership."""
    return df.withColumn(
        "franchise",
        F.when(F.col("belongs_to_collection").isNotNull(), F.lit("Franchise")).otherwise(
            F.lit("Standalone")
        ),
    )


def value_counts(df: DataFrame, column: str) -> DataFrame:
    """Spark's answer to `Series.value_counts()` (brief step 4).

    There is no `value_counts` in Spark — the idiom is an explicit groupBy. Nulls
    are counted rather than dropped, because "how many rows are missing this" is
    usually the anomaly you opened value_counts to find.
    """
    return df.groupBy(column).count().orderBy(F.desc("count"), F.col(column).asc_nulls_last())


def token_counts(df: DataFrame, column: str) -> DataFrame:
    """Frequency of individual tokens inside a pipe-separated column.

    For `genres` = "Action|Adventure", the useful count is per genre, not per
    unique combination — so explode first. `explode` drops NULL and empty arrays,
    which is the wanted behaviour: a movie with no genres contributes no genre.
    """
    return (
        df.select(F.explode(F.split(F.col(column), PIPE_SPLIT)).alias(column))
        .groupBy(column)
        .count()
        .orderBy(F.desc("count"), F.col(column).asc())
    )


def franchise_vs_standalone(df: DataFrame) -> DataFrame:
    """Franchise vs standalone on the five metrics the brief asks for (step 3.3).

    `F.median` is **exact**. Spark also offers `percentile_approx`, which uses a
    bounded-memory sketch and trades accuracy for a single pass — the right call on
    billions of rows, pointless here, and it would make the reported figure
    unreproducible for no benefit. The choice is deliberate, not the default.

    Median rather than mean for ROI specifically: ROI is a ratio with a long right
    tail, where one outlier moves the mean and leaves the median alone.
    """
    return (
        add_franchise_flag(df)
        .groupBy("franchise")
        .agg(
            F.count(F.lit(1)).alias("num_movies"),
            F.round(F.mean("revenue_musd"), 2).alias("mean_revenue_musd"),
            F.round(F.median("roi"), 2).alias("median_roi"),
            F.round(F.mean("budget_musd"), 2).alias("mean_budget_musd"),
            F.round(F.mean("popularity"), 2).alias("mean_popularity"),
            F.round(F.mean("vote_average"), 2).alias("mean_rating"),
        )
        .orderBy("franchise")
    )


def top_franchises(df: DataFrame) -> DataFrame:
    """Most successful franchises (brief step 3.4)."""
    return (
        df.filter(F.col("belongs_to_collection").isNotNull())
        .groupBy("belongs_to_collection")
        .agg(
            F.count(F.lit(1)).alias("num_movies"),
            F.round(F.sum("budget_musd"), 2).alias("total_budget_musd"),
            F.round(F.mean("budget_musd"), 2).alias("mean_budget_musd"),
            F.round(F.sum("revenue_musd"), 2).alias("total_revenue_musd"),
            F.round(F.mean("revenue_musd"), 2).alias("mean_revenue_musd"),
            F.round(F.mean("vote_average"), 2).alias("mean_rating"),
        )
        .orderBy(F.desc("total_revenue_musd"))
    )


def top_directors(df: DataFrame) -> DataFrame:
    """Most successful directors (brief step 3.5).

    `director` holds pipe-separated names because co-directed films are common in
    this data. Splitting and exploding credits each director individually for the
    same film — without it the Russo brothers appear as two unrelated one-film
    directors and their combined $4.85B is invisible. This was a real bug found in
    the Pandas version of this project by reading the output.
    """
    return (
        df.withColumn("director", F.explode(F.split(F.col("director"), PIPE_SPLIT)))
        .groupBy("director")
        .agg(
            F.count(F.lit(1)).alias("num_movies"),
            F.round(F.sum("revenue_musd"), 2).alias("total_revenue_musd"),
            F.round(F.mean("vote_average"), 2).alias("mean_rating"),
        )
        .orderBy(F.desc("total_revenue_musd"))
    )


def numeric_profile(df: DataFrame) -> DataFrame:
    """Per-column count / nulls / min / mean / max for the numeric columns.

    `df.describe()` exists but omits null counts, and for this dataset the null
    counts are the interesting part — they are the direct consequence of turning
    every 0 budget, 0 revenue and 0-vote rating into NULL.

    Built as a single aggregate then unpivoted, so it is one job rather than one
    job per column.
    """
    numeric = [
        "budget_musd", "revenue_musd", "profit_musd", "roi",
        "vote_count", "vote_average", "popularity", "runtime",
    ]
    numeric = [c for c in numeric if c in df.columns]
    total = F.count(F.lit(1))

    aggregates = []
    for col in numeric:
        # Cast before rounding: min/max over an integer column (vote_count, runtime)
        # return integers, and the output schema declares one uniform double type
        # for every statistic so the unpivoted table is well-typed.
        value = F.col(col).cast("double")
        aggregates += [
            F.count(F.col(col)).alias(f"{col}__non_null"),
            (total - F.count(F.col(col))).alias(f"{col}__nulls"),
            F.round(F.min(value), 2).alias(f"{col}__min"),
            F.round(F.mean(value), 2).alias(f"{col}__mean"),
            F.round(F.median(value), 2).alias(f"{col}__median"),
            F.round(F.max(value), 2).alias(f"{col}__max"),
        ]
    row = df.agg(*aggregates).collect()[0].asDict()

    def as_float(value):
        """None must stay None — an all-null column has no min."""
        return None if value is None else float(value)

    return df.sparkSession.createDataFrame(
        [
            (
                col,
                int(row[f"{col}__non_null"]),
                int(row[f"{col}__nulls"]),
                as_float(row[f"{col}__min"]),
                as_float(row[f"{col}__mean"]),
                as_float(row[f"{col}__median"]),
                as_float(row[f"{col}__max"]),
            )
            for col in numeric
        ],
        "column string, non_null int, nulls int, min double, mean double, median double, max double",
    )


def run_analysis(spark: SparkSession, cfg: Config) -> dict[str, int]:
    """The analyze stage: read clean Parquet, write every table to reports/tables/."""
    tables_dir = cfg.paths.tables
    tables_dir.mkdir(parents=True, exist_ok=True)
    clear_dir(tables_dir, "*.csv")

    movies = add_financial_metrics(read_clean(spark, cfg))

    # Cached because every table below scans the same 18-row table. One parse of
    # the Parquet, many aggregates.
    movies = movies.cache()
    written: dict[str, int] = {}
    try:
        # --- brief 3.1: the ten rankings -------------------------------------
        for spec in RANKINGS:
            ranked = rank_movies(
                movies,
                by=spec.by,
                top_n=cfg.analysis.top_n,
                ascending=spec.ascending,
                min_budget=cfg.analysis.roi_min_budget_musd if spec.use_min_budget else None,
                min_votes=cfg.analysis.rating_min_votes if spec.use_min_votes else None,
            )
            written[f"ranking_{spec.name}"] = write_ranked_csv(
                ranked.select(*RANKING_COLUMNS),
                tables_dir / f"ranking_{spec.name}.csv",
                spec.label,
            )

        # --- brief 3.2: the two search queries -------------------------------
        for search in SEARCHES:
            result = run_search(movies, search)
            n = result.count()
            write_single_csv(
                result.select(*RANKING_COLUMNS, "genres", "cast", "director"),
                tables_dir / f"search_{search.name}.csv",
                search.description,
            )
            written[f"search_{search.name}"] = n
            if n == 0:
                # Honest reporting: these two people are simply not in this
                # 18-movie sample. An empty result is a finding about the sample,
                # not a broken query — see reports/final_report.md.
                log.warning(
                    "search '%s' matched 0 movies — the sample contains no such films",
                    search.name,
                )

        # --- brief 3.3-3.5: aggregations --------------------------------------
        for name, table in {
            "franchise_vs_standalone": franchise_vs_standalone(movies),
            "top_franchises": top_franchises(movies),
            "top_directors": top_directors(movies),
        }.items():
            write_single_csv(table, tables_dir / f"{name}.csv", name)
            written[name] = 1

        # --- brief 2.4 + EDA objective ---------------------------------------
        write_single_csv(numeric_profile(movies), tables_dir / "eda_numeric_profile.csv", "numeric profile")
        for column in ("original_language", "belongs_to_collection"):
            write_single_csv(
                value_counts(movies, column), tables_dir / f"eda_value_counts_{column}.csv", column
            )
        for column in ("genres", "production_countries", "spoken_languages"):
            write_single_csv(
                token_counts(movies, column), tables_dir / f"eda_token_counts_{column}.csv", column
            )

        # Per-group ranking — the case that genuinely needs a window function.
        best_per_genre = top_n_per_group(
            movies.withColumn("genre", F.explode(F.split(F.col("genres"), PIPE_SPLIT))),
            group_col="genre",
            by="vote_average",
            n=1,
        ).select("genre", "title", "vote_average", "revenue_musd").orderBy("genre")
        write_single_csv(best_per_genre, tables_dir / "best_movie_per_genre.csv", "best per genre")

        log.info("analyze: wrote %d tables -> %s", len(list(tables_dir.glob('*.csv'))), tables_dir)
        return written
    finally:
        movies.unpersist()
