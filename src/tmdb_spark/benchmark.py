"""Stage 5 — synthetic scale demonstration.

The brief grades performance against 18 movies, where every plan finishes in
milliseconds and Spark's fixed overheads dominate any timing. So the same
transformations also run over generated data at millions of rows, isolating five
decisions: native vs Python UDF, shuffle.partitions, broadcast vs shuffle join,
Parquet vs CSV, and cache vs recompute.

Method: every timed action is `write.format("noop")` so disk I/O stays out of the
measurement, each case gets a discarded warm-up run because the JVM JITs on first
execution, and the generator uses only native expressions — building test data with
a UDF would contaminate case 1. Values derive from a hash of the row index, so the
data is pseudo-random but identical on every run.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

from tmdb_spark.cleaning import clean_movies
from tmdb_spark.config import Config
from tmdb_spark.session import build_session

log = logging.getLogger(__name__)

# Knuth multiplicative hash — spreads consecutive ids across the range.
HASH_MULTIPLIER = 2_654_435_761

GENRE_POOL = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Drama",
    "Family", "Fantasy", "Horror", "Mystery", "Romance", "Science Fiction",
    "Thriller", "War", "Western",
]
COUNTRY_POOL = ["United States of America", "United Kingdom", "France", "Japan", "Canada"]
LANGUAGE_POOL = ["English", "French", "Japanese", "Spanish", "German"]


@dataclass
class Timing:
    case: str
    variant: str
    seconds: float
    rows: int
    note: str = ""


@dataclass
class BenchmarkReport:
    timings: list[Timing] = field(default_factory=list)
    plans: dict[str, str] = field(default_factory=dict)

    def add(self, case: str, variant: str, seconds: float, rows: int, note: str = "") -> None:
        self.timings.append(Timing(case, variant, seconds, rows, note))
        log.info("  %-28s %-22s %7.2fs  %s", case, variant, seconds, note)


# ---------------------------------------------------------------- helpers


def _noop_write(df: DataFrame) -> None:
    """Execute a plan fully and discard the result."""
    df.write.format("noop").mode("overwrite").save()


def time_action(df: DataFrame, warmup: bool = True) -> float:
    """Time one full execution of `df`'s plan, after a discarded warm-up."""
    if warmup:
        _noop_write(df)
    start = time.perf_counter()
    _noop_write(df)
    return time.perf_counter() - start


def _rand(seed_col, salt: int, modulo: int):
    """Deterministic pseudo-random integer in [0, modulo) from a row id."""
    return F.pmod((seed_col + F.lit(salt)) * F.lit(HASH_MULTIPLIER), F.lit(modulo))


def _struct_array(names_col):
    """`array<string>` -> `array<struct<name>>`, matching the TMDB shape."""
    return F.transform(names_col, lambda name: F.struct(name.alias("name")))


def generate_synthetic(spark: SparkSession, n_rows: int, seed: int) -> DataFrame:
    """Generate `n_rows` TMDB-shaped movies using only native expressions.

    Shaped closely enough that the real `clean_movies` runs over it unchanged, and
    seeded with the messy cases cleaning exists to handle: zero budgets, zero vote
    counts, placeholder overviews, co-directed films, duplicate ids.
    """
    ids = F.col("id")
    genre_pool = F.array(*[F.lit(g) for g in GENRE_POOL])
    country_pool = F.array(*[F.lit(c) for c in COUNTRY_POOL])
    language_pool = F.array(*[F.lit(l) for l in LANGUAGE_POOL])

    n_genres = _rand(ids, seed + 1, 3) + F.lit(1)        # 1-3 genres per movie
    genre_start = _rand(ids, seed + 2, len(GENRE_POOL) - 3) + F.lit(1)
    n_cast = _rand(ids, seed + 3, 5) + F.lit(1)          # 1-5 cast members
    n_crew = _rand(ids, seed + 4, 3) + F.lit(1)
    # Every 7th film is co-directed, so the director-splitting path is exercised.
    co_directed = _rand(ids, seed + 5, 7) == F.lit(0)

    return (
        spark.range(0, n_rows, numPartitions=spark.sparkContext.defaultParallelism * 4)
        .withColumns({
            # A duplicate every 10,000 rows, so dropDuplicates has real work.
            "id": F.when(F.pmod(ids, F.lit(10_000)) == 0, ids - F.lit(1)).otherwise(ids),
            "title": F.concat(F.lit("Synthetic Movie "), ids.cast(StringType())),
            "tagline": F.when(_rand(ids, seed + 6, 10) == F.lit(0), F.lit("No Data"))
                        .otherwise(F.concat(F.lit("Tagline for "), ids.cast(StringType()))),
            "overview": F.when(_rand(ids, seed + 7, 12) == F.lit(0), F.lit("No overview found."))
                         .otherwise(F.lit("A synthetic overview of adequate length.")),
            # `date_add` needs an INT offset, but `_rand` must stay BIGINT elsewhere:
            # revenue reaches 2.5e9, which overflows int32 and raises under ANSI mode.
            "release_date": F.date_format(
                F.date_add(F.lit("1985-01-01").cast("date"), _rand(ids, seed + 8, 14_600).cast("int")),
                "yyyy-MM-dd",
            ),
            "status": F.when(_rand(ids, seed + 9, 25) == F.lit(0), F.lit("Rumored")).otherwise(F.lit("Released")),
            "poster_path": F.concat(F.lit("/synthetic_"), ids.cast(StringType()), F.lit(".jpg")),
            # One in 8 has an unknown (0) budget.
            "budget": F.when(_rand(ids, seed + 10, 8) == F.lit(0), F.lit(0))
                       .otherwise(_rand(ids, seed + 11, 300) * F.lit(1_000_000) + F.lit(1_000_000)),
            "revenue": _rand(ids, seed + 12, 2_500) * F.lit(1_000_000),
            "vote_count": F.when(_rand(ids, seed + 13, 20) == F.lit(0), F.lit(0))
                           .otherwise(_rand(ids, seed + 14, 30_000) + F.lit(1)),
            "vote_average": (_rand(ids, seed + 15, 100).cast("double") / F.lit(10.0)),
            "popularity": (_rand(ids, seed + 16, 5_000).cast("double") / F.lit(100.0)),
            "runtime": _rand(ids, seed + 17, 120) + F.lit(70),
            "original_language": F.element_at(
                F.array(F.lit("en"), F.lit("fr"), F.lit("ja"), F.lit("es")),
                (_rand(ids, seed + 18, 4) + F.lit(1)).cast("int"),
            ),
            "genres": _struct_array(F.slice(genre_pool, genre_start, n_genres)),
            "production_countries": _struct_array(F.slice(country_pool, F.lit(1), F.lit(2))),
            "production_companies": _struct_array(
                F.array(F.concat(F.lit("Studio "), _rand(ids, seed + 19, 50).cast(StringType())))
            ),
            # english_name, not name.
            "spoken_languages": F.transform(
                F.slice(language_pool, F.lit(1), F.lit(2)),
                lambda name: F.struct(name.alias("english_name"), name.alias("name")),
            ),
            # One in 3 belongs to one of 500 collections.
            "belongs_to_collection": F.when(
                _rand(ids, seed + 20, 3) == F.lit(0),
                F.struct(
                    _rand(ids, seed + 21, 500).alias("id"),
                    F.concat(F.lit("Collection "), _rand(ids, seed + 21, 500).cast(StringType())).alias("name"),
                ),
            ).otherwise(F.lit(None)),
            "credits": F.struct(
                _struct_array(
                    F.transform(
                        F.sequence(F.lit(1), n_cast),
                        lambda i: F.concat(F.lit("Actor "), (_rand(ids, seed + 22, 9_000) + i).cast(StringType())),
                    )
                ).alias("cast"),
                F.concat(
                    # Always one Director, plus a second for co-directed films.
                    F.array(
                        F.struct(
                            F.concat(F.lit("Director "), _rand(ids, seed + 23, 800).cast(StringType())).alias("name"),
                            F.lit("Director").alias("job"),
                        )
                    ),
                    F.when(
                        co_directed,
                        F.array(
                            F.struct(
                                F.concat(F.lit("Director "), _rand(ids, seed + 24, 800).cast(StringType())).alias("name"),
                                F.lit("Director").alias("job"),
                            )
                        ),
                    ).otherwise(F.array()),
                    F.transform(
                        F.sequence(F.lit(1), n_crew),
                        lambda i: F.struct(
                            F.concat(F.lit("Crew "), (_rand(ids, seed + 25, 5_000) + i).cast(StringType())).alias("name"),
                            F.lit("Producer").alias("job"),
                        ),
                    ),
                ).alias("crew"),
            ),
            # Present so the drop step has something to drop.
            "adult": F.lit(False),
            "imdb_id": F.concat(F.lit("tt"), ids.cast(StringType())),
            "original_title": F.concat(F.lit("Synthetic Movie "), ids.cast(StringType())),
            "video": F.lit(False),
            "homepage": F.lit(""),
        })
    )


# ---------------------------------------------------------------- the cases


def bench_udf_vs_native(spark: SparkSession, df: DataFrame, report: BenchmarkReport, n_rows: int) -> None:
    """The headline comparison: Python UDF vs native expression, same output.

    The native version is what `cleaning.pipe_join` does; the UDF version is the
    mechanical translation of `.apply(extract_names)`, written the way it normally
    would be rather than as a straw man.
    """
    genre_names = F.col("genres.name")

    native = df.select(
        F.when(F.size(F.filter(genre_names, lambda x: x.isNotNull())) > 0,
               F.array_join(F.filter(genre_names, lambda x: x.isNotNull()), "|"))
        .otherwise(F.lit(None).cast("string")).alias("genres")
    )
    report.add("1. UDF vs native", "native expression", time_action(native), n_rows,
               "array_join + filter, stays in the JVM")

    # In udf_baselines so pandas_udf can read real type hints.
    from tmdb_spark.udf_baselines import join_names_pandas_udf, join_names_python_udf

    report.add("1. UDF vs native", "python UDF",
               time_action(df.select(join_names_python_udf(genre_names).alias("genres"))),
               n_rows, "row-by-row JVM<->Python serialisation")
    report.add("1. UDF vs native", "pandas UDF (Arrow)",
               time_action(df.select(join_names_pandas_udf(genre_names).alias("genres"))),
               n_rows, "vectorised batches, still leaves the JVM")


def bench_shuffle_partitions(spark: SparkSession, df: DataFrame, report: BenchmarkReport,
                             settings: list[int], n_rows: int) -> None:
    """Spark's default 200 shuffle partitions against a tuned value.

    AQE coalesces small post-shuffle partitions automatically, so the gap is narrower
    on Spark 4 than the folklore suggests — measuring it is the point.
    """
    original = spark.conf.get("spark.sql.shuffle.partitions")
    try:
        for partitions in settings:
            spark.conf.set("spark.sql.shuffle.partitions", str(partitions))
            aggregated = (
                df.withColumn("director", F.explode(F.split(F.col("director"), r"\|")))
                .groupBy("director")
                .agg(F.count(F.lit(1)).alias("n"), F.sum("revenue_musd").alias("total"))
            )
            note = "Spark default" if partitions == 200 else "tuned via config"
            report.add("2. shuffle.partitions", f"{partitions} partitions",
                       time_action(aggregated), n_rows, note)
    finally:
        spark.conf.set("spark.sql.shuffle.partitions", original)


def bench_broadcast_join(spark: SparkSession, df: DataFrame, report: BenchmarkReport, n_rows: int) -> None:
    """Broadcast join vs shuffle join against a 15-row dimension.

    Broadcasting ships 15 rows to every executor and joins map-side; the alternative
    shuffles millions of movie rows to co-locate keys.
    """
    dimension = spark.createDataFrame(
        [(g, len(g), f"tier-{i % 3}") for i, g in enumerate(GENRE_POOL)],
        "genre string, name_length int, tier string",
    )
    exploded = df.withColumn("genre", F.explode(F.split(F.col("genres"), r"\|")))

    broadcast_join = exploded.join(F.broadcast(dimension), on="genre", how="inner").groupBy("tier").count()
    report.add("3. join strategy", "broadcast (15-row dim)", time_action(broadcast_join), n_rows,
               "map-side, no shuffle of the large side")

    threshold = spark.conf.get("spark.sql.autoBroadcastJoinThreshold")
    try:
        # -1 forces the shuffle plan Spark would otherwise avoid on its own.
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
        shuffle_join = exploded.join(dimension, on="genre", how="inner").groupBy("tier").count()
        report.add("3. join strategy", "shuffle (broadcast off)", time_action(shuffle_join), n_rows,
                   "autoBroadcastJoinThreshold=-1")
    finally:
        spark.conf.set("spark.sql.autoBroadcastJoinThreshold", threshold)


def bench_parquet_vs_csv(spark: SparkSession, df: DataFrame, report: BenchmarkReport,
                         scratch: Path, n_rows: int) -> None:
    """A selective read from Parquet against the same read from CSV.

    Parquet is columnar with row-group statistics, so it reads only the projected
    columns and skips groups that cannot match. CSV must read and parse every byte.
    """
    parquet_dir, csv_dir = scratch / "bench.parquet", scratch / "bench.csv"
    projected = df.select("id", "title", "revenue_musd", "vote_average", "popularity", "runtime")
    projected.write.mode("overwrite").parquet(str(parquet_dir))
    projected.write.mode("overwrite").option("header", True).csv(str(csv_dir))

    def selective(source: DataFrame) -> DataFrame:
        return (
            source.filter(F.col("revenue_musd") > F.lit(2_000))
            .select("id", "title", "revenue_musd")
            .groupBy().agg(F.count(F.lit(1)).alias("n"), F.sum("revenue_musd").alias("total"))
        )

    parquet_size = sum(f.stat().st_size for f in parquet_dir.rglob("*.parquet"))
    csv_size = sum(f.stat().st_size for f in csv_dir.rglob("*.csv"))

    report.add("4. Parquet vs CSV", "parquet (pushdown)",
               time_action(selective(spark.read.parquet(str(parquet_dir)))), n_rows,
               f"{parquet_size / 1e6:.1f} MB on disk")
    report.add("4. Parquet vs CSV", "csv (full scan+parse)",
               time_action(selective(
                   spark.read.option("header", True).option("inferSchema", True).csv(str(csv_dir))
               )), n_rows,
               f"{csv_size / 1e6:.1f} MB on disk")


def bench_cache(spark: SparkSession, df: DataFrame, report: BenchmarkReport, n_rows: int) -> None:
    """Three aggregations over the same table, with and without caching.

    The analyze stage's pattern, and why it calls `.cache()`.
    """
    def three_aggregations(source: DataFrame) -> list[DataFrame]:
        return [
            source.groupBy("original_language").agg(F.mean("revenue_musd").alias("m")),
            source.groupBy("franchise").agg(F.median("roi").alias("m")),
            source.groupBy(F.year("release_date").alias("y")).agg(F.sum("revenue_musd").alias("m")),
        ]

    start = time.perf_counter()
    for aggregation in three_aggregations(df):
        _noop_write(aggregation)
    report.add("5. cache", "no cache (3x replan)", time.perf_counter() - start, n_rows,
               "upstream plan re-executed per aggregation")

    cached = df.cache()
    try:
        _noop_write(cached.select(F.count(F.lit(1))))   # materialise the cache
        start = time.perf_counter()
        for aggregation in three_aggregations(cached):
            _noop_write(aggregation)
        report.add("5. cache", "cached", time.perf_counter() - start, n_rows,
                   "scanned once, held in memory")
    finally:
        cached.unpersist()


def capture_plans(df: DataFrame, report: BenchmarkReport) -> None:
    """Record physical plans for the ranking strategies kpi.py describes, so the
    claims there ship as evidence rather than assertion."""
    from pyspark.sql.window import Window

    limit_plan = df.orderBy(F.col("revenue_musd").desc()).limit(10)
    window_plan = (
        df.withColumn("r", F.row_number().over(Window.orderBy(F.col("revenue_musd").desc())))
        .filter(F.col("r") <= F.lit(10))
    )
    group_plan = (
        df.withColumn("genre", F.explode(F.split(F.col("genres"), r"\|")))
        .withColumn("r", F.row_number().over(
            Window.partitionBy("genre").orderBy(F.col("vote_average").desc_nulls_last())))
        .filter(F.col("r") == F.lit(1))
    )
    for name, plan in (
        ("global top-N via orderBy().limit()", limit_plan),
        ("global top-N via row_number() window", window_plan),
        ("per-group top-1 via partitioned window", group_plan),
    ):
        report.plans[name] = plan._jdf.queryExecution().executedPlan().toString()


# ---------------------------------------------------------------- stage


def run_benchmark(cfg: Config) -> str:
    """Run every comparison at each configured row count and write the report."""
    out_dir = cfg.paths.benchmarks
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "_scratch"

    # A dedicated session: this stage mutates shuffle.partitions and
    # autoBroadcastJoinThreshold and must not leave them changed for anything else.
    spark = build_session(cfg.spark)
    report = BenchmarkReport()
    try:
        from tmdb_spark.analysis import add_franchise_flag
        from tmdb_spark.kpi import add_financial_metrics

        for n_rows in cfg.benchmark.row_counts:
            log.info("── generating %s synthetic movies ──", f"{n_rows:,}")
            synthetic = generate_synthetic(spark, n_rows, cfg.benchmark.seed)

            # The real transformation, unchanged, over synthetic data.
            cleaned = clean_movies(synthetic, cfg.cleaning)
            report.add("0. full clean pipeline", "clean_movies (native)",
                       time_action(cleaned), n_rows, "brief steps 1-11 end to end")

            analysis_input = add_franchise_flag(add_financial_metrics(cleaned)).cache()
            try:
                _noop_write(analysis_input.select(F.count(F.lit(1))))
                bench_udf_vs_native(spark, synthetic, report, n_rows)
                bench_shuffle_partitions(spark, analysis_input, report,
                                         cfg.benchmark.shuffle_partition_settings, n_rows)
                bench_broadcast_join(spark, analysis_input, report, n_rows)
                bench_parquet_vs_csv(spark, analysis_input, report, scratch, n_rows)
                bench_cache(spark, add_franchise_flag(add_financial_metrics(cleaned)), report, n_rows)
                if n_rows == cfg.benchmark.row_counts[-1]:
                    capture_plans(analysis_input, report)
            finally:
                analysis_input.unpersist()

        write_benchmark_report(report, cfg)
        return f"{len(report.timings)} measurements at {cfg.benchmark.row_counts} rows"
    finally:
        spark.stop()
        import shutil

        shutil.rmtree(scratch, ignore_errors=True)


def write_benchmark_report(report: BenchmarkReport, cfg: Config) -> None:
    """Write benchmark_report.md plus a raw timings CSV."""
    out_dir = cfg.paths.benchmarks
    csv_path = out_dir / "timings.csv"
    with csv_path.open("w") as handle:
        handle.write("case,variant,rows,seconds,note\n")
        for t in report.timings:
            handle.write(f'"{t.case}","{t.variant}",{t.rows},{t.seconds:.4f},"{t.note}"\n')

    by_case: dict[tuple[str, int], list[Timing]] = {}
    for t in report.timings:
        by_case.setdefault((t.case, t.rows), []).append(t)

    lines = [
        "# Performance benchmarks — synthetic scale demonstration",
        "",
        "The project's real dataset is 18 movies, where every plan finishes in",
        "milliseconds and Spark's fixed overheads dominate any measurement. These",
        "numbers come from generated data at the row counts below, using the *same*",
        "transformations the pipeline runs on the real data.",
        "",
        "Method: each timed action is `write.format(\"noop\")` (full plan execution, no",
        "I/O cost), preceded by a discarded warm-up run so JIT compilation is not",
        "counted. Synthetic data is generated with native expressions only — using a",
        "Python UDF to build the test data would contaminate case 1.",
        "",
        f"Spark {cfg.spark.master} · ANSI mode on · AQE on · seed {cfg.benchmark.seed}",
        "",
    ]

    for (case, rows), timings in sorted(by_case.items()):
        lines += [f"## {case}  ({rows:,} rows)", "",
                  "| variant | seconds | vs fastest | note |", "|---|---:|---:|---|"]
        fastest = min(t.seconds for t in timings)
        for t in timings:
            ratio = "—" if t.seconds == fastest else f"{t.seconds / fastest:.2f}x slower"
            lines.append(f"| {t.variant} | {t.seconds:.2f} | {ratio} | {t.note} |")
        lines.append("")

    if report.plans:
        lines += ["## Physical plans", "",
                  "Evidence for the ranking-strategy claims in `src/tmdb_spark/kpi.py`.", ""]
        for name, plan in report.plans.items():
            lines += [f"### {name}", "", "```", plan.strip(), "```", ""]

    (out_dir / "benchmark_report.md").write_text("\n".join(lines))
    log.info("wrote benchmark report -> %s", out_dir / "benchmark_report.md")
