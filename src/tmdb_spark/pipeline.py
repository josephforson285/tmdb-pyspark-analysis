"""The orchestrating entrypoint — the thing that runs the pipeline.

    python -m tmdb_spark.pipeline all
    python -m tmdb_spark.pipeline clean --force
    python -m tmdb_spark.pipeline analyze visualize

This module exists because of a specific piece of review feedback on the Pandas
version of this project: *"there is no single orchestrating entrypoint"* and *"a
human effectively acted as the workflow orchestrator."* Its README's run
instructions were "run the notebooks in order (01 -> 04)", which means the
execution plan lived in a human's head — nothing to schedule, nothing to run in
CI, and nothing that fails loudly when a step is skipped.

Design decisions worth naming:

* **Stages are idempotent.** Each checks whether its output already exists and
  skips unless `--force`, so `all` can be re-run safely and a resumed run does not
  redo finished work.
* **Stages declare their dependencies** and fail with an instruction, not a
  traceback, when a prerequisite artifact is missing.
* **Only stages that need Spark start a JVM.** `extract` is plain HTTP; paying
  ~4 seconds of SparkSession startup for it would be silly.
* **The notebooks import these same functions.** They narrate the work; this file
  performs it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from tmdb_spark.analysis import run_analysis
from tmdb_spark.cleaning import (
    DataQualityError,
    check_no_corrupt_records,
    clean_movies,
    read_raw,
    write_clean,
)
from tmdb_spark.config import Config, ConfigError, load_config
from tmdb_spark.extract import FatalFetchError, extract
from tmdb_spark.logging_setup import load_dotenv_if_present, setup_logging, stage_banner
from tmdb_spark.session import spark_session
from tmdb_spark.validate import validate_clean, validate_extraction
from tmdb_spark.viz import run_visualization

log = logging.getLogger("tmdb_spark.pipeline")

STAGES = ("extract", "clean", "analyze", "visualize", "benchmark")


@dataclass
class StageOutcome:
    name: str
    status: str        # "ok" | "skipped" | "failed"
    detail: str = ""


# ---------------------------------------------------------------- stages


def stage_extract(cfg: Config, force: bool) -> StageOutcome:
    """TMDB API -> data/raw/movies_raw.jsonl. No Spark needed."""
    if cfg.paths.raw.exists() and not force:
        return StageOutcome("extract", "skipped", f"{cfg.paths.raw.name} exists (use --force)")
    result = extract(cfg, force=force)
    validate_extraction(
        requested=result.requested,
        fetched=len(result.fetched) + len(result.skipped_cached),
        not_found=len(result.not_found),
        failed=result.failed,
    )
    return StageOutcome(
        "extract", "ok",
        f"{len(result.fetched)} fetched, {len(result.not_found)} not found, "
        f"{len(result.failed)} failed",
    )


def stage_clean(cfg: Config, force: bool) -> StageOutcome:
    """raw JSONL -> validated Parquet + CSV mirror."""
    if cfg.paths.clean.exists() and not force:
        return StageOutcome("clean", "skipped", f"{cfg.paths.clean.name} exists (use --force)")

    with spark_session(cfg.spark) as spark:
        # read_raw returns a cached DataFrame (Spark requires the parse to be
        # persisted before the corrupt-record column can be queried), so this
        # stage owns unpersisting it.
        raw = read_raw(spark, cfg.paths.raw)
        try:
            cleaned = clean_movies(check_no_corrupt_records(raw), cfg.cleaning)
            n_rows = write_clean(cleaned, cfg)
            # Validate what was actually persisted, not the in-memory plan: reading
            # the Parquet back means a write-side problem cannot slip through.
            stats = validate_clean(spark.read.parquet(str(cfg.paths.clean)))
        finally:
            raw.unpersist()
    return StageOutcome("clean", "ok", f"{n_rows} movies, {stats['n_distinct_ids']} distinct ids")


def stage_analyze(cfg: Config, force: bool) -> StageOutcome:
    """clean Parquet -> reports/tables/*.csv"""
    existing = list(cfg.paths.tables.glob("*.csv")) if cfg.paths.tables.is_dir() else []
    if existing and not force:
        return StageOutcome("analyze", "skipped", f"{len(existing)} tables exist (use --force)")

    with spark_session(cfg.spark) as spark:
        written = run_analysis(spark, cfg)
    empty = [name for name, count in written.items() if name.startswith("search_") and count == 0]
    detail = f"{len(list(cfg.paths.tables.glob('*.csv')))} tables"
    if empty:
        detail += f"; {len(empty)} search(es) matched nothing (see final_report.md)"
    return StageOutcome("analyze", "ok", detail)


def stage_visualize(cfg: Config, force: bool) -> StageOutcome:
    """clean Parquet -> reports/figures/*.png"""
    existing = list(cfg.paths.figures.glob("*.png")) if cfg.paths.figures.is_dir() else []
    if existing and not force:
        return StageOutcome("visualize", "skipped", f"{len(existing)} figures exist (use --force)")

    with spark_session(cfg.spark) as spark:
        figures = run_visualization(spark, cfg)
    return StageOutcome("visualize", "ok", f"{len(figures)} figures")


def stage_benchmark(cfg: Config, force: bool) -> StageOutcome:
    """Synthetic scale demonstration -> reports/benchmarks/

    Imported lazily so the four real stages do not pay for the benchmark module.
    """
    from tmdb_spark.benchmark import run_benchmark

    marker = cfg.paths.benchmarks / "benchmark_report.md"
    if marker.exists() and not force:
        return StageOutcome("benchmark", "skipped", "benchmark_report.md exists (use --force)")
    summary = run_benchmark(cfg)
    return StageOutcome("benchmark", "ok", summary)


STAGE_FUNCTIONS = {
    "extract": stage_extract,
    "clean": stage_clean,
    "analyze": stage_analyze,
    "visualize": stage_visualize,
    "benchmark": stage_benchmark,
}

# `all` deliberately excludes benchmark: it generates millions of synthetic rows
# and takes minutes, which is not what someone running the pipeline wants by
# default. Run it explicitly.
DEFAULT_ALL = ("extract", "clean", "analyze", "visualize")


# ---------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tmdb_spark.pipeline",
        description="TMDB movie analytics pipeline (PySpark).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  %(prog)s all                    run extract -> clean -> analyze -> visualize\n"
            "  %(prog)s clean --force          rebuild the cleaned table from raw\n"
            "  %(prog)s analyze visualize      re-run just the reporting stages\n"
            "  %(prog)s benchmark              synthetic scale demonstration (slow)\n"
        ),
    )
    parser.add_argument(
        "stages", nargs="+", choices=[*STAGES, "all"],
        help="stage(s) to run, in order; 'all' means " + " -> ".join(DEFAULT_ALL),
    )
    parser.add_argument(
        "--force", action="store_true",
        help="re-run even when the stage's output already exists",
    )
    parser.add_argument("--config", type=Path, default=None, help="path to config.yaml")
    parser.add_argument("--log-level", default=None, choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def resolve_stages(requested: list[str]) -> list[str]:
    """Expand 'all', de-duplicate, and keep the canonical dependency order."""
    expanded: list[str] = []
    for stage in requested:
        expanded.extend(DEFAULT_ALL if stage == "all" else [stage])
    ordered = [s for s in STAGES if s in expanded]
    return ordered


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    load_dotenv_if_present()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        # Configuration problems are the user's to fix; a traceback adds nothing.
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    setup_logging(args.log_level or cfg.logging.level, cfg.logging.format)
    stages = resolve_stages(args.stages)
    log.info("pipeline: %s  (config=%s)", " -> ".join(stages), cfg.source_path)

    outcomes: list[StageOutcome] = []
    for name in stages:
        stage_banner(log, name)
        try:
            outcomes.append(STAGE_FUNCTIONS[name](cfg, args.force))
        except (ConfigError, DataQualityError, FatalFetchError) as exc:
            # Expected, actionable failure classes: report the message, not a stack.
            log.error("stage '%s' failed: %s", name, exc)
            outcomes.append(StageOutcome(name, "failed", str(exc)))
            break
        except Exception:
            log.exception("stage '%s' failed unexpectedly", name)
            outcomes.append(StageOutcome(name, "failed", "unexpected error (see traceback)"))
            break

    stage_banner(log, "summary")
    for outcome in outcomes:
        log.info("  %-10s %-8s %s", outcome.name, outcome.status, outcome.detail)

    failed = [o for o in outcomes if o.status == "failed"]
    not_run = [s for s in stages if s not in {o.name for o in outcomes}]
    if not_run:
        log.warning("  not run: %s", ", ".join(not_run))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
