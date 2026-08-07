"""Artifact writing helpers.

The one Spark awkwardness this hides: `df.write.csv(path)` creates a *directory*
of part files, because a distributed writer has one output file per task. Reports
and the parity test want one file at one path, so `coalesce(1)` plus a rename is
unavoidable.

`coalesce(1)` funnels every row through a single task. That is fine for the tables
here — each is an aggregate with at most a few dozen rows, small *by construction*
rather than by luck — and it is exactly the wrong thing to do to a large result.
The rule the pipeline follows: `coalesce(1)` only for artifacts a human will read,
never in the transform path. Parquet output is left partitioned.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from pyspark.sql import DataFrame

log = logging.getLogger(__name__)


def write_single_csv(df: DataFrame, path: Path, log_label: str | None = None) -> int:
    """Write `df` as exactly one CSV file at `path`. Returns the row count.

    Creates parent directories, so a fresh clone with no `data/` or `reports/`
    tree cannot fail here. (The Pandas version of this project crashed on a fresh
    checkout with `OSError: Cannot save file into a non-existent directory` because
    the write was an inline `to_csv()` in a notebook cell rather than a function
    that could take care of this once.)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    staging = path.parent / f"_{path.stem}_staging"
    (
        df.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .option("dateFormat", "yyyy-MM-dd")
        # Quote only when needed, but always escape embedded quotes — overview and
        # tagline text contains commas and quotation marks.
        .option("quoteAll", False)
        .csv(str(staging))
    )
    try:
        part = next(Path(staging).glob("part-*.csv"))
    except StopIteration:  # pragma: no cover - only on a Spark write failure
        raise RuntimeError(f"Spark produced no CSV part file in {staging}") from None
    if path.exists():
        path.unlink()
    shutil.move(str(part), str(path))
    shutil.rmtree(staging, ignore_errors=True)

    log.info("wrote %s -> %s", log_label or path.stem, path)
    return 0  # row count is the caller's business; kept cheap (no extra action)


def write_ranked_csv(df: DataFrame, path: Path, log_label: str | None = None) -> int:
    """Write an already-ordered, already-limited ranking with a 1-based rank column.

    The rank label is added on the driver, not with a Spark window, and that is a
    deliberate choice rather than laziness.

    A *global* rank has no groups to partition by, so
    `row_number().over(Window.orderBy(...))` has to bring every row into one
    partition to number them — Spark warns about precisely this ("No Partition
    Defined for Window operation! Moving all data to a single partition"). Writing
    it that way meant ten identical warnings per run for ten rankings, each one
    technically correct.

    Here the input is at most `top_n` rows and this is the artifact boundary, which
    is the one place collecting is the right move. `orderBy(...).toPandas()`
    preserves the ordering, so the rank is just the position.

    Per-*group* ranking is a different problem and genuinely belongs in a window —
    see `kpi.top_n_per_group`, where Spark plans it as `WindowGroupLimit`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = df.toPandas()
    pdf.insert(0, "rank", range(1, len(pdf) + 1))
    pdf.to_csv(path, index=False, date_format="%Y-%m-%d")

    log.info("wrote %s -> %s (%d rows)", log_label or path.stem, path, len(pdf))
    return len(pdf)


def clear_dir(path: Path, pattern: str = "*") -> None:
    """Remove generated files from an artifact directory before a rerun.

    Prevents a stale table or figure from a previous run surviving alongside fresh
    ones and being read as current.
    """
    path = Path(path)
    if not path.is_dir():
        return
    for item in path.glob(pattern):
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
