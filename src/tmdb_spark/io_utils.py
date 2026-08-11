"""Artifact writing helpers.

`df.write.csv()` produces a directory of part files, so a single file at a single
path needs `coalesce(1)` and a rename. That is only acceptable because these
artifacts are aggregates, small by construction — never in the transform path.
"""

from __future__ import annotations

import logging
import shutil
from contextlib import contextmanager
from pathlib import Path

from pyspark.sql import DataFrame

log = logging.getLogger(__name__)


def write_single_csv(df: DataFrame, path: Path, log_label: str | None = None) -> int:
    """Write `df` as exactly one CSV file at `path`, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    staging = path.parent / f"_{path.stem}_staging"
    (
        df.coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .option("dateFormat", "yyyy-MM-dd")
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
    return 0


def write_ranked_csv(df: DataFrame, path: Path, log_label: str | None = None) -> int:
    """Write an already-ordered, already-limited ranking with a 1-based rank column.

    The rank is added on the driver rather than with a window: a global rank has no
    groups to partition by, so Spark would move every row to one partition and warn
    about it, once per ranking. The input is at most `top_n` rows and this is the
    artifact boundary, so collecting is right here. Per-group ranking does belong in
    a window — see `kpi.top_n_per_group`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pdf = df.toPandas()
    pdf.insert(0, "rank", range(1, len(pdf) + 1))
    pdf.to_csv(path, index=False, date_format="%Y-%m-%d")

    log.info("wrote %s -> %s (%d rows)", log_label or path.stem, path, len(pdf))
    return len(pdf)


def clear_dir(path: Path, pattern: str = "*") -> None:
    """Remove generated files before a rerun, so stale ones can't read as current."""
    path = Path(path)
    if not path.is_dir():
        return
    for item in path.glob(pattern):
        if item.is_file() and item.name != ".gitkeep":
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


@contextmanager
def staged_output(final_dir: Path, pattern: str):
    """Yield a staging directory whose contents replace `final_dir` only on success.

    Clearing the destination first and writing into it means any failure part-way
    leaves the stage with neither the new artifacts nor the old ones. Building
    everything aside and swapping at the end makes a failed run a no-op instead of
    destructive.
    """
    final_dir = Path(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    staging = final_dir.parent / f"_{final_dir.name}_staging"

    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        log.warning("stage failed — %s left untouched", final_dir)
        raise

    clear_dir(final_dir, pattern)
    for item in sorted(staging.iterdir()):
        shutil.move(str(item), str(final_dir / item.name))
    shutil.rmtree(staging, ignore_errors=True)
