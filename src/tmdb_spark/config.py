"""Configuration loading.

One flat YAML file, one loader, typed access. Deliberately not Hydra,
pydantic-settings or per-environment layering — for a pipeline this size that
machinery costs more than it returns.

The split that matters is not the file format, it's *what goes where*:

    config/config.yaml   parameters — committed, diffable, reviewable
    .env                 secrets    — gitignored, never leaves the machine

Every path in the YAML is relative to the repository root and is resolved to an
absolute path here, so a stage behaves the same whether it was launched from the
repo root, from ``notebooks/``, or by pytest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# src/tmdb_spark/config.py -> src/tmdb_spark -> src -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when configuration is missing or malformed.

    A dedicated type so callers can distinguish "you configured this wrong" from
    "the data was bad" — they have very different fixes.
    """


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    """Fetch a key or fail with a message that names the exact YAML path.

    A KeyError reading 'retry' tells you nothing; "config.yaml: missing
    'api.retry.total'" tells you where to type.
    """
    if key not in section:
        raise ConfigError(f"config.yaml: missing '{where}.{key}'")
    return section[key]


@dataclass(frozen=True)
class RetryConfig:
    total: int
    backoff_factor: float
    status_forcelist: list[int]
    respect_retry_after_header: bool


@dataclass(frozen=True)
class ApiConfig:
    base_url: str
    append_to_response: str
    timeout_seconds: int
    retry: RetryConfig


@dataclass(frozen=True)
class Paths:
    raw: Path
    extract_manifest: Path
    clean: Path
    clean_csv: Path
    tables: Path
    figures: Path
    benchmarks: Path


@dataclass(frozen=True)
class CleaningConfig:
    drop_columns: list[str]
    min_non_null_columns: int
    placeholders: list[str]
    keep_status: str


@dataclass(frozen=True)
class AnalysisConfig:
    top_n: int
    roi_min_budget_musd: float
    rating_min_votes: int


@dataclass(frozen=True)
class SparkConfig:
    app_name: str
    master: str
    driver_memory: str
    shuffle_partitions: int
    ansi_enabled: bool
    session_timezone: str
    arrow_enabled: bool
    ui_enabled: bool
    log_level: str


@dataclass(frozen=True)
class BenchmarkConfig:
    row_counts: list[int]
    shuffle_partition_settings: list[int]
    seed: int


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    format: str


@dataclass(frozen=True)
class Config:
    api: ApiConfig
    movie_ids: list[int]
    paths: Paths
    cleaning: CleaningConfig
    analysis: AnalysisConfig
    spark: SparkConfig
    benchmark: BenchmarkConfig
    logging: LoggingConfig
    source_path: Path = field(default=DEFAULT_CONFIG_PATH)

    @property
    def api_key(self) -> str:
        """The TMDB key, from the environment only — never from YAML.

        Read lazily rather than at load time so the cleaning, analysis and
        visualization stages all run without a key present. Only extraction
        needs one, and only extraction should fail without one.
        """
        key = os.environ.get("TMDB_API_KEY", "").strip()
        if not key:
            raise ConfigError(
                "TMDB_API_KEY is not set. Copy .env.example to .env and add your key "
                "(get one free at https://www.themoviedb.org/settings/api)."
            )
        return key


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate config/config.yaml into a typed Config.

    Resolution order: explicit `path` argument, then $TMDB_CONFIG, then the
    default config/config.yaml next to the repo root.
    """
    path = Path(path or os.environ.get("TMDB_CONFIG") or DEFAULT_CONFIG_PATH)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")

    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a YAML mapping at the top level")

    api = _require(raw, "api", "config")
    retry = _require(api, "retry", "api")
    paths = _require(raw, "paths", "config")
    cleaning = _require(raw, "cleaning", "config")
    analysis = _require(raw, "analysis", "config")
    spark = _require(raw, "spark", "config")
    bench = _require(raw, "benchmark", "config")
    log = _require(raw, "logging", "config")

    movie_ids = _require(raw, "movie_ids", "config")
    if not isinstance(movie_ids, list) or not movie_ids:
        raise ConfigError("config.yaml: 'movie_ids' must be a non-empty list")

    return Config(
        api=ApiConfig(
            base_url=_require(api, "base_url", "api"),
            append_to_response=_require(api, "append_to_response", "api"),
            timeout_seconds=_require(api, "timeout_seconds", "api"),
            retry=RetryConfig(
                total=_require(retry, "total", "api.retry"),
                backoff_factor=_require(retry, "backoff_factor", "api.retry"),
                status_forcelist=_require(retry, "status_forcelist", "api.retry"),
                respect_retry_after_header=_require(
                    retry, "respect_retry_after_header", "api.retry"
                ),
            ),
        ),
        movie_ids=list(movie_ids),
        paths=Paths(
            **{
                name: _resolve(_require(paths, name, "paths"))
                for name in (
                    "raw", "extract_manifest", "clean", "clean_csv",
                    "tables", "figures", "benchmarks",
                )
            }
        ),
        cleaning=CleaningConfig(
            drop_columns=_require(cleaning, "drop_columns", "cleaning"),
            min_non_null_columns=_require(cleaning, "min_non_null_columns", "cleaning"),
            placeholders=_require(cleaning, "placeholders", "cleaning"),
            keep_status=_require(cleaning, "keep_status", "cleaning"),
        ),
        analysis=AnalysisConfig(
            top_n=_require(analysis, "top_n", "analysis"),
            roi_min_budget_musd=_require(analysis, "roi_min_budget_musd", "analysis"),
            rating_min_votes=_require(analysis, "rating_min_votes", "analysis"),
        ),
        spark=SparkConfig(
            app_name=_require(spark, "app_name", "spark"),
            master=_require(spark, "master", "spark"),
            driver_memory=_require(spark, "driver_memory", "spark"),
            shuffle_partitions=_require(spark, "shuffle_partitions", "spark"),
            ansi_enabled=_require(spark, "ansi_enabled", "spark"),
            session_timezone=_require(spark, "session_timezone", "spark"),
            arrow_enabled=_require(spark, "arrow_enabled", "spark"),
            ui_enabled=_require(spark, "ui_enabled", "spark"),
            log_level=_require(spark, "log_level", "spark"),
        ),
        benchmark=BenchmarkConfig(
            row_counts=_require(bench, "row_counts", "benchmark"),
            shuffle_partition_settings=_require(
                bench, "shuffle_partition_settings", "benchmark"
            ),
            seed=_require(bench, "seed", "benchmark"),
        ),
        logging=LoggingConfig(
            level=_require(log, "level", "logging"),
            format=_require(log, "format", "logging"),
        ),
        source_path=path,
    )


def _resolve(relative: str) -> Path:
    """Make a repo-relative config path absolute."""
    return (REPO_ROOT / relative).resolve()
