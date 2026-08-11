"""Stage 1 — fetch movies from the TMDB API into an immutable raw layer.

Deliberately plain Python, not Spark: 19 HTTP calls are latency-bound, and
`sc.parallelize(ids).map(fetch)` would move retry semantics into executors and ship
the API key to each of them.

Output is JSONL so each record is flushed as it arrives (partial progress is free)
and so Spark can split the file — a multi-line JSON array needs `multiLine=true`,
which makes it one indivisible unit for a single task.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from tmdb_spark.config import ApiConfig, Config

log = logging.getLogger(__name__)


class FatalFetchError(RuntimeError):
    """Retrying is pointless and continuing is wrong — e.g. a bad key (401/403),
    which fails identically for every remaining id."""


class TransientFetchError(RuntimeError):
    """Retries exhausted for this id; others may still succeed. Handled per-movie so
    one bad id cannot discard the successful ones."""


@dataclass
class ExtractResult:
    """What the stage did — persisted as a manifest, not just logged."""

    requested: list[int]
    fetched: list[int] = field(default_factory=list)
    not_found: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    skipped_cached: list[int] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when nothing needs re-running; a 404 is a final answer, not a failure."""
        return not self.failed

    def as_dict(self) -> dict:
        return {
            "extracted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "requested": self.requested,
            "fetched": sorted(self.fetched),
            "not_found": sorted(self.not_found),
            "failed": sorted(self.failed),
            "skipped_cached": sorted(self.skipped_cached),
            "counts": {
                "requested": len(self.requested),
                "fetched": len(self.fetched),
                "not_found": len(self.not_found),
                "failed": len(self.failed),
                "skipped_cached": len(self.skipped_cached),
            },
        }


def build_http_session(api: ApiConfig) -> requests.Session:
    """A Session that retries transient failures with exponential backoff.

    `Retry` ships with requests, so no extra dependency. Note what is *not* in
    status_forcelist: 401, 403 and 404 — retrying those wastes the budget to fail
    anyway.
    """
    retry = Retry(
        total=api.retry.total,
        backoff_factor=api.retry.backoff_factor,
        status_forcelist=api.retry.status_forcelist,
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=api.retry.respect_retry_after_header,
        raise_on_status=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def fetch_movie(movie_id: int, api_key: str, api: ApiConfig, session: requests.Session) -> dict | None:
    """Fetch one movie. Returns None for 404, raises for anything else.

    404 is expected (the brief's id 0 is invalid), 401/403 is fatal, and 429/5xx or
    a network error is transient once the adapter's retries are exhausted.
    """
    url = api.base_url.format(movie_id=movie_id)
    params = {"api_key": api_key, "append_to_response": api.append_to_response}

    try:
        response = session.get(url, params=params, timeout=api.timeout_seconds)
    except requests.RequestException as exc:
        # Covers RetryError (retries exhausted on a forcelist status), ConnectionError
        # and Timeout. All transient by nature: other ids may still work.
        raise TransientFetchError(f"id {movie_id}: {type(exc).__name__}: {exc}") from exc

    if response.status_code == 404:
        return None
    if response.status_code in (401, 403):
        raise FatalFetchError(
            f"id {movie_id}: TMDB returned {response.status_code} — check TMDB_API_KEY. "
            "Aborting; every remaining id would fail identically."
        )
    if response.status_code >= 400:
        raise TransientFetchError(f"id {movie_id}: HTTP {response.status_code}")

    try:
        return response.json()
    except ValueError as exc:
        raise TransientFetchError(f"id {movie_id}: response was not valid JSON") from exc


def _already_fetched(path: Path) -> set[int]:
    """Ids already in the raw JSONL, so a rerun refetches only what is missing.

    A truncated final line counts as not fetched, so a mid-write crash self-heals.
    """
    if not path.is_file():
        return set()
    ids: set[int] = set()
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(int(json.loads(line)["id"]))
            except (ValueError, KeyError, TypeError):
                log.warning("raw file has an unparseable line; it will be re-fetched")
    return ids


def extract(cfg: Config, force: bool = False) -> ExtractResult:
    """Fetch all configured movie ids into the raw JSONL layer.

    Guarantees: whatever succeeded is on disk even if later ids fail; one failing id
    never aborts the others (except a fatal auth error); a rerun refetches only what
    is missing unless `force`.
    """
    raw_path = cfg.paths.raw
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if force and raw_path.exists():
        log.info("--force: discarding existing raw file %s", raw_path)
        raw_path.unlink()

    cached = _already_fetched(raw_path)
    if cached:
        log.info("%d movies already in %s — resuming", len(cached), raw_path.name)

    result = ExtractResult(requested=list(cfg.movie_ids))
    api_key = cfg.api_key   # raises a clear ConfigError here if unset, before any I/O

    with build_http_session(cfg.api) as session, raw_path.open("a") as sink:
        for movie_id in cfg.movie_ids:
            if movie_id in cached:
                result.skipped_cached.append(movie_id)
                log.debug("id %s: already fetched, skipping", movie_id)
                continue

            try:
                movie = fetch_movie(movie_id, api_key, cfg.api, session)
            except TransientFetchError as exc:
                log.warning("%s — recorded as failed, continuing", exc)
                result.failed.append(movie_id)
                continue

            if movie is None:
                log.info("id %s: not found (404) — expected for invalid ids", movie_id)
                result.not_found.append(movie_id)
                continue

            # Flushed per movie, so a crash on the next id costs nothing earned.
            sink.write(json.dumps(movie, ensure_ascii=False) + "\n")
            sink.flush()
            result.fetched.append(movie_id)
            log.info("id %s: %s", movie_id, movie.get("title", "<no title>"))

    cfg.paths.extract_manifest.parent.mkdir(parents=True, exist_ok=True)
    cfg.paths.extract_manifest.write_text(json.dumps(result.as_dict(), indent=2))

    log.info(
        "extract: %d fetched, %d cached, %d not found (404), %d failed -> %s",
        len(result.fetched), len(result.skipped_cached),
        len(result.not_found), len(result.failed), raw_path,
    )
    if result.failed:
        # A warning, not an exception: the good data is on disk and downstream stages
        # can run. Rerunning `extract` retries only these ids.
        log.warning(
            "%d ids failed after %d retries each: %s. Rerun `extract` to retry only these.",
            len(result.failed), cfg.api.retry.total, result.failed,
        )
    return result
