"""Stage 1 — fetch movies from the TMDB API into an immutable raw layer.

This stage is deliberately **plain Python, not Spark**.

The tempting "Spark-native" version is `sc.parallelize(movie_ids).map(fetch)`.
It is wrong here, for reasons worth stating because knowing where Spark does not
belong is part of using it well:

  * Retry, backoff and partial-progress semantics would move into executors,
    where you no longer control them — a task retry re-runs the whole partition,
    re-issuing HTTP calls you already paid for.
  * Every executor needs the API key shipped to it, widening the blast radius of
    a secret for no gain.
  * Spark's task retries would hammer a rate-limited API with exactly the traffic
    pattern that triggered the rate limit.
  * 19 HTTP calls are latency-bound, not compute-bound. There is nothing to
    distribute.

So: plain Python fetches and lands the data, then Spark reads the file. The
boundary between "get the bytes" and "process the bytes" is where it belongs.

**Output format is JSONL — one JSON object per line — for two reasons:**

1. *Partial progress is free.* Each movie is appended and flushed as it arrives,
   so the file is valid after every record. The Pandas version of this project
   accumulated everything in a list and wrote one `json.dumps` at the end, which
   made the whole fetch all-or-nothing: a rate limit on movie 15 of 19 discarded
   the 14 already fetched.
2. *JSONL is splittable; a pretty-printed JSON array is not.* Reading a
   multi-line JSON array forces `multiLine=true`, which makes the file one
   indivisible unit that a single task must parse — Spark cannot parallelise it.
   With JSONL, Spark splits the file across tasks by line.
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
    """An error where retrying is pointless and continuing is wrong.

    A bad or revoked API key (401/403) fails identically for every remaining id,
    so the correct response is to stop immediately rather than grind through 19
    guaranteed failures.
    """


class TransientFetchError(RuntimeError):
    """Retries were exhausted for this id, but other ids may still succeed.

    Raised per-movie and handled per-movie: the id is recorded as failed and the
    loop continues, so one bad id can never discard the successful ones.
    """


@dataclass
class ExtractResult:
    """What the stage did — written to disk as a manifest, not just logged."""

    requested: list[int]
    fetched: list[int] = field(default_factory=list)
    not_found: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)
    skipped_cached: list[int] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when nothing needs re-running (404s are a final answer, not a failure)."""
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

    `urllib3.util.retry.Retry` ships with requests, so this costs no new
    dependency — no tenacity, no hand-rolled sleep loop.

    Backoff with `backoff_factor=0.5` sleeps 0.5s, 1s, 2s, 4s, 8s between
    attempts. `respect_retry_after_header` means a 429 carrying `Retry-After`
    waits exactly as long as TMDB asked instead of guessing.

    Note what is NOT in status_forcelist: 401, 403 and 404. Retrying an auth
    failure or a missing resource just wastes the backoff budget to fail anyway.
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

    The error taxonomy is the whole point of this function:

        404          -> None            expected; id 0 in the brief is deliberately invalid
        401 / 403    -> FatalFetchError bad key; every other id will fail the same way
        429 / 5xx    -> retried by the adapter, then TransientFetchError
        timeout/conn -> retried by the adapter, then TransientFetchError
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
    """Ids already present in the raw JSONL, so a rerun resumes instead of refetching.

    Tolerates a truncated final line: if the process died mid-write, that record is
    simply treated as not yet fetched and is re-requested.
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

    Guarantees, in order of how much they matter:

      1. Whatever succeeded is on disk, even if later ids fail. Every record is
         appended and flushed immediately.
      2. One failing id never aborts the others (except a fatal auth error, where
         aborting is correct).
      3. A rerun refetches only what is missing, unless `force`.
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
                # Isolated per-id: record and keep going.
                log.warning("%s — recorded as failed, continuing", exc)
                result.failed.append(movie_id)
                continue

            if movie is None:
                log.info("id %s: not found (404) — expected for invalid ids", movie_id)
                result.not_found.append(movie_id)
                continue

            # Append-and-flush: the file is valid after every single movie, so a
            # crash on the next id costs nothing already earned.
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
        # A warning, not an exception: the good data is on disk and the downstream
        # stages can run. Rerunning `extract` retries only these ids.
        log.warning(
            "%d ids failed after %d retries each: %s. Rerun `extract` to retry only these.",
            len(result.failed), cfg.api.retry.total, result.failed,
        )
    return result
