"""Tests for the extraction stage's resilience.

The Pandas version of this project was reviewed with three findings against this
stage: no retry/backoff, an unguarded `raise_for_status()` that would abort the
whole 19-id loop, and no partial progress persisted before a failure. These tests
exist so none of the three can come back.

No network and no Spark: HTTP responses are faked, so the tests are fast,
deterministic, and assert on *behaviour* (what is on disk, what was retried) rather
than on reaching a live API.
"""

from __future__ import annotations

import dataclasses
import json

import pytest
import requests

from tmdb_spark.config import ConfigError
from tmdb_spark.extract import (
    FatalFetchError,
    TransientFetchError,
    _already_fetched,
    build_http_session,
    extract,
    fetch_movie,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self):
        if self._payload is _INVALID:
            raise ValueError("not json")
        return self._payload


_INVALID = object()


class FakeSession:
    """Returns queued responses (or raises queued exceptions) in order.

    `__enter__`/`__exit__` are defined on the class, not patched onto instances:
    the `with` statement looks dunder methods up on the type, so instance
    attributes are ignored.
    """

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        outcome = self.outcomes.pop(0) if self.outcomes else FakeResponse(200, {"id": 1})
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def api(cfg):
    return cfg.api


# ---------------------------------------------------------------- retry config


def test_retry_is_mounted_on_the_session(api):
    session = build_http_session(api)
    retry = session.get_adapter("https://api.themoviedb.org").max_retries
    assert retry.total == api.retry.total
    assert retry.backoff_factor == api.retry.backoff_factor


def test_transient_statuses_are_retried(api):
    """429 and 5xx are worth retrying — they are temporary by definition."""
    retry = build_http_session(api).get_adapter("https://api.themoviedb.org").max_retries
    for status in (429, 500, 502, 503, 504):
        assert status in retry.status_forcelist


def test_auth_and_missing_are_not_retried(api):
    """Retrying a bad key or a missing movie burns the backoff budget to fail anyway."""
    retry = build_http_session(api).get_adapter("https://api.themoviedb.org").max_retries
    for status in (401, 403, 404):
        assert status not in retry.status_forcelist


def test_retry_after_header_is_respected(api):
    """A 429 carrying Retry-After should wait exactly that long, not guess."""
    retry = build_http_session(api).get_adapter("https://api.themoviedb.org").max_retries
    assert retry.respect_retry_after_header is True


# ---------------------------------------------------------------- fetch_movie


def test_404_returns_none_because_it_is_expected(api):
    """Movie id 0 in the brief is deliberately invalid — a 404 is the answer."""
    assert fetch_movie(0, "key", api, FakeSession(FakeResponse(404))) is None


def test_successful_fetch_returns_the_payload(api):
    payload = {"id": 299534, "title": "Avengers: Endgame"}
    assert fetch_movie(299534, "key", api, FakeSession(FakeResponse(200, payload))) == payload


def test_request_includes_credits_and_a_timeout(api):
    session = FakeSession(FakeResponse(200, {"id": 1}))
    fetch_movie(1, "secret", api, session)
    call = session.calls[0]
    assert call["params"]["append_to_response"] == "credits"
    assert call["params"]["api_key"] == "secret"
    # A request with no timeout can hang forever and stall the whole stage.
    assert call["timeout"] == api.timeout_seconds


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failure_is_fatal(api, status):
    """A bad key fails identically for every remaining id, so stop rather than grind."""
    with pytest.raises(FatalFetchError, match="TMDB_API_KEY"):
        fetch_movie(1, "bad-key", api, FakeSession(FakeResponse(status)))


@pytest.mark.parametrize(
    "exception",
    [
        requests.exceptions.RetryError("too many 429s"),   # retries exhausted
        requests.exceptions.ConnectionError("network down"),
        requests.exceptions.Timeout("read timed out"),
    ],
)
def test_network_failures_are_transient(api, exception):
    with pytest.raises(TransientFetchError):
        fetch_movie(1, "key", api, FakeSession(exception))


def test_unparseable_body_is_transient(api):
    with pytest.raises(TransientFetchError, match="not valid JSON"):
        fetch_movie(1, "key", api, FakeSession(FakeResponse(200, _INVALID)))


def test_server_error_that_escapes_the_adapter_is_transient(api):
    with pytest.raises(TransientFetchError, match="HTTP 500"):
        fetch_movie(1, "key", api, FakeSession(FakeResponse(500)))


# ---------------------------------------------------------------- extract()


@pytest.fixture
def tmp_cfg(cfg, tmp_path, monkeypatch):
    """A Config writing into tmp_path, with a key present."""
    monkeypatch.setenv("TMDB_API_KEY", "test-key")
    paths = dataclasses.replace(
        cfg.paths,
        raw=tmp_path / "raw.jsonl",
        extract_manifest=tmp_path / "manifest.json",
    )
    return dataclasses.replace(cfg, paths=paths, movie_ids=[1, 2, 3, 4])


def install_session(monkeypatch, *outcomes):
    """Replace build_http_session so extract() uses our fake."""
    session = FakeSession(*outcomes)
    monkeypatch.setattr("tmdb_spark.extract.build_http_session", lambda api: session)
    return session


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_one_failing_id_does_not_discard_the_others(tmp_cfg, monkeypatch):
    """The review finding, directly: a failure mid-loop must not lose earned data.

    Movie 3 fails after its retries are exhausted. Movies 1, 2 and 4 must still be
    fetched and — critically — still be on disk.
    """
    install_session(
        monkeypatch,
        FakeResponse(200, {"id": 1, "title": "One"}),
        FakeResponse(200, {"id": 2, "title": "Two"}),
        requests.exceptions.RetryError("429 forever"),
        FakeResponse(200, {"id": 4, "title": "Four"}),
    )
    result = extract(tmp_cfg)

    assert result.fetched == [1, 2, 4]
    assert result.failed == [3]
    assert result.complete is False
    assert [m["id"] for m in read_jsonl(tmp_cfg.paths.raw)] == [1, 2, 4]


def test_records_are_flushed_as_they_arrive(tmp_cfg, monkeypatch):
    """Partial progress must be real, not buffered until the end.

    The last id raises a non-transient error, so `extract` propagates and never
    reaches any end-of-run write. The first two movies must already be on disk.
    """
    install_session(
        monkeypatch,
        FakeResponse(200, {"id": 1, "title": "One"}),
        FakeResponse(200, {"id": 2, "title": "Two"}),
        FakeResponse(401),                     # fatal: aborts the stage
    )
    with pytest.raises(FatalFetchError):
        extract(tmp_cfg)

    assert [m["id"] for m in read_jsonl(tmp_cfg.paths.raw)] == [1, 2]


def test_404s_are_recorded_separately_from_failures(tmp_cfg, monkeypatch):
    install_session(
        monkeypatch,
        FakeResponse(404),
        FakeResponse(200, {"id": 2, "title": "Two"}),
        FakeResponse(404),
        FakeResponse(200, {"id": 4, "title": "Four"}),
    )
    result = extract(tmp_cfg)
    assert result.not_found == [1, 3]
    assert result.failed == []
    # 404s are a final answer, so the run is complete despite them.
    assert result.complete is True


def test_rerun_resumes_and_refetches_only_what_is_missing(tmp_cfg, monkeypatch):
    """A second run must not re-pay for movies already on disk."""
    install_session(
        monkeypatch,
        FakeResponse(200, {"id": 1, "title": "One"}),
        FakeResponse(200, {"id": 2, "title": "Two"}),
        requests.exceptions.RetryError("boom"),
        requests.exceptions.RetryError("boom"),
    )
    first = extract(tmp_cfg)
    assert first.fetched == [1, 2] and first.failed == [3, 4]

    session = install_session(
        monkeypatch,
        FakeResponse(200, {"id": 3, "title": "Three"}),
        FakeResponse(200, {"id": 4, "title": "Four"}),
    )
    second = extract(tmp_cfg)

    assert second.skipped_cached == [1, 2]
    assert second.fetched == [3, 4]
    assert len(session.calls) == 2, "only the two missing ids should have been requested"
    assert [m["id"] for m in read_jsonl(tmp_cfg.paths.raw)] == [1, 2, 3, 4]


def test_force_discards_and_refetches_everything(tmp_cfg, monkeypatch):
    install_session(monkeypatch, *[FakeResponse(200, {"id": i, "title": str(i)}) for i in (1, 2, 3, 4)])
    extract(tmp_cfg)

    session = install_session(
        monkeypatch, *[FakeResponse(200, {"id": i, "title": str(i)}) for i in (1, 2, 3, 4)]
    )
    result = extract(tmp_cfg, force=True)
    assert result.skipped_cached == []
    assert len(session.calls) == 4


def test_manifest_records_what_happened(tmp_cfg, monkeypatch):
    """The stage's outcome is an artifact, not just a log line."""
    install_session(
        monkeypatch,
        FakeResponse(404),
        FakeResponse(200, {"id": 2, "title": "Two"}),
        requests.exceptions.RetryError("boom"),
        FakeResponse(200, {"id": 4, "title": "Four"}),
    )
    extract(tmp_cfg)

    manifest = json.loads(tmp_cfg.paths.extract_manifest.read_text())
    assert manifest["counts"] == {
        "requested": 4, "fetched": 2, "not_found": 1, "failed": 1, "skipped_cached": 0,
    }
    assert manifest["failed"] == [3]
    assert "extracted_at" in manifest


def test_truncated_final_line_is_refetched(tmp_cfg):
    """A crash mid-write must not make a half-record look fetched."""
    tmp_cfg.paths.raw.parent.mkdir(parents=True, exist_ok=True)
    tmp_cfg.paths.raw.write_text('{"id": 1, "title": "One"}\n{"id": 2, "tit\n')
    assert _already_fetched(tmp_cfg.paths.raw) == {1}


def test_missing_api_key_fails_before_any_request(cfg, tmp_path, monkeypatch):
    """Fail on configuration before doing I/O, with an actionable message."""
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    paths = dataclasses.replace(cfg.paths, raw=tmp_path / "raw.jsonl",
                                extract_manifest=tmp_path / "m.json")
    with pytest.raises(ConfigError, match="TMDB_API_KEY"):
        extract(dataclasses.replace(cfg, paths=paths, movie_ids=[1]))
    assert not (tmp_path / "raw.jsonl").exists() or (tmp_path / "raw.jsonl").read_text() == ""
