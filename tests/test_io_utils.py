"""Tests for the artifact writers — no Spark needed for the staging behaviour."""

from __future__ import annotations

import pytest

from tmdb_spark.io_utils import clear_dir, staged_output


@pytest.fixture
def populated(tmp_path):
    """A reports-style directory with existing artifacts and a .gitkeep."""
    out = tmp_path / "tables"
    out.mkdir()
    (out / "a.csv").write_text("old-a")
    (out / "b.csv").write_text("old-b")
    (out / ".gitkeep").write_text("")
    return out


def test_success_replaces_the_contents(populated):
    with staged_output(populated, "*.csv") as staging:
        (staging / "a.csv").write_text("new-a")
        (staging / "c.csv").write_text("new-c")

    assert (populated / "a.csv").read_text() == "new-a"
    assert (populated / "c.csv").read_text() == "new-c"
    # b.csv was not regenerated, so the swap must have removed it.
    assert not (populated / "b.csv").exists()


def test_failure_leaves_the_previous_artifacts_untouched(populated):
    """The point of the helper.

    Clearing the destination up front and writing into it meant a mid-stage failure
    left the directory with neither the new artifacts nor the old ones — which is
    exactly what happened when `analyze` crashed on a stale Parquet.
    """
    with pytest.raises(RuntimeError, match="boom"):
        with staged_output(populated, "*.csv") as staging:
            (staging / "a.csv").write_text("half-written")
            raise RuntimeError("boom")

    assert (populated / "a.csv").read_text() == "old-a"
    assert (populated / "b.csv").read_text() == "old-b"


@pytest.mark.parametrize("fail", [False, True])
def test_no_staging_directory_is_left_behind(populated, fail):
    staging_path = populated.parent / f"_{populated.name}_staging"
    try:
        with staged_output(populated, "*.csv") as staging:
            (staging / "a.csv").write_text("x")
            if fail:
                raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert not staging_path.exists()


def test_gitkeep_survives_the_swap(populated):
    """The directory tree is committed via .gitkeep; the swap must not delete it."""
    with staged_output(populated, "*.csv") as staging:
        (staging / "a.csv").write_text("new")
    assert (populated / ".gitkeep").exists()


def test_works_on_a_directory_that_does_not_exist_yet(tmp_path):
    target = tmp_path / "nested" / "figures"
    with staged_output(target, "*.png") as staging:
        (staging / "01.png").write_bytes(b"png")
    assert (target / "01.png").read_bytes() == b"png"


def test_clear_dir_respects_the_pattern_and_keeps_gitkeep(populated):
    (populated / "keep.txt").write_text("not a csv")
    clear_dir(populated, "*.csv")
    assert not (populated / "a.csv").exists()
    assert (populated / "keep.txt").exists()
    assert (populated / ".gitkeep").exists()
