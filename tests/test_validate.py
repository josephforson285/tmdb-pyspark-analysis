"""Tests for the boundary contract checks.

The point being defended: validation must *raise*. The Pandas version used bare
`assert` statements, which `python -O` strips entirely — turning data validation
into a silent no-op in exactly the environment where you would least notice.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest
from pyspark.sql import functions as F

from tmdb_spark.cleaning import DataQualityError
from tmdb_spark.schema import FINAL_COLUMNS
from tmdb_spark.validate import validate_clean, validate_extraction

# A schema matching FINAL_COLUMNS exactly, so tests can build valid/invalid tables.
VALID_SCHEMA = (
    "id long, title string, tagline string, release_date date, genres string, "
    "belongs_to_collection string, original_language string, budget_musd double, "
    "revenue_musd double, production_companies string, production_countries string, "
    "vote_count int, vote_average double, popularity double, runtime int, "
    "overview string, spoken_languages string, poster_path string, cast string, "
    "cast_size int, director string, crew_size int"
)


def make_row(**overrides):
    import datetime

    row = {
        "id": 1, "title": "Test", "tagline": "T", "release_date": datetime.date(2020, 1, 15),
        "genres": "Action", "belongs_to_collection": None, "original_language": "en",
        "budget_musd": 100.0, "revenue_musd": 250.0, "production_companies": "Studio",
        "production_countries": "USA", "vote_count": 500, "vote_average": 7.5,
        "popularity": 50.0, "runtime": 120, "overview": "O", "spoken_languages": "English",
        "poster_path": "/x.jpg", "cast": "A|B", "cast_size": 2, "director": "D", "crew_size": 1,
    }
    row.update(overrides)
    return tuple(row[column] for column in FINAL_COLUMNS)


def table(spark, *rows):
    return spark.createDataFrame(list(rows), VALID_SCHEMA)


# ---------------------------------------------------------------- passing


def test_valid_table_passes_and_reports_stats(spark):
    stats = validate_clean(table(spark, make_row(), make_row(id=2)))
    assert stats["n_rows"] == 2
    assert stats["n_distinct_ids"] == 2


def test_nulls_are_allowed_where_they_are_meaningful(spark):
    """NULL budget and a 0-vote unrated film are correct outputs, not violations."""
    stats = validate_clean(table(
        spark,
        make_row(budget_musd=None, revenue_musd=None),
        make_row(id=2, vote_count=0, vote_average=None),
    ))
    assert stats["n_rows"] == 2


# ---------------------------------------------------------------- failing


def test_duplicate_ids_rejected(spark):
    with pytest.raises(DataQualityError, match="duplicate movie ids"):
        validate_clean(table(spark, make_row(), make_row()))


def test_null_title_rejected(spark):
    with pytest.raises(DataQualityError, match="NULL title"):
        validate_clean(table(spark, make_row(title=None)))


def test_zero_budget_surviving_cleaning_is_rejected(spark):
    """0 should have become NULL. A 0 here means the cleaning step regressed."""
    with pytest.raises(DataQualityError, match="budget_musd <= 0"):
        validate_clean(table(spark, make_row(budget_musd=0.0)))


def test_rating_with_zero_votes_rejected(spark):
    with pytest.raises(DataQualityError, match="vote_count = 0"):
        validate_clean(table(spark, make_row(vote_count=0, vote_average=8.0)))


def test_empty_string_instead_of_null_rejected(spark):
    """pipe_join must emit NULL, never ''. They mean the same thing to a reader
    and different things to `isNotNull()`."""
    with pytest.raises(DataQualityError, match="genres is ''"):
        validate_clean(table(spark, make_row(genres="")))


def test_future_release_date_rejected(spark):
    import datetime

    future = datetime.date.today() + datetime.timedelta(days=400)
    with pytest.raises(DataQualityError, match="future"):
        validate_clean(table(spark, make_row(release_date=future)))


def test_empty_table_rejected(spark):
    with pytest.raises(DataQualityError, match="empty"):
        validate_clean(spark.createDataFrame([], VALID_SCHEMA))


def test_wrong_column_order_rejected(spark):
    """Column order is part of the brief's contract (step 10)."""
    reordered = table(spark, make_row()).select("title", *[c for c in FINAL_COLUMNS if c != "title"])
    with pytest.raises(DataQualityError, match="column contract"):
        validate_clean(reordered)


def test_missing_column_rejected(spark):
    with pytest.raises(DataQualityError, match="missing="):
        validate_clean(table(spark, make_row()).drop("popularity"))


def test_wrong_dtype_rejected(spark):
    """release_date must be a date, not a string that looks like one."""
    base = table(spark, make_row())
    # F.col, not base["release_date"] — referencing a column through a *second*
    # DataFrame object built from the same schema makes Spark fail attribute
    # resolution (MISSING_ATTRIBUTES) because the two plans have distinct
    # expression ids for identically-named columns.
    stringly = base.withColumn("release_date", F.col("release_date").cast("string")) \
                   .select(*FINAL_COLUMNS)
    with pytest.raises(DataQualityError, match="release_date must be date"):
        validate_clean(stringly)


def test_all_violations_reported_together(spark):
    """One run should surface every problem, not the first one.

    A validator that stops at the first failure makes fixing dirty data an n-run
    process.
    """
    with pytest.raises(DataQualityError) as excinfo:
        validate_clean(table(spark, make_row(title=None, budget_musd=0.0, genres="")))
    message = str(excinfo.value)
    assert "NULL title" in message
    assert "budget_musd <= 0" in message
    assert "genres is ''" in message


# ---------------------------------------------------------------- extraction


def test_zero_fetched_is_an_error():
    with pytest.raises(DataQualityError, match="fetched 0 of"):
        validate_extraction(requested=[1, 2, 3], fetched=0, not_found=0, failed=[1, 2, 3])


def test_partial_extraction_is_a_warning_not_an_error(caplog):
    """Partial data is still useful; the manifest records what is missing."""
    validate_extraction(requested=[1, 2, 3], fetched=2, not_found=0, failed=[3])
    assert "extraction incomplete" in caplog.text


def test_all_404s_with_no_successes_is_still_an_error():
    with pytest.raises(DataQualityError):
        validate_extraction(requested=[0], fetched=0, not_found=1, failed=[])


# ---------------------------------------------------------------- the -O point


def test_validation_survives_python_O():
    """The reason this module raises instead of asserting.

    Run under `python -O`, an `assert`-based validator silently accepts bad data.
    This spawns a real optimised interpreter to prove the check still fires.
    """
    script = textwrap.dedent(
        """
        # What the Pandas version did — vanishes under -O.
        def assert_based(ok):
            assert ok, "bad data"

        # What this project does.
        def raise_based(ok):
            if not ok:
                raise ValueError("bad data")

        assert_fired = raise_fired = False
        try:
            assert_based(False)
        except AssertionError:
            assert_fired = True
        try:
            raise_based(False)
        except ValueError:
            raise_fired = True
        print(f"assert_fired={assert_fired} raise_fired={raise_fired}")
        """
    )
    result = subprocess.run([sys.executable, "-O", "-c", script],
                            capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "assert_fired=False raise_fired=True", (
        "under -O, assert-based validation is a no-op while raise-based still fires"
    )
