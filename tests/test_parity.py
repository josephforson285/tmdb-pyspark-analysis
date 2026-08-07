"""Parity: the Spark pipeline must reproduce the Pandas implementation exactly.

This is the strongest test in the suite, and the reason it exists is worth stating.

This project is a rewrite. The same brief was implemented once in Pandas, and that
implementation was reviewed, tested and its output validated. So the question a
rewrite has to answer is not "does it run?" but **"does it compute the same
thing?"** — and here that can be answered with evidence instead of inspection:
run both implementations over the same raw input and diff every cell.

Both sides are pinned to a committed 43 KB fixture (`tests/fixtures/`), so the test
is hermetic: no API key, no network, no `data/` directory, identical result on any
machine and in CI.

Pinning matters more than it looks. The first version of this test compared against
the Pandas project's *committed* output CSV and reported differences in
`vote_count`, `popularity`, `crew_size`, and the ordering of `genres` and
`director`. None were bugs: that CSV had been generated from an earlier API
snapshot than the raw JSON sitting next to it, and TMDB's vote counts, popularity
scores and crew lists all drift over time. A golden file is only meaningful when
it is pinned to the exact input that produced it — which is why the fixture and the
golden are committed together and regenerated together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tmdb_spark.cleaning import clean_movies, read_raw
from tmdb_spark.schema import FINAL_COLUMNS

# Everything except `id`, which is the key the two frames are aligned on.
NUMERIC_COLUMNS = [
    "budget_musd", "revenue_musd", "vote_count", "vote_average",
    "popularity", "runtime", "cast_size", "crew_size",
]
TEXT_COLUMNS = [
    "title", "tagline", "release_date", "genres", "belongs_to_collection",
    "original_language", "production_companies", "production_countries",
    "overview", "spoken_languages", "poster_path", "cast", "director",
]


@pytest.fixture(scope="module")
def both_implementations(spark, cfg, raw_fixture_path, golden_path):
    """Spark output and the Pandas golden, aligned on id."""
    raw = read_raw(spark, raw_fixture_path, cache=False)
    spark_pdf = clean_movies(raw, cfg.cleaning).toPandas()

    golden_pdf = pd.read_csv(golden_path)
    # The golden is written by pandas with dates as text; normalise both to text so
    # the comparison is about content rather than dtype.
    spark_pdf["release_date"] = pd.to_datetime(spark_pdf["release_date"]).dt.strftime("%Y-%m-%d")
    golden_pdf["release_date"] = pd.to_datetime(golden_pdf["release_date"]).dt.strftime("%Y-%m-%d")

    spark_pdf = spark_pdf.sort_values("id").reset_index(drop=True)
    golden_pdf = golden_pdf.sort_values("id").reset_index(drop=True)
    return spark_pdf, golden_pdf


def test_same_row_count(both_implementations):
    spark_pdf, golden_pdf = both_implementations
    assert len(spark_pdf) == len(golden_pdf) == 18


def test_same_columns_in_the_same_order(both_implementations):
    spark_pdf, golden_pdf = both_implementations
    assert list(spark_pdf.columns) == FINAL_COLUMNS
    assert list(golden_pdf.columns) == FINAL_COLUMNS


def test_same_movie_ids(both_implementations):
    spark_pdf, golden_pdf = both_implementations
    assert set(spark_pdf["id"]) == set(golden_pdf["id"])


@pytest.mark.parametrize("column", NUMERIC_COLUMNS)
def test_numeric_column_matches_pandas(both_implementations, column):
    """Exact within floating-point tolerance, NaN-for-NaN.

    `equal_nan=True` is essential: NULL is a *result* of this pipeline (0 budgets,
    0-vote ratings), so "both are missing here" is agreement, not a gap in coverage.
    """
    spark_pdf, golden_pdf = both_implementations
    spark_values = spark_pdf[column].astype(float).to_numpy()
    golden_values = golden_pdf[column].astype(float).to_numpy()
    assert np.allclose(spark_values, golden_values, rtol=1e-9, atol=1e-9, equal_nan=True), (
        f"{column} differs; worst row: "
        f"{int(np.nanargmax(np.abs(spark_values - golden_values)))}"
    )


@pytest.mark.parametrize("column", TEXT_COLUMNS)
def test_text_column_matches_pandas(both_implementations, column):
    """Byte-identical strings, including the ORDER inside pipe-joined values.

    Order is part of the contract, not an accident: `genres` and `director` preserve
    the API's array order in both implementations, and `director` order is credit
    order for co-directed films.
    """
    spark_pdf, golden_pdf = both_implementations
    spark_values = spark_pdf[column].fillna("<NULL>").astype(str)
    golden_values = golden_pdf[column].fillna("<NULL>").astype(str)
    mismatched = spark_values != golden_values
    assert not mismatched.any(), (
        f"{column}: {int(mismatched.sum())} row(s) differ. First at index "
        f"{int(mismatched.idxmax())}:\n"
        f"  pandas={golden_values[mismatched.idxmax()]!r}\n"
        f"  spark ={spark_values[mismatched.idxmax()]!r}"
    )


def test_co_directors_preserved_in_both(both_implementations):
    """The co-director fix must survive the rewrite.

    The fixture keeps every Director for all four co-directed films precisely so
    this cannot silently regress.
    """
    spark_pdf, golden_pdf = both_implementations
    spark_multi = spark_pdf[spark_pdf["director"].fillna("").str.contains(r"\|")]
    golden_multi = golden_pdf[golden_pdf["director"].fillna("").str.contains(r"\|")]
    assert len(spark_multi) == len(golden_multi) == 4
    assert sorted(spark_multi["director"]) == sorted(golden_multi["director"])
