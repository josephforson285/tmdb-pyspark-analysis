"""Unit tests for the cleaning transformations (brief steps 1-11).

Each test feeds one hand-built movie exercising one condition, so a failure names
the transformation that broke rather than "the pipeline".
"""

from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from tmdb_spark.cleaning import (
    DataQualityError,
    check_no_corrupt_records,
    clean_movies,
    directors_expr,
    pipe_join,
    read_clean,
    read_raw,
)
from tmdb_spark.schema import FINAL_COLUMNS


def clean(spark, cfg, write_raw_jsonl, movies):
    """Read hand-built movies through the real read+clean path."""
    path = write_raw_jsonl(movies)
    raw = read_raw(spark, path, cache=False)
    return clean_movies(raw, cfg.cleaning)


def one_row(df) -> dict:
    rows = df.collect()
    assert len(rows) == 1, f"expected exactly 1 row, got {len(rows)}"
    return rows[0].asDict()


# ---------------------------------------------------------------- pipe_join


@pytest.mark.parametrize(
    "values, expected",
    [
        (["Action", "Adventure"], "Action|Adventure"),
        (["Action"], "Action"),
        ([], None),                       # empty list -> NULL, not ""
        (None, None),                     # missing column -> NULL
        (["Action", None, "Drama"], "Action|Drama"),   # nulls dropped
        (["Action", "", "Drama"], "Action|Drama"),     # blanks dropped
        (["", "  "], None),               # nothing left after filtering -> NULL
    ],
)
def test_pipe_join(spark, values, expected):
    df = spark.createDataFrame([(values,)], "names array<string>")
    assert one_row(df.select(pipe_join(F.col("names")).alias("joined")))["joined"] == expected


# ---------------------------------------------------------------- directors


def test_director_extracted_from_crew(spark):
    crew = [{"name": "Kevin Feige", "job": "Producer"}, {"name": "Anthony Russo", "job": "Director"}]
    df = spark.createDataFrame([(crew,)], "crew array<struct<name:string,job:string>>")
    assert one_row(df.select(directors_expr(F.col("crew")).alias("d")))["d"] == "Anthony Russo"


def test_co_directors_all_kept_in_credit_order(spark):
    """Co-directed films must keep every director.

    Keeping only the first splits a duo's track record across two half-rows in any
    per-director aggregate — a real bug found in the Pandas version of this project.
    """
    crew = [
        {"name": "Joe Russo", "job": "Director"},
        {"name": "Kevin Feige", "job": "Producer"},
        {"name": "Anthony Russo", "job": "Director"},
    ]
    df = spark.createDataFrame([(crew,)], "crew array<struct<name:string,job:string>>")
    assert one_row(df.select(directors_expr(F.col("crew")).alias("d")))["d"] == "Joe Russo|Anthony Russo"


def test_no_director_is_null(spark):
    crew = [{"name": "X", "job": "Editor"}]
    df = spark.createDataFrame([(crew,)], "crew array<struct<name:string,job:string>>")
    assert one_row(df.select(directors_expr(F.col("crew")).alias("d")))["d"] is None


def test_null_crew_is_null(spark):
    df = spark.createDataFrame([(None,)], "crew array<struct<name:string,job:string>>")
    assert one_row(df.select(directors_expr(F.col("crew")).alias("d")))["d"] is None


# ---------------------------------------------------------------- pipeline


def test_final_column_contract(spark, cfg, write_raw_jsonl, make_raw_movie):
    df = clean(spark, cfg, write_raw_jsonl, [make_raw_movie()])
    assert df.columns == FINAL_COLUMNS


def test_dropped_columns_are_gone(spark, cfg, write_raw_jsonl, make_raw_movie):
    df = clean(spark, cfg, write_raw_jsonl, [make_raw_movie()])
    for column in ("adult", "imdb_id", "original_title", "video", "homepage", "status", "credits"):
        assert column not in df.columns


def test_money_converted_to_millions(spark, cfg, write_raw_jsonl, make_raw_movie):
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie()]))
    assert row["budget_musd"] == 100.0
    assert row["revenue_musd"] == 250.0


def test_zero_budget_becomes_null(spark, cfg, write_raw_jsonl, make_raw_movie):
    """0 means "TMDB doesn't know", not "free to make"."""
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie(budget=0)]))
    assert row["budget_musd"] is None
    assert row["revenue_musd"] == 250.0     # revenue untouched


@pytest.mark.parametrize("column, raw_field", [("runtime", "runtime")])
def test_zero_runtime_becomes_null(spark, cfg, write_raw_jsonl, column, raw_field, make_raw_movie):
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie(**{raw_field: 0})]))
    assert row[column] is None


def test_zero_votes_invalidates_rating(spark, cfg, write_raw_jsonl, make_raw_movie):
    """A rating averaged over zero votes is noise, not a low score."""
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie(vote_count=0, vote_average=10.0)]))
    assert row["vote_average"] is None
    assert row["vote_count"] == 0


@pytest.mark.parametrize("placeholder", ["No Data", "No overview found.", ""])
def test_placeholder_text_becomes_null(spark, cfg, write_raw_jsonl, placeholder, make_raw_movie):
    row = one_row(clean(spark, cfg, write_raw_jsonl,
                        [make_raw_movie(tagline=placeholder, overview=placeholder)]))
    assert row["tagline"] is None
    assert row["overview"] is None


def test_credits_flattened_into_four_columns(spark, cfg, write_raw_jsonl, make_raw_movie):
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie()]))
    assert row["cast"] == "Actor One|Actor Two"
    assert row["cast_size"] == 2
    assert row["director"] == "Jane Doe"
    assert row["crew_size"] == 1


def test_missing_credits_gives_zero_sizes_not_null(spark, cfg, write_raw_jsonl, make_raw_movie):
    """Absent credits means a size of 0, matching the Pandas implementation."""
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie(credits=None)]))
    assert row["cast_size"] == 0
    assert row["crew_size"] == 0
    assert row["cast"] is None
    assert row["director"] is None


def test_collection_name_extracted_from_struct(spark, cfg, write_raw_jsonl, make_raw_movie):
    movie = make_raw_movie(belongs_to_collection={"id": 86311, "name": "The Avengers Collection"})
    assert one_row(clean(spark, cfg, write_raw_jsonl, [movie]))["belongs_to_collection"] == \
        "The Avengers Collection"


def test_spoken_languages_uses_english_name(spark, cfg, write_raw_jsonl, make_raw_movie):
    """`name` is the native spelling (日本語); english_name is the readable one."""
    movie = make_raw_movie(spoken_languages=[{"english_name": "Japanese", "name": "日本語"}])
    assert one_row(clean(spark, cfg, write_raw_jsonl, [movie]))["spoken_languages"] == "Japanese"


def test_release_date_is_a_date_type(spark, cfg, write_raw_jsonl, make_raw_movie):
    df = clean(spark, cfg, write_raw_jsonl, [make_raw_movie()])
    assert dict(df.dtypes)["release_date"] == "date"


def test_unreleased_movies_dropped(spark, cfg, write_raw_jsonl, make_raw_movie):
    movies = [make_raw_movie(), make_raw_movie(id=2, status="Rumored"),
              make_raw_movie(id=3, status="Post Production")]
    assert [r["id"] for r in clean(spark, cfg, write_raw_jsonl, movies).collect()] == [1]


def test_duplicate_ids_deduplicated(spark, cfg, write_raw_jsonl, make_raw_movie):
    df = clean(spark, cfg, write_raw_jsonl, [make_raw_movie(), make_raw_movie()])
    assert df.count() == 1


def test_null_title_dropped(spark, cfg, write_raw_jsonl, make_raw_movie):
    movies = [make_raw_movie(), make_raw_movie(id=2, title=None)]
    assert [r["id"] for r in clean(spark, cfg, write_raw_jsonl, movies).collect()] == [1]


def test_sparse_row_dropped_by_min_non_null_columns(spark, cfg, write_raw_jsonl, make_raw_movie):
    """Brief step 8: keep only rows with >= 10 non-null columns.

    A no-op on the real 18-movie data (every row is far above the threshold), so it
    is tested against a deliberately sparse row — otherwise the rule would be
    entirely unverified.
    """
    sparse = {
        "id": 99, "title": "Almost Nothing", "status": "Released",
        "tagline": None, "overview": None, "release_date": None, "poster_path": None,
        "budget": None, "revenue": None, "runtime": None,
        "vote_count": None, "vote_average": None, "popularity": None,
        "original_language": None, "genres": None, "spoken_languages": None,
        "belongs_to_collection": None, "production_companies": None,
        "production_countries": None, "credits": None,
    }
    ids = [r["id"] for r in clean(spark, cfg, write_raw_jsonl, [make_raw_movie(), sparse]).collect()]
    assert ids == [1], "the sparse row should have been filtered out"


def test_pipeline_is_null_safe_end_to_end(spark, cfg, write_raw_jsonl, make_raw_movie):
    """Every nullable nested field absent at once must not raise."""
    movie = make_raw_movie(
        genres=None, production_companies=None, production_countries=None,
        spoken_languages=None, belongs_to_collection=None, credits=None,
        tagline=None, overview=None,
    )
    row = one_row(clean(spark, cfg, write_raw_jsonl, [movie]))
    assert row["title"] == "Test Movie"
    assert row["genres"] is None


# ---------------------------------------------------------------- ANSI mode


def test_ansi_mode_is_on(spark):
    """The suite must run under production semantics.

    With ANSI off, a cast that raises in production would silently null here — a
    test environment that hides the failure it exists to catch.
    """
    assert spark.conf.get("spark.sql.ansi.enabled") == "true"


def test_malformed_numeric_becomes_null_not_a_crash(spark, cfg, write_raw_jsonl, make_raw_movie):
    """Schema drift must null one field, not kill the run.

    Under Spark 4's default ANSI mode, `cast('N/A' AS double)` raises
    CAST_INVALID_INPUT. `try_cast` is what turns it into NULL, which is the
    "invalid values -> NaN" behaviour the brief asks for.
    """
    row = one_row(clean(spark, cfg, write_raw_jsonl, [make_raw_movie(popularity="N/A")]))
    assert row["popularity"] is None
    assert row["title"] == "Test Movie"   # the rest of the row survived


# ---------------------------------------------------------------- corrupt input


def test_corrupt_line_raises_with_the_offending_content(spark, cfg, tmp_path):
    """Bad input must be loud. Silently dropping it is the worst option."""
    path = tmp_path / "corrupt.jsonl"
    path.write_text('{"id": 1, "title": "Fine", "status": "Released"}\n{not valid json at all\n')
    raw = read_raw(spark, path)
    try:
        with pytest.raises(DataQualityError, match="unparseable"):
            check_no_corrupt_records(raw)
    finally:
        raw.unpersist()


def test_missing_raw_file_raises_with_an_instruction(spark, tmp_path):
    with pytest.raises(DataQualityError, match="Run the extract stage"):
        read_raw(spark, tmp_path / "does_not_exist.jsonl")


# ---------------------------------------------------------------- stale parquet


def test_missing_clean_file_raises_with_an_instruction(spark, cfg, tmp_path):
    import dataclasses

    bad = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, clean=tmp_path / "nope.parquet"))
    with pytest.raises(DataQualityError, match="pipeline clean"):
        read_clean(spark, bad)


def test_stale_parquet_is_rejected_at_the_boundary(spark, cfg, write_raw_jsonl, make_raw_movie, tmp_path):
    """A Parquet from an older FINAL_COLUMNS must fail here, not deep in an aggregate.

    Parquet self-describes, so its schema is never guessed — but it also cannot say
    whether it matches the version of the code reading it. Without this check, a
    leftover Parquet passes the clean stage's skip-if-exists and then dies with an
    UNRESOLVED_COLUMN stack trace from inside a downstream groupBy.
    """
    import dataclasses

    path = tmp_path / "stale.parquet"
    clean_movies(read_raw(spark, write_raw_jsonl([make_raw_movie()]), cache=False), cfg.cleaning) \
        .drop("popularity").write.mode("overwrite").parquet(str(path))

    stale_cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, clean=path))
    with pytest.raises(DataQualityError, match="column contract"):
        read_clean(spark, stale_cfg)


def test_stale_parquet_error_names_the_fix(spark, cfg, write_raw_jsonl, make_raw_movie, tmp_path):
    """The message must say which column is missing and how to rebuild."""
    import dataclasses

    path = tmp_path / "stale2.parquet"
    clean_movies(read_raw(spark, write_raw_jsonl([make_raw_movie()]), cache=False), cfg.cleaning) \
        .drop("popularity").write.mode("overwrite").parquet(str(path))

    stale_cfg = dataclasses.replace(cfg, paths=dataclasses.replace(cfg.paths, clean=path))
    with pytest.raises(DataQualityError) as excinfo:
        read_clean(spark, stale_cfg)
    message = str(excinfo.value)
    assert "popularity" in message
    assert "--force" in message
