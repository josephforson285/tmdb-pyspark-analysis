"""Unit tests for the KPI transformations and search queries (brief step 3)."""

from __future__ import annotations

import pytest
from pyspark.sql import functions as F

from tmdb_spark.analysis import (
    add_franchise_flag,
    franchise_vs_standalone,
    top_directors,
    top_franchises,
    value_counts,
)
from tmdb_spark.kpi import (
    RANKINGS,
    SEARCHES,
    Search,
    add_financial_metrics,
    has_token,
    rank_movies,
    run_search,
    top_n_per_group,
)

SCHEMA = (
    "id long, title string, budget_musd double, revenue_musd double, "
    "vote_count int, vote_average double, popularity double, runtime int, "
    "genres string, cast string, director string, belongs_to_collection string"
)

# Four movies covering the edge cases the helpers must survive: a blockbuster, a
# tiny-budget high-ROI film, a flop with a great rating from almost no voters, and
# a film with an unknown budget.
MOVIES = [
    (1, "Blockbuster", 200.0, 1000.0, 5000, 8.0, 90.0, 150,
     "Action|Adventure", "Actor A|Bruce Willis", "Jane Doe", "The Big Collection"),
    (2, "Indie Hit", 5.0, 100.0, 200, 7.5, 20.0, 95,
     "Drama", "Actor B", "Sam Smith", None),
    (3, "Flop", 150.0, 75.0, 8, 9.9, 5.0, 110,
     "Action|Science Fiction", "Bruce Willis", "Jane Doe|Sam Smith", None),
    (4, "No Budget Data", None, 500.0, 1000, 6.0, 40.0, 120,
     "Comedy", "Actor C", "Ann Lee", "The Big Collection"),
]


@pytest.fixture
def movies(spark):
    return add_financial_metrics(spark.createDataFrame(MOVIES, SCHEMA))


def titles(df) -> list[str]:
    return [row["title"] for row in df.collect()]


# ---------------------------------------------------------------- metrics


def test_profit_and_roi(movies):
    rows = {r["title"]: r for r in movies.collect()}
    assert rows["Blockbuster"]["profit_musd"] == 800.0
    assert rows["Indie Hit"]["roi"] == 20.0            # 100 / 5


def test_unknown_budget_gives_unknown_roi(movies):
    """No cost means no return to report — NULL, not 0 and not infinity."""
    rows = {r["title"]: r for r in movies.collect()}
    assert rows["No Budget Data"]["roi"] is None
    assert rows["No Budget Data"]["profit_musd"] is None


def test_try_divide_survives_a_zero_budget(spark):
    """A 0 budget must yield NULL, not kill the job.

    Cleaning turns 0 budgets into NULL, so this should never happen in practice.
    It is tested because under Spark 4's default ANSI mode a plain `/` raises
    DIVIDE_BY_ZERO — if `try_divide` were ever swapped for `/`, this catches it.
    """
    df = spark.createDataFrame([(1, "Zero", 0.0, 100.0)],
                               "id long, title string, budget_musd double, revenue_musd double")
    assert add_financial_metrics(df).collect()[0]["roi"] is None


def test_add_financial_metrics_does_not_mutate_input(movies, spark):
    df = spark.createDataFrame(MOVIES, SCHEMA)
    add_financial_metrics(df)
    assert "roi" not in df.columns


# ---------------------------------------------------------------- ranking


def test_rank_descending_by_default(movies):
    assert titles(rank_movies(movies, "revenue_musd", top_n=2)) == ["Blockbuster", "No Budget Data"]


def test_rank_ascending_for_worst(movies):
    assert titles(rank_movies(movies, "revenue_musd", top_n=1, ascending=True)) == ["Flop"]


def test_top_n_limits_the_result(movies):
    assert rank_movies(movies, "revenue_musd", top_n=2).count() == 2


def test_null_metric_rows_are_dropped_not_sorted(movies):
    """"Unknown ROI" is not a position in an ROI ranking."""
    assert "No Budget Data" not in titles(rank_movies(movies, "roi", top_n=10))


def test_min_budget_guards_roi_rankings(movies):
    """A 5M$ film returning 20x would otherwise monopolise an ROI ranking."""
    assert "Indie Hit" not in titles(rank_movies(movies, "roi", min_budget=10))


def test_min_votes_guards_rating_rankings(movies):
    """9.9 from 8 voters is not a rating."""
    assert "Flop" not in titles(rank_movies(movies, "vote_average", min_votes=10))


def test_ranking_uses_take_ordered_and_project(movies):
    """The plan must be shuffle-free for a global top-N.

    Asserts the optimisation `kpi.rank_movies` claims, rather than trusting it:
    `TakeOrderedAndProject` takes the top n per partition and merges only those.
    """
    plan = rank_movies(movies, "revenue_musd", top_n=2)._jdf.queryExecution() \
        .executedPlan().toString()
    assert "TakeOrderedAndProject" in plan


def test_all_ten_brief_rankings_produce_results(movies, cfg):
    """Every KPI in the brief's step 3.1 must return rows for this data."""
    assert len(RANKINGS) == 10
    for spec in RANKINGS:
        ranked = rank_movies(
            movies, by=spec.by, top_n=cfg.analysis.top_n, ascending=spec.ascending,
            min_budget=cfg.analysis.roi_min_budget_musd if spec.use_min_budget else None,
            min_votes=cfg.analysis.rating_min_votes if spec.use_min_votes else None,
        )
        assert ranked.count() > 0, f"ranking '{spec.name}' returned nothing"


# ---------------------------------------------------------------- per-group


def test_top_n_per_group_picks_the_best_in_each_group(movies):
    exploded = movies.withColumn("genre", F.explode(F.split(F.col("genres"), r"\|")))
    best = {r["genre"]: r["title"] for r in
            top_n_per_group(exploded, "genre", "vote_average", n=1).collect()}
    assert best["Action"] == "Flop"           # 9.9 beats Blockbuster's 8.0
    assert best["Adventure"] == "Blockbuster"  # the only Adventure film
    assert best["Drama"] == "Indie Hit"


def test_per_group_ranking_uses_window_group_limit(movies):
    """Spark 4 must discard non-contenders before the shuffle.

    `WindowGroupLimit` appearing twice (Partial then Final) is what makes per-group
    top-N cheap: only n rows per group per input partition cross the network.
    """
    exploded = movies.withColumn("genre", F.explode(F.split(F.col("genres"), r"\|")))
    plan = top_n_per_group(exploded, "genre", "vote_average", n=1) \
        ._jdf.queryExecution().executedPlan().toString()
    assert "WindowGroupLimit" in plan


# ---------------------------------------------------------------- search


def test_has_token_matches_whole_tokens_only(spark):
    """Exact token matching, not substring.

    The Pandas version used `.str.contains()`, which is right for the brief's two
    queries but wrong in general — "Ana" would match "Anastasia".
    """
    df = spark.createDataFrame([("Action|Science Fiction",), ("Live Action Remake",)],
                               "genres string")
    matches = [r["m"] for r in df.select(has_token("genres", "Action").alias("m")).collect()]
    assert matches == [True, False]


def test_has_token_on_null_is_false_not_an_error(spark):
    df = spark.createDataFrame([(None,)], "genres string")
    assert df.filter(has_token("genres", "Action")).count() == 0


def test_search_combines_genre_cast_and_sort(movies):
    search = Search(
        name="t", description="Action films with Bruce Willis, best rated first",
        genres=("Action",), cast=("Bruce Willis",), sort_by="vote_average", ascending=False,
    )
    assert titles(run_search(movies, search)) == ["Flop", "Blockbuster"]


def test_search_filters_on_co_director(movies):
    """`director` can hold "A|B", so a director search must match either name."""
    search = Search(name="t", description="Sam Smith films, shortest first",
                    directors=("Sam Smith",), sort_by="runtime", ascending=True)
    assert titles(run_search(movies, search)) == ["Indie Hit", "Flop"]


def test_brief_searches_are_both_defined():
    assert len(SEARCHES) == 2
    assert {s.name for s in SEARCHES} == {"scifi_action_bruce_willis", "uma_thurman_tarantino"}


def test_search_with_no_matches_returns_empty_not_an_error(movies):
    """Both of the brief's searches match nothing in the real 18-movie sample.

    That is a fact about the sample, not a failure, and the pipeline must produce an
    empty table rather than raising.
    """
    search = Search(name="t", description="nobody", cast=("Nicolas Cage",))
    assert run_search(movies, search).count() == 0


# ---------------------------------------------------------------- aggregates


def test_franchise_flag_splits_on_collection_membership(movies):
    counts = {r["franchise"]: r["count"] for r in
              value_counts(add_franchise_flag(movies), "franchise").collect()}
    assert counts == {"Franchise": 2, "Standalone": 2}


def test_franchise_comparison_uses_exact_median(movies):
    """Median ROI must be exact, not `percentile_approx`.

    Franchise ROIs here are 5.0 (Blockbuster) and NULL (No Budget Data), so the
    median of the one known value is 5.0. Standalone ROIs are 20.0 and 0.5, whose
    exact median is 10.25 — a value an approximate percentile need not return.
    """
    rows = {r["franchise"]: r for r in franchise_vs_standalone(movies).collect()}
    assert rows["Franchise"]["median_roi"] == 5.0
    assert rows["Standalone"]["median_roi"] == 10.25


def test_top_franchises_aggregates_per_collection(movies):
    rows = franchise = top_franchises(movies).collect()
    assert len(rows) == 1
    assert rows[0]["belongs_to_collection"] == "The Big Collection"
    assert rows[0]["num_movies"] == 2
    assert rows[0]["total_revenue_musd"] == 1500.0    # 1000 + 500


def test_top_directors_credits_each_co_director(movies):
    """Exploding the pipe-joined director column is what makes co-directors count.

    'Flop' is directed by Jane Doe AND Sam Smith, so its 75M$ must appear in both
    of their totals — Jane Doe 1000+75, Sam Smith 100+75.
    """
    rows = {r["director"]: r for r in top_directors(movies).collect()}
    assert rows["Jane Doe"]["num_movies"] == 2
    assert rows["Jane Doe"]["total_revenue_musd"] == 1075.0
    assert rows["Sam Smith"]["num_movies"] == 2
    assert rows["Sam Smith"]["total_revenue_musd"] == 175.0


def test_value_counts_includes_nulls(movies):
    """"How many rows are missing this" is usually the anomaly you opened it to find."""
    counts = {r["belongs_to_collection"]: r["count"] for r in
              value_counts(movies, "belongs_to_collection").collect()}
    assert counts[None] == 2
