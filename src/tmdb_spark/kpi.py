"""Stage 3a — rankings and search queries (brief steps 3.1-3.2).

The brief says "define a UDF to streamline ranking operations". In Pandas that
means a helper function; in Spark `udf` names the one construct to avoid, so this
is a reusable DataFrame transformation instead.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

log = logging.getLogger(__name__)

PIPE_SPLIT = r"\|"


def add_financial_metrics(df: DataFrame) -> DataFrame:
    """Add profit_musd and roi, so every ranking shares one definition.

    ROI is revenue / budget per the brief: 2.0 means it earned twice its budget.
    `try_divide` because a plain `/` raises DIVIDE_BY_ZERO under ANSI mode. A NULL
    budget gives a NULL ROI — without the cost there is no return to report.
    """
    return df.withColumns({
        "profit_musd": F.col("revenue_musd") - F.col("budget_musd"),
        "roi": F.try_divide(F.col("revenue_musd"), F.col("budget_musd")),
    })


def rank_movies(
    df: DataFrame,
    by: str,
    top_n: int = 10,
    ascending: bool = False,
    min_budget: float | None = None,
    min_votes: int | None = None,
) -> DataFrame:
    """Rank movies by any metric — the single transformation behind all ten KPIs.

    The filters stop an unfiltered ranking answering the wrong question: a 1M$ film
    returning 20x would monopolise ROI, and a 10/10 from three voters is not a
    rating. NULL metrics are dropped rather than sorted to an end.

    `orderBy().limit()` plans as TakeOrderedAndProject — top-n per partition, no
    shuffle of the full dataset.
    """
    ranked = df
    if min_budget is not None:
        ranked = ranked.filter(F.col("budget_musd") >= F.lit(min_budget))
    if min_votes is not None:
        ranked = ranked.filter(F.col("vote_count") >= F.lit(min_votes))

    metric = F.col(by)
    order = metric.asc() if ascending else metric.desc()
    return ranked.filter(metric.isNotNull()).orderBy(order).limit(top_n)


def top_n_per_group(df: DataFrame, group_col: str, by: str, n: int = 1) -> DataFrame:
    """Top `n` rows within each group — the case that genuinely needs a window.

    No orderBy/limit combination expresses "the best film in each genre". Spark 4
    plans this as WindowGroupLimit Partial -> Exchange -> Final, discarding
    non-contenders before the shuffle.
    """
    window = Window.partitionBy(group_col).orderBy(F.col(by).desc_nulls_last())
    return (
        df.filter(F.col(by).isNotNull())
        .withColumn("_rank", F.row_number().over(window))
        .filter(F.col("_rank") <= F.lit(n))
        .drop("_rank")
    )


def has_token(column: str, value: str) -> Column:
    """True when `value` is one of the pipe-separated tokens in `column`.

    Whole-token, not substring: `.str.contains("Ana")` would also match "Anastasia".
    """
    return F.array_contains(F.split(F.col(column), PIPE_SPLIT), value)


@dataclass(frozen=True)
class Search:
    """A named filter+sort query, so the brief's searches are data, not code."""

    name: str
    description: str
    genres: tuple[str, ...] = ()
    cast: tuple[str, ...] = ()
    directors: tuple[str, ...] = ()
    sort_by: str = "vote_average"
    ascending: bool = False


# Brief step 3.2.
SEARCHES = (
    Search(
        name="scifi_action_bruce_willis",
        description="Best-rated Science Fiction Action movies starring Bruce Willis",
        genres=("Science Fiction", "Action"),
        cast=("Bruce Willis",),
        sort_by="vote_average",
        ascending=False,
    ),
    Search(
        name="uma_thurman_tarantino",
        description="Movies starring Uma Thurman directed by Quentin Tarantino, shortest first",
        cast=("Uma Thurman",),
        directors=("Quentin Tarantino",),
        sort_by="runtime",
        ascending=True,
    ),
)


def run_search(df: DataFrame, search: Search) -> DataFrame:
    """Apply a Search as a native filter chain."""
    result = df
    for genre in search.genres:
        result = result.filter(has_token("genres", genre))
    for actor in search.cast:
        result = result.filter(has_token("cast", actor))
    for director in search.directors:
        result = result.filter(has_token("director", director))

    order = F.col(search.sort_by)
    return result.orderBy(order.asc_nulls_last() if search.ascending else order.desc_nulls_last())


@dataclass(frozen=True)
class Ranking:
    name: str
    label: str
    by: str
    ascending: bool = False
    use_min_budget: bool = False
    use_min_votes: bool = False


# Brief step 3.1 — all ten rankings as data, so an eleventh is one tuple.
RANKINGS = (
    Ranking("highest_revenue", "Highest revenue", "revenue_musd"),
    Ranking("highest_budget", "Highest budget", "budget_musd"),
    Ranking("highest_profit", "Highest profit", "profit_musd"),
    Ranking("lowest_profit", "Lowest profit", "profit_musd", ascending=True),
    Ranking("highest_roi", "Highest ROI (budget >= threshold)", "roi", use_min_budget=True),
    Ranking("lowest_roi", "Lowest ROI (budget >= threshold)", "roi", ascending=True, use_min_budget=True),
    Ranking("most_voted", "Most voted", "vote_count"),
    Ranking("highest_rated", "Highest rated (votes >= threshold)", "vote_average", use_min_votes=True),
    Ranking("lowest_rated", "Lowest rated (votes >= threshold)", "vote_average", ascending=True, use_min_votes=True),
    Ranking("most_popular", "Most popular", "popularity"),
)
