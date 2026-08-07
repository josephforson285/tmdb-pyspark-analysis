"""Stage 3a — rankings and search queries (brief step 3.1-3.2).

## On the brief's instruction to "define a UDF to streamline ranking operations"

In Pandas, "UDF" colloquially means "a helper function", and a helper function is
the right answer — the Pandas version of this project has one `rank_movies()`
covering all ten best/worst questions instead of ten copy-pasted sort blocks.

In Spark, **"UDF" is a specific thing**: `pyspark.sql.functions.udf`, a Python
callable invoked per row through a serialisation boundary, invisible to Catalyst.
Taking the brief literally would put the slowest possible construct at the centre
of a project graded on efficiency.

The faithful translation is a **reusable DataFrame transformation** — a Python
function that composes native Spark expressions and returns a DataFrame. Same
single-definition benefit, none of the cost.

## Why global top-N uses orderBy().limit() and not a window function

Measured on this Spark build (4.0.1), not assumed:

    df.orderBy(desc(m)).limit(5)
      -> TakeOrderedAndProject(limit=5, orderBy=[m DESC NULLS LAST])

`TakeOrderedAndProject` takes the top 5 *within each partition* and merges only
those — no shuffle of the full dataset. It is the optimal plan for a global top-N.

Worth recording what the same check disproved: the folklore is that
`row_number().over(Window.orderBy(...))` with no `partitionBy` drags the entire
dataset into one partition. On Spark 4 it does not — Catalyst's
`LimitPushDownThroughWindow` inserts the same `TakeOrderedAndProject` beneath the
window, so the naive version is also efficient. `orderBy().limit()` is still
preferred here because it states the intent directly instead of relying on an
optimiser rule to rescue it.

Windows are used where they are genuinely irreplaceable — per-*group* ranking, in
`top_n_per_group` below, which no `limit()` can express.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

log = logging.getLogger(__name__)

# The pipe-delimited multi-value columns produced by the cleaning stage.
PIPE_SPLIT = r"\|"


def add_financial_metrics(df: DataFrame) -> DataFrame:
    """Add profit_musd and roi. Derived once so every ranking shares one definition.

    ROI is revenue / budget as the brief defines it: 2.0 means the film earned
    twice its budget.

    `try_divide`, not `/`. Under Spark 4's default ANSI mode a division by zero
    raises DIVIDE_BY_ZERO and fails the job. Cleaning already turned 0 budgets into
    NULL, so this is defence in depth rather than the primary guard — but it is the
    difference between a NULL ROI and a dead pipeline if that step ever regresses.

    A NULL budget yields a NULL ROI, which is the honest answer: without knowing
    the cost there is no return to report.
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

    The optional filters exist because an unfiltered ranking answers the wrong
    question:

      * `min_budget` on ROI rankings — a 1M$ film earning 20M$ has ROI 20 and
        tells you nothing about blockbusters, so it would monopolise the top.
      * `min_votes` on rating rankings — a 10/10 from three voters is not a rating.

    Rows where the ranking metric is NULL are dropped rather than sorted to an end:
    "we don't know this film's ROI" is not a position in an ROI ranking.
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
    """Top `n` rows within each group — the case that genuinely requires a window.

    No combination of `orderBy` and `limit` can express "the best film in each
    genre", because the limit has to apply per partition of the data by group.

    Spark 4 plans this as `WindowGroupLimit(Partial) -> Exchange -> WindowGroupLimit(Final)`:
    it discards non-contenders *before* the shuffle, so only n rows per group per
    input partition cross the network. That is why this stays cheap even when the
    group count is large.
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

    Exact token matching, not substring matching. The Pandas version used
    `.str.contains("Bruce Willis")`, which is right for these queries but wrong in
    general: searching for "Ana" would match both "Ana de Armas" and "Anastasia",
    and a genre search for "Action" would also hit a hypothetical "Live Action".

    `split` + `array_contains` is native, so this costs nothing over `contains`.
    """
    return F.array_contains(F.split(F.col(column), PIPE_SPLIT), value)


@dataclass(frozen=True)
class Search:
    """A named filter+sort query, so the two brief searches are data, not code."""

    name: str
    description: str
    genres: tuple[str, ...] = ()
    cast: tuple[str, ...] = ()
    directors: tuple[str, ...] = ()
    sort_by: str = "vote_average"
    ascending: bool = False


# Brief step 3.2. Declared rather than written twice.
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


# Brief step 3.1 — all ten rankings as a declarative spec. Adding an eleventh KPI
# is one tuple, not another block of near-identical code.
@dataclass(frozen=True)
class Ranking:
    name: str
    label: str
    by: str
    ascending: bool = False
    use_min_budget: bool = False
    use_min_votes: bool = False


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
