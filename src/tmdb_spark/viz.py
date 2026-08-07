"""Stage 4 — the five figures the brief asks for.

## The Spark/pandas boundary

Matplotlib needs data in the driver's memory, so `toPandas()` is unavoidable here —
and correct. What matters is *where* it sits: **every chart aggregates or projects
in Spark first, and only the already-reduced result crosses to pandas.**

Concretely, none of these functions receive a Spark DataFrame. `run_visualization`
does the Spark work, converts, and hands plain pandas frames to pure plotting
functions — which also makes the plotting unit-testable without a SparkSession.

The failure mode this avoids is `movies.toPandas()` at the top of the stage
followed by pandas groupbys — Spark as an expensive file reader, with a hard
ceiling at driver memory.

## Palette

Two categorical hues, validated (not eyeballed) against the light chart surface:

    lightness band  PASS      chroma floor       PASS
    CVD separation  PASS  ΔE 26.5 protan, 7.6 tritan
    normal vision   PASS  ΔE 29.0        contrast  PASS  >= 3:1

The tritan ΔE of 7.6 sits in the 6-8 floor band, which is only legal **with
secondary encoding**. So identity is never carried by colour alone: the two-series
figure carries a legend, axis tick labels naming each bar, and a printed value on
every bar. Single-series figures need no legend — the title names the series.

These figures render as PNGs embedded in a Markdown report, so they commit to one
light surface deliberately rather than supporting a theme toggle.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

# Must precede the pyplot import: the pipeline runs headless (CI, cron, a plain
# shell), where the default interactive backend has no display to attach to.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

from tmdb_spark.analysis import add_franchise_flag, franchise_vs_standalone  # noqa: E402
from tmdb_spark.cleaning import read_clean  # noqa: E402
from tmdb_spark.config import Config  # noqa: E402
from tmdb_spark.io_utils import clear_dir  # noqa: E402
from tmdb_spark.kpi import PIPE_SPLIT, add_financial_metrics  # noqa: E402

log = logging.getLogger(__name__)

# --- validated palette -------------------------------------------------------
BLUE = "#2a78d6"       # primary series
BLUE_DARK = "#104281"  # emphasis: medians, annotations
GREEN = "#008300"      # second series, only when a second identity exists
INK = "#0b0b0b"        # titles, value labels
MUTED = "#898781"      # axis labels, secondary text
GRID = "#e1e0d9"       # hairline gridlines
BASELINE = "#c3c2b7"   # visible spines, reference lines
SURFACE = "#fcfcfb"    # chart background — the surface the palette was validated against

SERIES_COLORS = {"Franchise": BLUE, "Standalone": GREEN}


def apply_style(ax, title=None, xlabel=None, ylabel=None) -> None:
    """Recessive chrome: the data is the only thing with weight."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)  # grid under the marks, never across them
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=10)


def label_points(ax, pdf: pd.DataFrame, titles, x: str, y: str, dx=6, dy=4) -> None:
    """Direct-label a chosen few points — never every point."""
    for _, row in pdf[pdf["title"].isin(titles)].iterrows():
        ax.annotate(
            row["title"], (row[x], row[y]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=8.5, color=INK,
        )


def save_fig(fig, name: str, figures_dir: Path) -> Path:
    """Write a figure, creating the directory if it does not exist."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    log.info("wrote figure -> %s", path)
    return path


# ---------------------------------------------------------------- the figures
# Each takes pandas, returns a figure. No Spark, so each is testable standalone.


def fig_revenue_vs_budget(pdf: pd.DataFrame):
    """Magnitude against magnitude -> scatter, with a break-even reference."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(pdf["budget_musd"], pdf["revenue_musd"], s=70, color=BLUE, alpha=0.85,
               edgecolors=SURFACE, linewidths=2, zorder=3)  # 2px surface ring on overlap

    limit = pdf["budget_musd"].max() * 1.15
    ax.plot([0, limit], [0, limit], color=BASELINE, linewidth=2, linestyle="--", zorder=2)
    ax.annotate("break-even (revenue = budget)", (limit * 0.55, limit * 0.55),
                fontsize=8.5, color=MUTED, rotation=8, va="bottom")

    label_points(ax, pdf, ["Avatar", "Avengers: Endgame", "Titanic",
                           "Star Wars: The Last Jedi"], "budget_musd", "revenue_musd")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    apply_style(ax, title="Revenue vs. budget — every film in this sample cleared break-even",
                xlabel="Budget (million USD)", ylabel="Revenue (million USD)")
    return fig


def fig_roi_by_genre(pdf: pd.DataFrame):
    """Distribution per category -> dot plot with a median tick.

    A bar of mean ROI per genre would hide that several genres rest on one or two
    films. Showing every point, with n printed per row, makes the sample size
    impossible to miss — which is the honest reading of this data.
    """
    order = pdf.groupby("genre")["roi"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8.5, 6))

    for i, genre in enumerate(order):
        rois = pdf.loc[pdf["genre"] == genre, "roi"]
        ax.scatter(rois, [i] * len(rois), s=55, color=BLUE, alpha=0.55,
                   edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.plot([rois.median()] * 2, [i - 0.28, i + 0.28],
                color=BLUE_DARK, linewidth=2.5, zorder=4)
        ax.text(pdf["roi"].max() * 1.06, i, f"n={len(rois)}",
                fontsize=8, color=MUTED, va="center")

    ax.set_yticks(range(len(order)), order)
    apply_style(ax, title="ROI by genre — dot = one film, dark tick = genre median",
                xlabel="ROI (revenue ÷ budget)")
    ax.grid(axis="y", visible=False)
    return fig


def fig_popularity_vs_rating(pdf: pd.DataFrame, correlation: float):
    """Two measures, one question: do buzz and quality move together?"""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(pdf["vote_average"], pdf["popularity"], s=70, color=BLUE, alpha=0.85,
               edgecolors=SURFACE, linewidths=2, zorder=3)

    label_points(ax, pdf, ["Avengers: Infinity War", "The Avengers", "Avengers: Endgame",
                           "Jurassic World: Fallen Kingdom", "Titanic"],
                 "vote_average", "popularity")
    ax.text(0.98, 0.02, f"correlation r = {correlation:.2f}   (n = {len(pdf)})",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)

    apply_style(ax, title="Popularity vs. rating — buzz and quality are different things",
                xlabel="Vote average (0–10)", ylabel="TMDB popularity (snapshot, unitless)")
    return fig


def fig_yearly_revenue(pdf: pd.DataFrame):
    """Magnitude over time, discrete years -> bars, with n per year."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(pdf["year"], pdf["total_revenue_musd"], color=BLUE, width=0.7, zorder=3)
    for _, row in pdf.iterrows():
        ax.text(row["year"], row["total_revenue_musd"] + 80, f"n={int(row['n_movies'])}",
                ha="center", fontsize=8, color=MUTED)

    ax.set_xticks(pdf["year"], pdf["year"], rotation=45)
    apply_style(ax, title="Box-office revenue per release year (this sample of blockbusters)",
                xlabel="Release year", ylabel="Total revenue (million USD)")
    ax.grid(axis="x", visible=False)
    return fig


def fig_franchise_vs_standalone(pdf: pd.DataFrame):
    """Five metrics on incomparable scales -> small multiples, never a dual axis.

    Mean revenue is in the thousands of millions and mean rating is 0-10. Forcing
    both onto one pair of axes would need a second y-scale, which lets the author
    pick any visual relationship they like. Five panels, each with its own scale
    and its scale stated, is the honest form.

    Two series, so: a legend is present, both are direct-labeled by tick label, and
    every bar carries its value. Identity never rests on colour alone.
    """
    pdf = pdf.set_index("franchise")
    metrics = [
        ("mean_revenue_musd", "Mean revenue (M$)"),
        ("median_roi", "Median ROI"),
        ("mean_budget_musd", "Mean budget (M$)"),
        ("mean_popularity", "Mean popularity"),
        ("mean_rating", "Mean rating"),
    ]
    counts = pdf["num_movies"].to_dict()

    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 3.4))
    for ax, (column, label) in zip(axes, metrics):
        values = pdf[column]
        ax.bar(values.index, values.values,
               color=[SERIES_COLORS[g] for g in values.index], width=0.62, zorder=3)
        for i, value in enumerate(values.values):
            ax.text(i, value * 1.02, f"{value:,.1f}", ha="center", fontsize=8.5, color=INK)
        ax.set_ylim(0, values.max() * 1.20)
        apply_style(ax)
        ax.set_title(label, color=INK, fontsize=9.5, pad=8)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        ax.grid(axis="x", visible=False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=SERIES_COLORS[name])
        for name in pdf.index
    ]
    fig.legend(
        handles, [f"{name} (n={counts[name]})" for name in pdf.index],
        loc="lower center", ncol=2, frameon=False, fontsize=9,
        labelcolor=MUTED, bbox_to_anchor=(0.5, -0.06),
    )
    fig.suptitle("Franchise vs. standalone — each panel has its own scale",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    return fig


# ---------------------------------------------------------------- stage


def run_visualization(spark: SparkSession, cfg: Config) -> list[Path]:
    """Aggregate in Spark, convert the small results, render five figures."""
    figures_dir = cfg.paths.figures
    figures_dir.mkdir(parents=True, exist_ok=True)
    clear_dir(figures_dir, "*.png")

    movies = add_financial_metrics(read_clean(spark, cfg)).cache()
    written: list[Path] = []
    try:
        # --- 1 & 3: per-movie scatters. Only the plotted columns are projected,
        # so the transfer carries 18 x 6 cells, not the full 22-column table
        # (overview and cast are large text fields nobody plots).
        scatter_pdf = movies.select(
            "title", "budget_musd", "revenue_musd", "vote_average", "popularity"
        ).toPandas()

        written.append(save_fig(fig_revenue_vs_budget(
            scatter_pdf.dropna(subset=["budget_musd", "revenue_musd"])
        ), "01_revenue_vs_budget.png", figures_dir))

        # Correlation computed in Spark, not pandas — a single scalar comes back
        # instead of relying on the collected frame.
        correlation = movies.stat.corr("vote_average", "popularity")
        written.append(save_fig(fig_popularity_vs_rating(
            scatter_pdf.dropna(subset=["vote_average", "popularity"]), correlation
        ), "03_popularity_vs_rating.png", figures_dir))

        # --- 2: explode to one row per (movie, genre) in Spark ---------------
        roi_pdf = (
            movies.withColumn("genre", F.explode(F.split(F.col("genres"), PIPE_SPLIT)))
            .filter(F.col("roi").isNotNull())
            .select("genre", "roi")
            .toPandas()
        )
        written.append(save_fig(fig_roi_by_genre(roi_pdf), "02_roi_by_genre.png", figures_dir))

        # --- 4: aggregate to one row per year in Spark, then convert ---------
        yearly_pdf = (
            movies.withColumn("year", F.year("release_date"))
            .groupBy("year")
            .agg(
                F.round(F.sum("revenue_musd"), 2).alias("total_revenue_musd"),
                F.count(F.lit(1)).alias("n_movies"),
            )
            .orderBy("year")
            .toPandas()
        )
        written.append(save_fig(fig_yearly_revenue(yearly_pdf), "04_yearly_revenue.png", figures_dir))

        # --- 5: two rows out of Spark ----------------------------------------
        franchise_pdf = franchise_vs_standalone(movies).toPandas()
        written.append(save_fig(
            fig_franchise_vs_standalone(franchise_pdf),
            "05_franchise_vs_standalone.png", figures_dir,
        ))

        log.info("visualize: wrote %d figures -> %s", len(written), figures_dir)
        return written
    finally:
        movies.unpersist()
