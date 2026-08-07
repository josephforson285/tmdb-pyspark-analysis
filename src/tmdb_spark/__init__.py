"""TMDB movie analytics pipeline on PySpark.

Stage boundaries and the artifact each one owns:

    extract    TMDB API          -> data/raw/movies_raw.jsonl   (immutable, append-per-movie)
    clean      raw JSONL         -> data/processed/movies_clean.parquet
    analyze    clean parquet     -> reports/tables/*.csv
    visualize  clean parquet     -> reports/figures/*.png
    benchmark  synthetic data    -> reports/benchmarks/*

Run any stage, or all of them, through one entrypoint:

    python -m tmdb_spark.pipeline all

Notebooks import these same functions to narrate the work. They are never the
thing that executes it.
"""

__version__ = "1.0.0"
