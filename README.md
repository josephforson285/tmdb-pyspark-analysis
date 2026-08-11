# TMDB Movie Data Analysis — PySpark

A reproducible movie analytics pipeline on **PySpark 4.0** which fetches movies from the
[TMDB API](https://developer.themoviedb.org/docs), cleans deeply nested JSON into a
typed table, computes KPIs, and writes every result to disk as a versioned artifact.

One command runs the whole thing:

```bash
python -m tmdb_spark.pipeline all
```

---

## Pipeline

| Stage | Reads | Writes | Spark? |
|---|---|---|---|
| `extract` | TMDB API | `data/raw/movies_raw.jsonl` + `_manifest.json` | no — plain HTTP |
| `clean` | raw JSONL | `data/processed/movies_clean.parquet` (+ CSV mirror) | yes |
| `analyze` | clean Parquet | 22 CSVs in `reports/tables/` | yes |
| `visualize` | clean Parquet | 5 PNGs in `reports/figures/` | yes |

```bash
python -m tmdb_spark.pipeline all              # extract -> clean -> analyze -> visualize
python -m tmdb_spark.pipeline clean --force    # rebuild one stage
python -m tmdb_spark.pipeline analyze visualize
```

Stages are **idempotent**: each skips itself when its output already exists, so
`all` is safe to re-run and `--force` is how you rebuild.

Notebooks in `notebooks/` as a dev diary narrate some aspect of the  work by importing these same functions. 

---

## Setup

Requires **Python 3.10–3.12** and **Java 17 or 21**.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env      # then add your TMDB key and JAVA_HOME
python -m tmdb_spark.pipeline all
```

`pip install -e .` is what puts `tmdb_spark` on `sys.path` properly.


### Configuration

Two files, and the split between them is deliberate:

| File | Holds | Committed? |
|---|---|---|
| `config/config.yaml` | movie ids, paths, retry policy, thresholds, Spark tuning | **yes** — reviewable |
| `.env` | `TMDB_API_KEY`, `JAVA_HOME`, `PYSPARK_PYTHON` | **no** — gitignored |

Nothing is hardcoded in a notebook cell. The 19 movie ids the brief specifies are
**input data**, so they live in `config.yaml`; pointing the pipeline at different
movies never means editing code.

---

## Tests

```bash
pytest                    # 133 tests
```

No network and no API key needed. 

---


## Findings

Written up in [`reports/final_report.md`](reports/final_report.md), with caveats. 

## Layout

```
config/config.yaml            all tunable parameters
src/tmdb_spark/
  config.py     typed YAML loader          schema.py      the data contract
  session.py    every Spark setting        extract.py     resilient API client
  cleaning.py   brief steps 1-11           validate.py    boundary contracts
  kpi.py        rankings + searches        analysis.py    aggregations + EDA
  viz.py        five figures
  io_utils.py   artifact writers           pipeline.py    the entrypoint
tests/          133 tests, incl. fixtures/ + golden/ for the parity test
reports/        tables/ figures/ final_report.md
notebooks/      narrative over the same functions
```
