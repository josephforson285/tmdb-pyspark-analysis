# TMDB Movie Data Analysis — PySpark

A reproducible movie analytics pipeline on **PySpark 4.0**: fetches movies from the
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
| `benchmark` | synthetic data | `reports/benchmarks/` | yes |

```bash
python -m tmdb_spark.pipeline all              # extract -> clean -> analyze -> visualize
python -m tmdb_spark.pipeline clean --force    # rebuild one stage
python -m tmdb_spark.pipeline analyze visualize
python -m tmdb_spark.pipeline benchmark        # synthetic scale demo (slow)
```

Stages are **idempotent**: each skips itself when its output already exists, so
`all` is safe to re-run and `--force` is how you rebuild.

Notebooks in `notebooks/` narrate the work by importing these same functions. They
are documentation, not the executor.

---

## Setup

Requires **Python 3.10–3.12** and **Java 17 or 21** (Spark 4.0 does not support
Java 25).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env      # then add your TMDB key and JAVA_HOME
python -m tmdb_spark.pipeline all
```

`pip install -e .` is what puts `tmdb_spark` on `sys.path` properly, so notebooks,
tests and CI all import it the same way — there is no `sys.path.append("..")`
anywhere in this repo.

> **Environment note for this machine.** `pyspark` currently resolves out of
> `ML/MLprojs/lib/python3.12/site-packages` rather than from an isolated venv
> (`sys.prefix` says `mlprojs312`, but the package lives elsewhere). That means
> `pip freeze` will not honestly capture it and a fresh clone may not reproduce.
> It also caused a real failure while building this project: `tests` resolved to an
> unrelated `tests` package on `sys.path`. Creating the dedicated `.venv` above
> fixes both.

### Configuration

Two files, and the split between them is deliberate:

| File | Holds | Committed? |
|---|---|---|
| `config/config.yaml` | movie ids, paths, retry policy, thresholds, Spark tuning | **yes** — reviewable in diffs |
| `.env` | `TMDB_API_KEY`, `JAVA_HOME`, `PYSPARK_PYTHON` | **no** — gitignored |

Nothing is hardcoded in a notebook cell. The 19 movie ids the brief specifies are
**input data**, so they live in `config.yaml`; pointing the pipeline at different
movies never means editing code.

---

## Tests

```bash
pytest                    # 123 tests
pytest -m "not slow"      # skip benchmark-scale tests
```

No network and no API key needed — every test is hermetic. The suite includes a
**parity test** (`tests/test_parity.py`) that runs this Spark pipeline and the
original [Pandas implementation](https://github.com/josephforson285/tmdb-analysis)
over the same committed 43 KB fixture and diffs all 22 columns, row by row. A
rewrite should have to prove it computes the same thing, not just that it runs.

---

## Engineering notes

The decisions worth defending, with the reasoning in the source rather than here.

**No Python UDFs anywhere in the transform path** ([`cleaning.py`](src/tmdb_spark/cleaning.py)).
A UDF is opaque to Catalyst and pays per-row JVM↔Python serialisation. Nested JSON
is Spark's home turf, so `.apply(extract_names)` becomes
`array_join(col('genres.name'), '|')` — one expression, no explode. Measured at
**2.5–3.3× faster** than the UDF version ([benchmarks](reports/benchmarks/benchmark_report.md)).

**ANSI mode stays ON** ([`session.py`](src/tmdb_spark/session.py)). Spark 4 enables
it by default, which makes `cast('N/A' AS double)` raise `CAST_INVALID_INPUT` and
`revenue/0` raise `DIVIDE_BY_ZERO`. The brief asks for invalid values to become
NaN, and the shortcut would be `spark.sql.ansi.enabled=false` — disabling a
safety rail globally to soften three expressions. Instead the code uses `try_cast`
and `try_divide`, which return NULL for exactly those cases and leave everything
else strict.

**The brief says "define a UDF" for ranking** ([`kpi.py`](src/tmdb_spark/kpi.py)).
In Pandas that means a helper function; in Spark it names the one construct to
avoid. Implemented as a reusable DataFrame transformation: `orderBy().limit()`,
which plans as `TakeOrderedAndProject` — top-n per partition, no shuffle. Windows
are used only where they cannot be replaced, for per-*group* ranking, where Spark 4
plans `WindowGroupLimit`. Both plans are captured in the benchmark report as
evidence.

**Explicit `StructType`, never `inferSchema`** ([`schema.py`](src/tmdb_spark/schema.py)).
Inference costs an extra full pass and guesses from whatever it happens to see. A
declared schema is a data contract *and* input validation. It also acts as
projection pushdown: credits carry ~12 fields per person across ~700 people per
movie, and declaring `array<struct<name>>` means the parser never materialises the
rest.

**Extraction is deliberately not Spark** ([`extract.py`](src/tmdb_spark/extract.py)).
`sc.parallelize(ids).map(fetch)` would move retry semantics into executors, ship
the API key to each of them, and let Spark's task retries hammer a rate-limited
API. 19 HTTP calls are latency-bound; there is nothing to distribute. Retry and
backoff come from `urllib3.util.retry.Retry` mounted on the session — no new
dependency — with an explicit error taxonomy: 404 → skip, 401/403 → fail fast,
429/5xx → retry with exponential backoff honouring `Retry-After`.

**Raw output is JSONL, not a JSON array.** Each movie is appended and flushed as it
arrives, so the file is valid after every record and a failure on movie 15 cannot
discard the 14 already fetched. It also matters for Spark: a pretty-printed JSON
array needs `multiLine=true`, which makes the file one indivisible unit a single
task must parse. JSONL is splittable.

**Validation raises, never asserts** ([`validate.py`](src/tmdb_spark/validate.py)).
`python -O` strips `assert` statements, silently turning data validation into a
no-op. Every check runs as one aggregate over a single scan, so ten checks cost one
pass and all violations are reported together.

**Every result is a file** ([`analysis.py`](src/tmdb_spark/analysis.py)). Rankings,
franchise and director tables, and the EDA profile all land in `reports/tables/`.
Numbers quoted in the report are traceable to an artifact that can be diffed and
regenerated.

---

## Performance

Full results: [`reports/benchmarks/benchmark_report.md`](reports/benchmarks/benchmark_report.md).

18 movies cannot demonstrate efficiency — every plan finishes in milliseconds and
Spark's fixed overheads dominate. So the same transformations also run over
generated data at 1M and 3M rows, with `write.format("noop")` as the sink and a
discarded warm-up run per case.

| Comparison | 1M rows | 3M rows |
|---|---|---|
| Python UDF vs native | 3.31× slower | 2.47× slower |
| pandas UDF (Arrow) vs native | 3.68× slower | 2.45× slower |
| Shuffle join vs broadcast join | 1.49× slower | 2.13× slower |
| CSV vs Parquet (selective read) | 1.16× slower | **8.39× slower** |
| No cache vs cached (3 aggregations) | 1.81× slower | 1.80× slower |
| `shuffle.partitions` 200 vs tuned | 1.39× slower | **1.06× *faster*** |

That last row is reported as measured rather than as expected. Tuning shuffle
partitions helped at 1M and very slightly hurt at 3M, because Adaptive Query
Execution already coalesces small post-shuffle partitions on Spark 4 — the
folklore about the 200 default is weaker than it used to be. Keeping it in the
table is the point: the number came from measuring, not from assuming.

---

## Findings

Written up in [`reports/final_report.md`](reports/final_report.md), with caveats.
The short version: these 18 films are hand-picked global mega-hits, so every
conclusion describes *this sample* and none generalises to "movies".

## Layout

```
config/config.yaml            all tunable parameters
src/tmdb_spark/
  config.py     typed YAML loader          schema.py      the data contract
  session.py    every Spark setting        extract.py     resilient API client
  cleaning.py   brief steps 1-11           validate.py    boundary contracts
  kpi.py        rankings + searches        analysis.py    aggregations + EDA
  viz.py        five figures               benchmark.py   scale demonstration
  io_utils.py   artifact writers           pipeline.py    the entrypoint
  udf_baselines.py               UDFs the benchmark measures against (never used in the pipeline)
tests/          123 tests, incl. fixtures/ + golden/ for the parity test
reports/        tables/ figures/ benchmarks/ final_report.md
notebooks/      narrative over the same functions
```
