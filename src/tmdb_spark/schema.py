"""The TMDB response schema, declared explicitly — the project's data contract.

Why not `spark.read.json(...)` with inferred schema:

1. **Cost.** Inference reads the entire input once just to guess types, then reads
   it again to load. Two passes over the data for information we already know.
2. **Correctness.** Inference guesses from what it happens to see. If every
   `runtime` in a batch is null it infers `string`; if `budget` overflows an int
   it silently widens. The schema then changes shape between runs depending on the
   data, which is the opposite of a contract.
3. **Validation.** A declared schema *is* input validation. The Pandas version of
   this project validated its output thoroughly and its input not at all — a
   renamed TMDB field would have surfaced as a bare KeyError from deep inside a
   transform. Here it surfaces as a null in a named column, or a captured corrupt
   record, at the read boundary.

Why this schema declares only *some* fields:

   Spark drops undeclared JSON fields at parse time. The credits payload carries
   ~12 fields per cast member and ~11 per crew member across ~700 people per
   movie, and this pipeline needs exactly two of them (`name`, and `job` for
   crew). Declaring the narrow struct means the parser never materialises the
   rest — projection pushdown applied at the source, which is the cheapest kind.

   The five columns the brief tells us to drop ARE declared, so that dropping
   them is a visible, testable step rather than an omission.
"""

from __future__ import annotations

from pyspark.sql.types import (
    ArrayType,
    BooleanType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# Malformed JSON lines land here instead of killing the job or vanishing silently.
# The clean stage asserts this column is empty and prints the offending records,
# so bad input is loud but recoverable.
CORRUPT_RECORD_COLUMN = "_corrupt_record"


def _named_struct(*fields: str) -> StructType:
    """A struct of plain string fields — the shape most TMDB sub-objects reduce to."""
    return StructType([StructField(f, StringType(), True) for f in fields])


# `belongs_to_collection` is a single object (or null), not an array.
COLLECTION = StructType([
    StructField("id", LongType(), True),
    StructField("name", StringType(), True),
])

# Only `name` is used; the ~10 other fields per person are intentionally undeclared.
CAST_MEMBER = _named_struct("name")
CREW_MEMBER = _named_struct("name", "job")

CREDITS = StructType([
    StructField("cast", ArrayType(CAST_MEMBER), True),
    StructField("crew", ArrayType(CREW_MEMBER), True),
])

MOVIE_SCHEMA = StructType([
    # --- identity ---
    StructField("id", LongType(), True),
    StructField("title", StringType(), True),
    StructField("tagline", StringType(), True),
    StructField("overview", StringType(), True),
    StructField("release_date", StringType(), True),   # parsed to DateType in cleaning
    StructField("status", StringType(), True),
    StructField("poster_path", StringType(), True),

    # --- money (TMDB sends whole USD as JSON integers; revenue exceeds 2^31) ---
    StructField("budget", LongType(), True),
    StructField("revenue", LongType(), True),

    # --- audience ---
    StructField("vote_count", IntegerType(), True),
    StructField("vote_average", DoubleType(), True),
    StructField("popularity", DoubleType(), True),

    # --- content ---
    StructField("runtime", IntegerType(), True),
    StructField("original_language", StringType(), True),
    StructField("genres", ArrayType(_named_struct("name")), True),
    StructField("spoken_languages", ArrayType(_named_struct("english_name", "name")), True),

    # --- production ---
    StructField("belongs_to_collection", COLLECTION, True),
    StructField("production_companies", ArrayType(_named_struct("name")), True),
    StructField("production_countries", ArrayType(_named_struct("name")), True),

    # --- people ---
    StructField("credits", CREDITS, True),

    # --- declared only so that dropping them (brief step 1) is an explicit step ---
    StructField("adult", BooleanType(), True),
    StructField("imdb_id", StringType(), True),
    StructField("original_title", StringType(), True),
    StructField("video", BooleanType(), True),
    StructField("homepage", StringType(), True),

    # --- parser escape hatch ---
    StructField(CORRUPT_RECORD_COLUMN, StringType(), True),
])

# The 22 columns the brief requires, in the order it requires (steps 10-11).
FINAL_COLUMNS = [
    "id", "title", "tagline", "release_date", "genres", "belongs_to_collection",
    "original_language", "budget_musd", "revenue_musd", "production_companies",
    "production_countries", "vote_count", "vote_average", "popularity", "runtime",
    "overview", "spoken_languages", "poster_path", "cast", "cast_size",
    "director", "crew_size",
]
