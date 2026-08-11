"""The TMDB response schema — the project's data contract.

Declared rather than inferred: inference costs a second pass over the input and
guesses types from whatever it happens to see, so the shape can change between runs.
A declared schema is also input validation, which the Pandas version lacked.

Only the fields the pipeline reads are declared. Spark drops the rest at parse time,
and credits carry ~12 fields per person across ~700 people per movie. The five
columns the brief says to drop are declared anyway, so dropping them stays a visible,
testable step.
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

# Malformed lines land here rather than killing the job or vanishing silently.
CORRUPT_RECORD_COLUMN = "_corrupt_record"


def _named_struct(*fields: str) -> StructType:
    """A struct of plain string fields — what most TMDB sub-objects reduce to."""
    return StructType([StructField(f, StringType(), True) for f in fields])


# A single object (or null), not an array.
COLLECTION = StructType([
    StructField("id", LongType(), True),
    StructField("name", StringType(), True),
])

# Only `name` is used; the other ~10 fields per person stay undeclared.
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
