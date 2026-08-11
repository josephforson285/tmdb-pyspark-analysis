"""UDF baselines — used ONLY by the benchmark, never by the pipeline.

Measured against the native `cleaning.pipe_join`. Both are written the way someone
would actually write them, not as straw men; all three produce identical output.

This module omits `from __future__ import annotations` on purpose: `pandas_udf`
reads real type hints at decoration time and raises UNSUPPORTED_SIGNATURE when
postponed evaluation has turned them into strings.
"""

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import StringType


@F.udf(returnType=StringType())
def join_names_python_udf(names):
    """A plain Python UDF: opaque to Catalyst, one round trip per row.

    Each row is pickled out to a Python worker and back, and Catalyst cannot fuse,
    reorder or push down through it.
    """
    if not names:
        return None
    present = [name for name in names if name]
    return "|".join(present) if present else None


@F.pandas_udf(StringType())
def join_names_pandas_udf(names: pd.Series) -> pd.Series:
    """A vectorised (Arrow) pandas UDF: the right escape hatch, still not free.

    Columnar batches remove most of the serialisation cost, but the data still leaves
    the JVM and Catalyst still cannot optimise through it. Included so the comparison
    is three-way rather than native-versus-worst-case.
    """
    return names.map(
        lambda arr: "|".join([name for name in arr if name])
        if arr is not None and len(arr) and any(arr)
        else None
    )
