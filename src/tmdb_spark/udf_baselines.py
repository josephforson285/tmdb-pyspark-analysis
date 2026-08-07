"""UDF baselines — used ONLY by the benchmark, never by the pipeline.

These exist to be measured against the native implementation in
`cleaning.pipe_join`. They are the two ways a Pandas `.apply(extract_names)` gets
translated to Spark, and both are deliberately written the way someone would
actually write them, not as straw men. All three produce identical output.

**This module intentionally omits `from __future__ import annotations`.**

`pandas_udf` inspects the function's type hints at decoration time to decide which
Arrow-based evaluation strategy to use. With postponed evaluation switched on, every
annotation becomes the *string* `'pd.Series'`, which PySpark cannot resolve — it
raises `UNSUPPORTED_SIGNATURE`. Keeping this module free of that import is what
makes real type objects available at runtime. Every other module in the package
uses postponed annotations; this one cannot.
"""

import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import StringType


@F.udf(returnType=StringType())
def join_names_python_udf(names):
    """A plain Python UDF: opaque to Catalyst, one round trip per row.

    Every row's array is pickled out of the JVM into a Python worker process,
    processed, and pickled back. Catalyst cannot see inside, so it cannot fuse this
    into whole-stage codegen, reorder it, or push any part of it down.
    """
    if not names:
        return None
    present = [name for name in names if name]
    return "|".join(present) if present else None


@F.pandas_udf(StringType())
def join_names_pandas_udf(names: pd.Series) -> pd.Series:
    """A vectorised (Arrow) pandas UDF: the right escape hatch, still not free.

    Data crosses to Python in columnar Arrow batches instead of row by row, which
    removes most of the serialisation overhead. It is the correct choice when the
    logic genuinely cannot be expressed in Spark functions.

    It is still not a native expression: the data leaves the JVM, and Catalyst
    still cannot optimise through it. Included so the comparison is three-way and
    honest rather than native-versus-worst-case.
    """
    return names.map(
        lambda arr: "|".join([name for name in arr if name])
        if arr is not None and len(arr) and any(arr)
        else None
    )
