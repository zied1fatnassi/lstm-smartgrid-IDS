from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd


ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "latin-1")


def normalize_col_name(name: str) -> str:
    """
    Normalize noisy CSV headers to a deterministic canonical form.
    """
    text = str(name)
    text = text.replace("\ufeff", "")
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text.strip())
    return text.lower()


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize all column names and disambiguate collisions deterministically.
    """
    out = df.copy()
    normalized: list[str] = []
    seen: dict[str, int] = {}
    for raw in out.columns:
        base = normalize_col_name(str(raw))
        seen[base] = seen.get(base, 0) + 1
        if seen[base] == 1:
            normalized.append(base)
        else:
            normalized.append(f"{base}__dup{seen[base]}")
    out.columns = normalized
    return out


def safe_read_csv(path: Path, sep: str = ",") -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Robust CSV reader with explicit encoding/engine fallbacks and parse metadata.
    """
    last_exc: Exception | None = None
    for encoding in ENCODINGS:
        for engine in ("c", "python"):
            kwargs: dict[str, Any] = {
                "sep": sep,
                "encoding": encoding,
                "low_memory": False,
                "engine": engine,
            }
            if engine == "python":
                kwargs["on_bad_lines"] = "skip"
            try:
                raw_df = pd.read_csv(path, **kwargs)
                raw_cols = [str(c) for c in raw_df.columns]
                norm_df = normalize_dataframe_columns(raw_df)
                duplicate_count = len(norm_df.columns) - len(set(norm_df.columns))
                metadata = {
                    "encoding": encoding,
                    "engine": engine,
                    "column_count": len(norm_df.columns),
                    "first_10_columns": norm_df.columns[:10].tolist(),
                    "raw_first_10_columns": raw_cols[:10],
                    "duplicate_column_count_after_normalization": duplicate_count,
                    "path": str(path),
                }
                return norm_df, metadata
            except Exception as exc:
                last_exc = exc
                continue

    raise RuntimeError(f"Failed reading CSV {path}. Last error: {last_exc}")
