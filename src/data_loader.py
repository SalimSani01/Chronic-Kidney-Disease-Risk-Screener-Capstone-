"""Reproducible loader for the raw UCI CKD (ID 336) ARFF dataset.

Deliberately does NOT impute or scale values here so that all fitting happens
strictly inside scikit-learn Pipelines on the training split only (no leakage).

Fixes applied deterministically during parsing (documented from raw audit):
1. Strip trailing empty column on the 2 CKD rows ending with an extra comma.
2. Remove the single stray empty field from the double comma (`no,,no`) on the
   1 notckd row (restoring 250 ckd + 150 notckd = 400 rows).
3. Strip whitespace and tab characters (`\t`) from every cell, including labels
   (`'ckd\\t'` -> `'ckd'`, `'\\tyes'` -> `'yes'`, `'\\t43'` -> `'43'`).
4. Convert `'?'` and empty strings to NaN.
5. Cast numeric columns to float.
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from src.config import (
    ARFF_COLUMNS,
    FULL_CATEGORICAL_FEATURES,
    FULL_NUMERIC_FEATURES,
    IMPOSSIBLE_RAW_BOUNDS,
    RAW_ARFF_PATH,
    TARGET_COL,
)


def parse_raw_arff(arff_path: Path = RAW_ARFF_PATH) -> pd.DataFrame:
    """Parse chronic_kidney_disease.arff into a cleaned raw DataFrame (no imputation/scaling)."""
    text = arff_path.read_text(encoding="utf-8", errors="replace")
    rows = []
    in_data = False
    fixed_commas = 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if stripped.lower().startswith("@attribute"):
            continue
        if stripped.lower() == "@data":
            in_data = True
            continue
        if not in_data:
            continue

        cells = stripped.split(",")
        if len(cells) == len(ARFF_COLUMNS) + 1:
            if cells[-1].strip() == "":
                cells = cells[:-1]
                fixed_commas += 1
            elif "" in cells:
                cells.remove("")
                fixed_commas += 1

        if len(cells) != len(ARFF_COLUMNS):
            raise ValueError(
                f"Unexpected column count ({len(cells)}) in row: {stripped!r}"
            )

        cleaned = [c.replace("\t", "").strip().lower() for c in cells]
        rows.append(cleaned)

    df = pd.DataFrame(rows, columns=ARFF_COLUMNS)
    df = df.replace({"?": np.nan, "": np.nan})

    # Convert numeric columns cleanly
    for col in FULL_NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise")

    # Sanity-check target labels
    unexpected_labels = set(df[TARGET_COL].dropna().unique()) - {"ckd", "notckd"}
    if unexpected_labels:
        raise ValueError(f"Unexpected target labels after cleaning: {unexpected_labels}")

    df.attrs["fixed_comma_rows"] = fixed_commas
    return df


def load_xy(
    feature_cols=None,
    nullify_impossible: bool = False,
    arff_path: Path = RAW_ARFF_PATH,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load (X, y) with y encoded as 1=ckd, 0=notckd.

    Parameters
    ----------
    feature_cols : list[str] | None
        Subset of feature columns to return. Defaults to all 24 features.
    nullify_impossible : bool
        If True, replace known physiologically impossible raw data-entry typos
        (e.g., sod=4.5, pot=47.0, sc=76.0) with NaN so the Pipeline imputes them
        during training. Off by default unless testing sensitivity.
    """
    df = parse_raw_arff(arff_path)

    if nullify_impossible:
        for col, (lo, hi) in IMPOSSIBLE_RAW_BOUNDS.items():
            if col in df.columns:
                mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
                df.loc[mask, col] = np.nan

    y = (df[TARGET_COL] == "ckd").astype(int)
    y.name = "ckd"

    if feature_cols is None:
        feature_cols = FULL_NUMERIC_FEATURES + FULL_CATEGORICAL_FEATURES

    X = df[list(feature_cols)].copy()
    return X, y
