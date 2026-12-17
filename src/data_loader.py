"""
Data loading and preprocessing utilities for AI Travel Planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import pandas as pd


@dataclass
class DataConfig:
    """Configuration object to keep data paths in one place."""

    tourism_path: str
    details_path: str


def _normalize_text_column(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a clean text series (strip spaces, convert empty/null strings to NA)."""
    values = df[column].astype(str).str.strip()
    values = values.replace(
        {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA, "null": pd.NA, "NULL": pd.NA}
    )
    return values


def _parse_numeric_currency(series: pd.Series) -> pd.Series:
    """Parse numeric values even when formatted with currency symbols or commas."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[^0-9.\-]", "", regex=True)
        .replace({"": pd.NA, "-": pd.NA, ".": pd.NA})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _validate_required_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {', '.join(missing)}")


def load_and_preprocess_data(config: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load CSVs and prepare clean datasets for the planner.

    Steps:
    1) Load both datasets and validate required columns
    2) Drop null rows from mandatory fields
    3) Parse costs (including formatted currency strings) and build total_cost
    4) Remove invalid, negative, out-of-range, and duplicate rows
    """
    tourism_df = pd.read_csv(config.tourism_path)
    details_df = pd.read_csv(config.details_path)

    tourism_required = ["Location", "Country", "Category", "Visitors", "Rating"]
    details_required = ["Destination", "Accommodation cost", "Transportation cost"]

    _validate_required_columns(tourism_df, tourism_required, "tourism_dataset")
    _validate_required_columns(details_df, details_required, "travel_details")

    tourism_df = tourism_df[tourism_required].copy()
    details_df = details_df[details_required].copy()

    # Basic null cleanup on required columns.
    tourism_df = tourism_df.dropna(subset=tourism_required)
    details_df = details_df.dropna(subset=details_required)

    # Normalize textual columns.
    for col in ["Location", "Country", "Category"]:
        tourism_df[col] = _normalize_text_column(tourism_df, col)

    details_df["Destination"] = _normalize_text_column(details_df, "Destination")

    # Convert numerical fields robustly (handles "$1,200", "₹5,000", etc.).
    for col in ["Visitors", "Rating"]:
        tourism_df[col] = _parse_numeric_currency(tourism_df[col])

    for col in ["Accommodation cost", "Transportation cost"]:
        details_df[col] = _parse_numeric_currency(details_df[col])

    # Remove rows with missing normalized text or unparseable numbers.
    tourism_df = tourism_df.dropna()
    details_df = details_df.dropna()

    # Enforce valid numeric domains before deriving total_cost.
    details_df = details_df[
        (details_df["Accommodation cost"] >= 0) & (details_df["Transportation cost"] >= 0)
    ].copy()
    details_df["total_cost"] = (
        details_df["Accommodation cost"] + details_df["Transportation cost"]
    )

    tourism_df = tourism_df[
        (tourism_df["Visitors"] > 0) & (tourism_df["Rating"].between(0, 5))
    ].copy()
    details_df = details_df[details_df["total_cost"] > 0].copy()

    # Remove duplicate entries to reduce retrieval noise.
    tourism_df = tourism_df.drop_duplicates(subset=["Location", "Country", "Category"])
    details_df = details_df.drop_duplicates(subset=["Destination"])

    tourism_df.reset_index(drop=True, inplace=True)
    details_df.reset_index(drop=True, inplace=True)

    return tourism_df, details_df
