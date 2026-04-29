"""
Data loading and preprocessing utilities for AI Travel Planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd


@dataclass
class DataConfig:
    """Configuration object to keep data paths in one place."""

    tourism_path: str
    details_path: str


def _normalize_text_column(df: pd.DataFrame, column: str) -> pd.Series:
    """
    Return a clean text series (strip spaces, remove empty strings).
    """
    values = df[column].astype(str).str.strip()
    values = values.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    return values


def load_and_preprocess_data(config: DataConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load CSVs and prepare clean datasets for the planner.

    Steps:
    1) Load both datasets
    2) Drop null rows from mandatory fields
    3) Convert costs to numeric and build total_cost
    4) Remove invalid rows and noisy values
    """
    tourism_df = pd.read_csv(config.tourism_path)
    details_df = pd.read_csv(config.details_path)

    # Keep only columns required by project spec (if extra columns exist, ignore safely).
    tourism_required = ["Location", "Country", "Category", "Visitors", "Rating"]
    details_required = ["Destination", "Accommodation cost", "Transportation cost"]

    tourism_df = tourism_df[[c for c in tourism_required if c in tourism_df.columns]].copy()
    details_df = details_df[[c for c in details_required if c in details_df.columns]].copy()

    # Basic null cleanup on required columns.
    tourism_df = tourism_df.dropna(subset=tourism_df.columns.tolist())
    details_df = details_df.dropna(subset=details_df.columns.tolist())

    # Normalize textual columns.
    for col in ["Location", "Country", "Category"]:
        if col in tourism_df.columns:
            tourism_df[col] = _normalize_text_column(tourism_df, col)

    if "Destination" in details_df.columns:
        details_df["Destination"] = _normalize_text_column(details_df, "Destination")

    # Convert numerical fields robustly.
    for col in ["Visitors", "Rating"]:
        if col in tourism_df.columns:
            tourism_df[col] = pd.to_numeric(tourism_df[col], errors="coerce")

    for col in ["Accommodation cost", "Transportation cost"]:
        if col in details_df.columns:
            details_df[col] = pd.to_numeric(details_df[col], errors="coerce")

    # Derive total cost used by budget agent.
    details_df["total_cost"] = (
        details_df["Accommodation cost"] + details_df["Transportation cost"]
    )

    # Remove rows that are not meaningful.
    tourism_df = tourism_df.dropna()
    details_df = details_df.dropna()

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
