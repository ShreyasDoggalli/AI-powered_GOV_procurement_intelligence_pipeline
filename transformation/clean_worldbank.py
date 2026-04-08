"""
transformation/clean_worldbank.py
─────────────────────────────────
Clean and stage raw World Bank procurement data.

Responsibilities:
  • Parse dates to datetime
  • Normalize column names
  • Cast numeric types
  • Drop exact duplicates
  • Save staging CSV
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ingestion.utils import (
    get_raw_data_dir,
    get_processed_data_dir,
    load_raw_csv,
    save_raw_csv,
    setup_logger,
)

logger = setup_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def clean_worldbank_data(input_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load, clean, and stage World Bank contract data.

    Parameters
    ----------
    input_path : Path, optional
        Path to the raw CSV. Defaults to ``data/raw/worldbank/worldbank_contracts_raw.csv``.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame, also persisted to ``data/processed/staging/``.
    """
    if input_path is None:
        input_path = get_raw_data_dir("worldbank") / "worldbank_contracts_raw.csv"

    logger.info("Loading raw World Bank data from %s …", input_path)
    df = load_raw_csv(input_path)
    initial_rows = len(df)
    logger.info("Loaded %d rows.", initial_rows)

    # ── Column normalisation ──────────────────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # ── Date parsing ──────────────────────────────────────────────────────
    for date_col in ["notice_date", "award_date"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # ── Numeric casting ───────────────────────────────────────────────────
    if "contract_amount" in df.columns:
        df["contract_amount"] = pd.to_numeric(
            df["contract_amount"], errors="coerce"
        )

    # ── Drop exact duplicates ─────────────────────────────────────────────
    df = df.drop_duplicates(subset=["id"], keep="first")
    logger.info("Dropped %d duplicate rows.", initial_rows - len(df))

    # ── Strip whitespace from string columns ──────────────────────────────
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # ── Derived: award_to_publish_gap_days ────────────────────────────────
    if {"award_date", "notice_date"}.issubset(df.columns):
        df["award_to_publish_gap_days"] = (
            (df["award_date"] - df["notice_date"]).dt.days
        )

    # ── Add source marker ─────────────────────────────────────────────────
    df["source"] = "worldbank"

    # ── Persist staging output ────────────────────────────────────────────
    staging_dir = get_processed_data_dir("staging")
    output_path = staging_dir / "worldbank_staged.csv"
    save_raw_csv(df, output_path)
    logger.info(
        "Staged %d World Bank rows → %s", len(df), output_path
    )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = clean_worldbank_data()
    print(df.info())
