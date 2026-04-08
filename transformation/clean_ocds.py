"""
transformation/clean_ocds.py
────────────────────────────
Clean and stage raw OCDS (Open Contracting Data Standard) data.

Responsibilities:
  • Parse dates to datetime
  • Normalize column names
  • Cast numeric types
  • Drop exact duplicates
  • Derive gap-days and other fields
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

def clean_ocds_data(input_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load, clean, and stage OCDS release data.

    Parameters
    ----------
    input_path : Path, optional
        Path to raw OCDS CSV. Defaults to ``data/raw/ocds/ocds_releases_raw.csv``.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame, also persisted to ``data/processed/staging/``.
    """
    if input_path is None:
        input_path = get_raw_data_dir("ocds") / "ocds_releases_raw.csv"

    logger.info("Loading raw OCDS data from %s …", input_path)
    df = load_raw_csv(input_path)
    initial_rows = len(df)
    logger.info("Loaded %d rows.", initial_rows)

    # ── Column normalisation ──────────────────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # ── Date parsing ──────────────────────────────────────────────────────
    date_cols = ["release_date", "award_date"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ── Numeric casting ───────────────────────────────────────────────────
    numeric_cols = ["num_tenderers", "tender_amount", "award_amount"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Drop duplicates ───────────────────────────────────────────────────
    dedup_key = "ocid" if "ocid" in df.columns else None
    if dedup_key:
        df = df.drop_duplicates(subset=[dedup_key], keep="first")
    else:
        df = df.drop_duplicates(keep="first")
    logger.info("Dropped %d duplicate rows.", initial_rows - len(df))

    # ── Strip whitespace ──────────────────────────────────────────────────
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # ── Rename for consistency with World Bank data ───────────────────────
    rename_map = {
        "award_amount": "contract_amount",
        "award_currency": "contract_currency",
        "supplier_name": "supplier",
        "buyer_name": "buyer",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # ── Derived: award_to_publish_gap_days ────────────────────────────────
    if {"award_date", "release_date"}.issubset(df.columns):
        df["notice_date"] = df["release_date"]
        df["award_to_publish_gap_days"] = (
            (df["award_date"] - df["release_date"]).dt.days
        )

    # ── Add source marker ─────────────────────────────────────────────────
    df["source"] = "ocds"

    # ── Persist ───────────────────────────────────────────────────────────
    staging_dir = get_processed_data_dir("staging")
    output_path = staging_dir / "ocds_staged.csv"
    save_raw_csv(df, output_path)
    logger.info("Staged %d OCDS rows → %s", len(df), output_path)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = clean_ocds_data()
    print(df.info())
