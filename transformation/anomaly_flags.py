"""
transformation/anomaly_flags.py
───────────────────────────────
Rule-based anomaly detection for procurement contracts.

Flags computed:
  1. is_single_bid        — only one tenderer
  2. is_fast_award        — award within 7 days of notice
  3. is_price_outlier     — Z-score > 2.5 within sector
  4. is_vendor_concentrated — HHI index per buyer > 0.25
  5. is_contract_splitting — same vendor+buyer, similar amounts within 30 days
  6. is_repeat_vendor     — vendor appears > 3 times with same buyer
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ingestion.utils import (
    get_processed_data_dir,
    load_raw_csv,
    save_raw_csv,
    setup_logger,
)

logger = setup_logger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Thresholds
# ──────────────────────────────────────────────────────────────────────────────

ZSCORE_THRESHOLD: float = 2.5
HHI_THRESHOLD: float = 0.25
SPLITTING_WINDOW_DAYS: int = 30
SPLITTING_AMOUNT_THRESHOLD: float = 100_000.0  # USD
REPEAT_VENDOR_MIN: int = 3


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def run_anomaly_flags(
    input_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Apply all anomaly-detection rules to ``fact_contracts``.

    Parameters
    ----------
    input_path : Path, optional
        Path to fact_contracts CSV.
    output_path : Path, optional
        Where to save the flagged CSV.

    Returns
    -------
    pd.DataFrame
        Fact table with anomaly flag columns updated.
    """
    marts = get_processed_data_dir("marts")

    if input_path is None:
        input_path = marts / "fact_contracts.csv"
    if output_path is None:
        output_path = marts / "fact_contracts.csv"  # overwrite in-place

    logger.info("Loading fact_contracts from %s …", input_path)
    df = load_raw_csv(input_path)
    initial_rows = len(df)
    logger.info("Loaded %d rows.", initial_rows)

    # ── Ensure numeric types ──────────────────────────────────────────────
    df["contract_amount_usd"] = pd.to_numeric(
        df["contract_amount_usd"], errors="coerce"
    )
    df["num_tenderers"] = pd.to_numeric(df["num_tenderers"], errors="coerce")
    df["award_to_publish_gap_days"] = pd.to_numeric(
        df["award_to_publish_gap_days"], errors="coerce"
    )

    # Convert award_date if present (needed for contract-splitting)
    # We'll try to recover it from the dim_date join or from source
    # For now, create a placeholder if missing
    if "award_date" not in df.columns:
        date_path = marts / "dim_date.csv"
        if date_path.exists():
            dim_date = load_raw_csv(date_path)
            dim_date["date_id"] = pd.to_numeric(dim_date["date_id"], errors="coerce")
            df["date_id"] = pd.to_numeric(df["date_id"], errors="coerce")
            df = df.merge(
                dim_date[["date_id", "full_date"]],
                on="date_id",
                how="left",
            )
            df["award_date"] = pd.to_datetime(df["full_date"], errors="coerce")
            df = df.drop(columns=["full_date"], errors="ignore")

    # ── 1. Single-bid flag ────────────────────────────────────────────────
    df["is_single_bid"] = df["num_tenderers"] == 1
    n_single = df["is_single_bid"].sum()
    logger.info("Single-bid contracts: %d (%.1f%%)", n_single, 100 * n_single / max(len(df), 1))

    # ── 2. Fast-award flag ────────────────────────────────────────────────
    df["is_fast_award"] = df["award_to_publish_gap_days"] < 7
    n_fast = df["is_fast_award"].sum()
    logger.info("Fast-award contracts: %d (%.1f%%)", n_fast, 100 * n_fast / max(len(df), 1))

    # ── 3. Price outlier (Z-score per sector) ─────────────────────────────
    df = _flag_price_outliers(df)

    # ── 4. HHI vendor concentration per buyer ─────────────────────────────
    df = _flag_vendor_concentration(df)

    # ── 5. Contract splitting ─────────────────────────────────────────────
    df = _flag_contract_splitting(df)

    # ── 6. Repeat vendor ──────────────────────────────────────────────────
    df = _flag_repeat_vendor(df)

    # ── Summary ───────────────────────────────────────────────────────────
    flag_cols = [c for c in df.columns if c.startswith("is_")]
    for col in flag_cols:
        count = df[col].sum()
        pct = 100 * count / max(len(df), 1)
        logger.info("  %s: %d (%.1f%%)", col, count, pct)

    # ── Persist ───────────────────────────────────────────────────────────
    save_raw_csv(df, output_path)
    logger.info("Saved flagged fact_contracts (%d rows) → %s", len(df), output_path)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Internal flag functions
# ──────────────────────────────────────────────────────────────────────────────

def _flag_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score of contract_amount_usd within each sector."""
    if "sector_id" not in df.columns or df["contract_amount_usd"].isna().all():
        df["is_price_outlier"] = False
        df["z_score"] = np.nan
        return df

    df["z_score"] = df.groupby("sector_id")["contract_amount_usd"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0
    )
    df["is_price_outlier"] = df["z_score"].abs() > ZSCORE_THRESHOLD
    n = df["is_price_outlier"].sum()
    logger.info("Price outliers (|z| > %.1f): %d", ZSCORE_THRESHOLD, n)
    return df


def _flag_vendor_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """HHI index per buyer — flag if > threshold."""
    if "buyer_id" not in df.columns or "vendor_id" not in df.columns:
        df["hhi"] = np.nan
        df["is_vendor_concentrated"] = False
        return df

    # Vendor share of total buyer spend
    buyer_total = df.groupby("buyer_id")["contract_amount_usd"].transform("sum")
    vendor_buyer_total = df.groupby(["buyer_id", "vendor_id"])[
        "contract_amount_usd"
    ].transform("sum")

    df["vendor_share"] = np.where(
        buyer_total > 0, vendor_buyer_total / buyer_total, 0
    )

    # HHI = sum of squared shares per buyer
    df["hhi"] = df.groupby("buyer_id")["vendor_share"].transform(
        lambda x: (x ** 2).sum()
    )
    df["is_vendor_concentrated"] = df["hhi"] > HHI_THRESHOLD
    n = df["is_vendor_concentrated"].sum()
    logger.info("Vendor-concentrated contracts (HHI > %.2f): %d", HHI_THRESHOLD, n)
    return df


def _flag_contract_splitting(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect potential contract splitting:
    same vendor + buyer, similar amounts within a 30-day window.
    """
    df["is_contract_splitting"] = False

    if "award_date" not in df.columns:
        return df

    df["award_date"] = pd.to_datetime(df["award_date"], errors="coerce")
    df_sorted = df.sort_values(["vendor_id", "buyer_id", "award_date"])
    df_sorted["prev_award_date"] = df_sorted.groupby(
        ["vendor_id", "buyer_id"]
    )["award_date"].shift(1)
    df_sorted["days_since_last"] = (
        df_sorted["award_date"] - df_sorted["prev_award_date"]
    ).dt.days

    df_sorted["is_contract_splitting"] = (
        (df_sorted["days_since_last"] <= SPLITTING_WINDOW_DAYS)
        & (df_sorted["contract_amount_usd"] < SPLITTING_AMOUNT_THRESHOLD)
    )

    # Map back to original index
    df["is_contract_splitting"] = df_sorted["is_contract_splitting"].reindex(df.index).fillna(False)

    # Clean up temp columns
    for col in ("prev_award_date", "days_since_last"):
        if col in df.columns:
            df = df.drop(columns=[col])

    n = df["is_contract_splitting"].sum()
    logger.info("Contract-splitting suspects: %d", n)
    return df


def _flag_repeat_vendor(df: pd.DataFrame) -> pd.DataFrame:
    """Vendor appears more than N times with the same buyer."""
    if "vendor_id" not in df.columns or "buyer_id" not in df.columns:
        df["is_repeat_vendor"] = False
        return df

    pair_counts = df.groupby(["vendor_id", "buyer_id"]).transform("size")
    df["is_repeat_vendor"] = pair_counts > REPEAT_VENDOR_MIN
    n = df["is_repeat_vendor"].sum()
    logger.info("Repeat-vendor contracts (> %d): %d", REPEAT_VENDOR_MIN, n)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = run_anomaly_flags()
    flag_cols = [c for c in df.columns if c.startswith("is_")]
    print(df[flag_cols].sum())
