"""
transformation/build_star_schema.py
───────────────────────────────────
Build star-schema dimension and fact tables from staged data.

Tables produced:
  • dim_vendors
  • dim_buyers
  • dim_countries  (enriched with CPI + GDP)
  • dim_sectors
  • dim_date
  • fact_contracts
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from ingestion.utils import (
    get_processed_data_dir,
    get_raw_data_dir,
    load_raw_csv,
    save_raw_csv,
    setup_logger,
)
from transformation.normalize_vendors import (
    add_contract_amount_usd,
    add_iso3_column,
    normalize_vendor_column,
    country_to_iso3,
)

logger = setup_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_star_schema() -> dict[str, pd.DataFrame]:
    """
    Orchestrate star-schema construction from staged CSVs.

    Returns
    -------
    dict[str, pd.DataFrame]
        Mapping of table name → DataFrame.  Tables are also saved to
        ``data/processed/marts/``.
    """
    staging = get_processed_data_dir("staging")
    marts = get_processed_data_dir("marts")

    # ── Load staged sources ───────────────────────────────────────────────
    dfs = []
    for name in ("worldbank_staged.csv", "ocds_staged.csv"):
        path = staging / name
        if path.exists():
            df = load_raw_csv(path)
            logger.info("Loaded %d rows from %s", len(df), name)
            dfs.append(df)
        else:
            logger.warning("Staged file not found: %s", path)

    if not dfs:
        logger.error("No staged data found — cannot build star schema.")
        return {}

    combined = pd.concat(dfs, ignore_index=True)
    logger.info("Combined staged data: %d rows.", len(combined))

    # ── Normalise dates ───────────────────────────────────────────────────
    for col in ("notice_date", "award_date"):
        if col in combined.columns:
            combined[col] = pd.to_datetime(combined[col], errors="coerce")

    # ── Normalise vendor names & ISO3 ─────────────────────────────────────
    supplier_col = "supplier" if "supplier" in combined.columns else "supplier_name"
    combined = normalize_vendor_column(combined, col=supplier_col)

    country_col = "supplier_country"
    if country_col in combined.columns:
        combined = add_iso3_column(combined, country_col=country_col, target_col="vendor_iso3")
    else:
        combined["vendor_iso3"] = "UNK"

    # ── Contract amount to USD ────────────────────────────────────────────
    if "contract_amount" in combined.columns:
        combined["contract_amount"] = pd.to_numeric(combined["contract_amount"], errors="coerce")
    combined = add_contract_amount_usd(combined)

    # ── Build each dimension ──────────────────────────────────────────────
    dim_vendors = _build_dim_vendors(combined)
    dim_buyers = _build_dim_buyers(combined)
    dim_countries = _build_dim_countries(combined)
    dim_sectors = _build_dim_sectors(combined)
    dim_date = _build_dim_date(combined)

    # ── Build fact table ──────────────────────────────────────────────────
    fact_contracts = _build_fact_contracts(
        combined, dim_vendors, dim_buyers, dim_countries, dim_sectors, dim_date
    )

    tables = {
        "dim_vendors": dim_vendors,
        "dim_buyers": dim_buyers,
        "dim_countries": dim_countries,
        "dim_sectors": dim_sectors,
        "dim_date": dim_date,
        "fact_contracts": fact_contracts,
    }

    # ── Save to marts ─────────────────────────────────────────────────────
    for name, df in tables.items():
        out = marts / f"{name}.csv"
        save_raw_csv(df, out)
        logger.info("Saved %s (%d rows) → %s", name, len(df), out)

    return tables


# ──────────────────────────────────────────────────────────────────────────────
# Dimension builders
# ──────────────────────────────────────────────────────────────────────────────

def _build_dim_vendors(df: pd.DataFrame) -> pd.DataFrame:
    """Build dim_vendors from combined staged data."""
    supplier_col = "supplier" if "supplier" in df.columns else "supplier_name"
    vendors = (
        df[[supplier_col, "vendor_name_normalized", "supplier_country", "vendor_iso3"]]
        .drop_duplicates(subset=["vendor_name_normalized"])
        .reset_index(drop=True)
    )
    vendors.index += 1
    vendors.index.name = "vendor_id"
    vendors = vendors.rename(columns={supplier_col: "vendor_name", "supplier_country": "vendor_country"})
    return vendors.reset_index()


def _build_dim_buyers(df: pd.DataFrame) -> pd.DataFrame:
    """Build dim_buyers from combined staged data."""
    buyer_col = "buyer" if "buyer" in df.columns else "buyer_country"
    cols = [buyer_col]

    if "buyer_country" in df.columns and buyer_col != "buyer_country":
        cols.append("buyer_country")
    else:
        df["buyer_country_dim"] = df.get("buyer_country", pd.Series(["Unknown"] * len(df)))
        cols.append("buyer_country_dim")

    buyers = df[cols].drop_duplicates().reset_index(drop=True)
    buyers.index += 1
    buyers.index.name = "buyer_id"
    rename = {buyer_col: "buyer_name"}
    if "buyer_country_dim" in buyers.columns:
        rename["buyer_country_dim"] = "buyer_country"
    buyers = buyers.rename(columns=rename)
    buyers["buyer_type"] = "government"
    return buyers.reset_index()


def _build_dim_countries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build dim_countries from unique countries, enriched with CPI + GDP.
    """
    # Collect unique countries from supplier + buyer
    countries_set = set()
    for col in ("supplier_country", "buyer_country"):
        if col in df.columns:
            countries_set.update(df[col].dropna().unique())

    records = []
    for name in sorted(countries_set):
        if str(name).lower() in ("nan", "none", ""):
            continue
        records.append({
            "country_name": name,
            "iso3": country_to_iso3(name),
        })
    dim = pd.DataFrame(records).drop_duplicates(subset=["iso3"]).reset_index(drop=True)
    dim.index += 1
    dim.index.name = "country_id"
    dim = dim.reset_index()

    # ── Enrich with CPI ───────────────────────────────────────────────────
    cpi_path = get_raw_data_dir("cpi") / "cpi_scores_raw.csv"
    if cpi_path.exists():
        cpi = load_raw_csv(cpi_path)
        cpi.columns = [c.strip().lower().replace(" ", "_") for c in cpi.columns]
        if "iso3" in cpi.columns and "cpi_score" in cpi.columns:
            cpi_latest = cpi.sort_values("year", ascending=False).drop_duplicates("iso3", keep="first")
            dim = dim.merge(cpi_latest[["iso3", "cpi_score"]], on="iso3", how="left")
            logger.info("Enriched dim_countries with CPI scores.")
        else:
            dim["cpi_score"] = np.nan
    else:
        dim["cpi_score"] = np.nan

    # ── Enrich with GDP ───────────────────────────────────────────────────
    gdp_path = get_raw_data_dir("gdp") / "gdp_data_raw.csv"
    if gdp_path.exists():
        gdp = load_raw_csv(gdp_path)
        gdp.columns = [c.strip().lower().replace(" ", "_") for c in gdp.columns]
        iso_col = "country_iso3" if "country_iso3" in gdp.columns else "iso3"
        if iso_col in gdp.columns and "gdp_usd" in gdp.columns:
            gdp["year"] = pd.to_numeric(gdp.get("year", 0), errors="coerce")
            gdp_latest = (
                gdp.dropna(subset=["gdp_usd"])
                .sort_values("year", ascending=False)
                .drop_duplicates(iso_col, keep="first")
                .rename(columns={iso_col: "iso3"})
            )
            dim = dim.merge(gdp_latest[["iso3", "gdp_usd"]], on="iso3", how="left")
            logger.info("Enriched dim_countries with GDP data.")
        else:
            dim["gdp_usd"] = np.nan
    else:
        dim["gdp_usd"] = np.nan

    # Fill optional columns
    for col in ("region", "income_group"):
        if col not in dim.columns:
            dim[col] = ""

    return dim


def _build_dim_sectors(df: pd.DataFrame) -> pd.DataFrame:
    """Build dim_sectors from unique sector values."""
    sector_col = "sector" if "sector" in df.columns else None
    if sector_col is None:
        return pd.DataFrame(columns=["sector_id", "sector_name", "sector_code", "parent_sector"])

    sectors = df[[sector_col]].drop_duplicates().dropna().reset_index(drop=True)
    sectors.index += 1
    sectors.index.name = "sector_id"
    sectors = sectors.rename(columns={sector_col: "sector_name"}).reset_index()
    sectors["sector_code"] = sectors["sector_name"].str[:3].str.upper()
    sectors["parent_sector"] = ""
    return sectors


def _build_dim_date(df: pd.DataFrame) -> pd.DataFrame:
    """Build dim_date from all date values found in the dataset."""
    dates_series = pd.Series(dtype="datetime64[ns]")
    for col in ("award_date", "notice_date"):
        if col in df.columns:
            dates_series = pd.concat(
                [dates_series, pd.to_datetime(df[col], errors="coerce").dropna()]
            )

    unique_dates = dates_series.drop_duplicates().sort_values().reset_index(drop=True)
    if unique_dates.empty:
        return pd.DataFrame(
            columns=["date_id", "full_date", "year", "quarter", "month",
                      "month_name", "day_of_week", "is_fiscal_year_end"]
        )

    dim = pd.DataFrame({"full_date": unique_dates})
    dim["year"] = dim["full_date"].dt.year
    dim["quarter"] = dim["full_date"].dt.quarter
    dim["month"] = dim["full_date"].dt.month
    dim["month_name"] = dim["full_date"].dt.month_name()
    dim["day_of_week"] = dim["full_date"].dt.day_name()
    dim["is_fiscal_year_end"] = dim["month"].isin([6])  # June = common FY end

    dim.index += 1
    dim.index.name = "date_id"
    dim = dim.reset_index()

    return dim


# ──────────────────────────────────────────────────────────────────────────────
# Fact table builder
# ──────────────────────────────────────────────────────────────────────────────

def _build_fact_contracts(
    df: pd.DataFrame,
    dim_vendors: pd.DataFrame,
    dim_buyers: pd.DataFrame,
    dim_countries: pd.DataFrame,
    dim_sectors: pd.DataFrame,
    dim_date: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the fact_contracts table by joining staged data with dimensions.
    """
    fact = df.copy()

    # ── Map vendor_id ─────────────────────────────────────────────────────
    vendor_lookup = dim_vendors.drop_duplicates(subset=["vendor_name_normalized"]).set_index("vendor_name_normalized")["vendor_id"]
    fact["vendor_id"] = fact["vendor_name_normalized"].map(vendor_lookup)

    # ── Map buyer_id ──────────────────────────────────────────────────────
    buyer_col = "buyer" if "buyer" in fact.columns else "buyer_country"
    buyer_lookup = dim_buyers.drop_duplicates(subset=["buyer_name"]).set_index("buyer_name")["buyer_id"]
    fact["buyer_id"] = fact[buyer_col].map(buyer_lookup)

    # ── Map country_id ────────────────────────────────────────────────────
    country_lookup = dim_countries.drop_duplicates(subset=["iso3"]).set_index("iso3")["country_id"]
    fact["country_id"] = fact["vendor_iso3"].map(country_lookup)

    # ── Map sector_id ─────────────────────────────────────────────────────
    if not dim_sectors.empty and "sector" in fact.columns:
        sector_lookup = dim_sectors.drop_duplicates(subset=["sector_name"]).set_index("sector_name")["sector_id"]
        fact["sector_id"] = fact["sector"].map(sector_lookup)
    else:
        fact["sector_id"] = np.nan

    # ── Map date_id (from award_date) ─────────────────────────────────────
    if not dim_date.empty and "award_date" in fact.columns:
        date_lookup = dim_date.drop_duplicates(subset=["full_date"]).set_index("full_date")["date_id"]
        fact["award_date_norm"] = pd.to_datetime(fact["award_date"]).dt.normalize()
        fact["date_id"] = fact["award_date_norm"].map(date_lookup)
        fact = fact.drop(columns=["award_date_norm"], errors="ignore")
    else:
        fact["date_id"] = np.nan

    # ── Derived flags ─────────────────────────────────────────────────────
    if "num_tenderers" in fact.columns:
        fact["num_tenderers"] = pd.to_numeric(fact["num_tenderers"], errors="coerce")
        fact["is_single_bid"] = fact["num_tenderers"] == 1
    else:
        fact["is_single_bid"] = False

    if "award_to_publish_gap_days" in fact.columns:
        fact["is_fast_award"] = fact["award_to_publish_gap_days"] < 7
    else:
        fact["is_fast_award"] = False

    # Placeholder flags — these get computed properly by anomaly_flags.py
    for flag in ("is_price_outlier", "is_repeat_vendor"):
        if flag not in fact.columns:
            fact[flag] = False

    # ── Select output columns ─────────────────────────────────────────────
    contract_id_col = "id" if "id" in fact.columns else "ocid"
    fact["contract_id"] = fact.get(contract_id_col, pd.Series(range(len(fact))))

    output_cols = [
        "contract_id", "vendor_id", "buyer_id", "country_id", "sector_id",
        "date_id", "contract_amount", "contract_amount_usd", "num_tenderers",
        "award_to_publish_gap_days", "procurement_method", "is_single_bid",
        "is_fast_award", "is_price_outlier", "is_repeat_vendor", "source",
    ]
    for col in output_cols:
        if col not in fact.columns:
            fact[col] = np.nan

    return fact[output_cols].reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tables = build_star_schema()
    for name, tbl in tables.items():
        print(f"{name}: {tbl.shape}")
