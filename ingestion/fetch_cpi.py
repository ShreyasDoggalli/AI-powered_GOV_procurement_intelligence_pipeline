"""
ingestion/fetch_cpi.py
──────────────────────
Fetch the Transparency International Corruption Perceptions Index (CPI) data.

The CPI CSV is typically downloadable from transparency.org.  This module
attempts to download the latest CSV and, if the live URL is unavailable,
falls back to a curated built-in dataset so the pipeline can still run.

Source: https://www.transparency.org/en/cpi
"""

import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from ingestion.utils import (
    fetch_with_retry,
    get_raw_data_dir,
    load_env,
    save_raw_csv,
    save_raw_json,
    setup_logger,
)

logger = setup_logger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_CPI_URL = (
    "https://images.transparencycdn.org/images/"
    "CPI2023_Global_Results_and_Trends.csv"
)


# ──────────────────────────────────────────────────────────────────────────────
# Built-in fallback data
# ──────────────────────────────────────────────────────────────────────────────

_FALLBACK_CPI: List[Dict[str, object]] = [
    {"country": "Denmark", "iso3": "DNK", "cpi_score": 90, "year": 2023},
    {"country": "Finland", "iso3": "FIN", "cpi_score": 87, "year": 2023},
    {"country": "New Zealand", "iso3": "NZL", "cpi_score": 85, "year": 2023},
    {"country": "Norway", "iso3": "NOR", "cpi_score": 84, "year": 2023},
    {"country": "Singapore", "iso3": "SGP", "cpi_score": 83, "year": 2023},
    {"country": "Sweden", "iso3": "SWE", "cpi_score": 82, "year": 2023},
    {"country": "Switzerland", "iso3": "CHE", "cpi_score": 82, "year": 2023},
    {"country": "Netherlands", "iso3": "NLD", "cpi_score": 79, "year": 2023},
    {"country": "Germany", "iso3": "DEU", "cpi_score": 78, "year": 2023},
    {"country": "Luxembourg", "iso3": "LUX", "cpi_score": 78, "year": 2023},
    {"country": "Ireland", "iso3": "IRL", "cpi_score": 77, "year": 2023},
    {"country": "United Kingdom", "iso3": "GBR", "cpi_score": 71, "year": 2023},
    {"country": "Japan", "iso3": "JPN", "cpi_score": 73, "year": 2023},
    {"country": "United States", "iso3": "USA", "cpi_score": 69, "year": 2023},
    {"country": "France", "iso3": "FRA", "cpi_score": 72, "year": 2023},
    {"country": "Chile", "iso3": "CHL", "cpi_score": 66, "year": 2023},
    {"country": "South Korea", "iso3": "KOR", "cpi_score": 63, "year": 2023},
    {"country": "Italy", "iso3": "ITA", "cpi_score": 56, "year": 2023},
    {"country": "China", "iso3": "CHN", "cpi_score": 42, "year": 2023},
    {"country": "India", "iso3": "IND", "cpi_score": 39, "year": 2023},
    {"country": "Brazil", "iso3": "BRA", "cpi_score": 36, "year": 2023},
    {"country": "Colombia", "iso3": "COL", "cpi_score": 40, "year": 2023},
    {"country": "Mexico", "iso3": "MEX", "cpi_score": 31, "year": 2023},
    {"country": "Kenya", "iso3": "KEN", "cpi_score": 31, "year": 2023},
    {"country": "Nigeria", "iso3": "NGA", "cpi_score": 25, "year": 2023},
    {"country": "Paraguay", "iso3": "PRY", "cpi_score": 28, "year": 2023},
    {"country": "Moldova", "iso3": "MDA", "cpi_score": 42, "year": 2023},
    {"country": "Ukraine", "iso3": "UKR", "cpi_score": 36, "year": 2023},
    {"country": "Georgia", "iso3": "GEO", "cpi_score": 53, "year": 2023},
    {"country": "Uruguay", "iso3": "URY", "cpi_score": 73, "year": 2023},
    {"country": "South Africa", "iso3": "ZAF", "cpi_score": 41, "year": 2023},
    {"country": "Russia", "iso3": "RUS", "cpi_score": 26, "year": 2023},
    {"country": "Pakistan", "iso3": "PAK", "cpi_score": 29, "year": 2023},
    {"country": "Bangladesh", "iso3": "BGD", "cpi_score": 24, "year": 2023},
    {"country": "Indonesia", "iso3": "IDN", "cpi_score": 34, "year": 2023},
    {"country": "Philippines", "iso3": "PHL", "cpi_score": 34, "year": 2023},
    {"country": "Egypt", "iso3": "EGY", "cpi_score": 30, "year": 2023},
    {"country": "Turkey", "iso3": "TUR", "cpi_score": 34, "year": 2023},
    {"country": "Argentina", "iso3": "ARG", "cpi_score": 37, "year": 2023},
    {"country": "Peru", "iso3": "PER", "cpi_score": 33, "year": 2023},
]


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def fetch_cpi_data() -> pd.DataFrame:
    """
    Download the CPI dataset and return it as a DataFrame.

    Falls back to an embedded dataset if the remote CSV is unreachable.

    Returns
    -------
    pd.DataFrame
        Columns: country, iso3, cpi_score, year.
    """
    load_env()
    url = os.getenv("CPI_CSV_URL", DEFAULT_CPI_URL)
    output_dir = get_raw_data_dir("cpi")

    logger.info("Fetching CPI data from %s …", url)

    try:
        response = fetch_with_retry(url, timeout=30)
        # Try to parse the CSV directly from the response text
        from io import StringIO
        df = pd.read_csv(StringIO(response.text))

        # Standardise column names — the real CSV may have varying headers
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Keep only the columns we need (tolerant of different schemas)
        expected_cols = {"country", "iso3", "cpi_score", "year"}
        available = set(df.columns)

        if not expected_cols.issubset(available):
            # Try common alternative column names
            rename_map = {}
            for col in df.columns:
                if "country" in col and "country" not in rename_map.values():
                    rename_map[col] = "country"
                elif "iso" in col or "code" in col:
                    rename_map[col] = "iso3"
                elif "score" in col or "cpi" in col:
                    rename_map[col] = "cpi_score"
                elif "year" in col:
                    rename_map[col] = "year"
            df = df.rename(columns=rename_map)

        logger.info("Successfully parsed CPI CSV — %d rows.", len(df))

    except Exception as exc:
        logger.warning(
            "Could not fetch live CPI data (%s). Using built-in fallback.", exc
        )
        df = pd.DataFrame(_FALLBACK_CPI)

    # Persist
    save_raw_csv(df, output_dir / "cpi_scores_raw.csv")
    save_raw_json(df.to_dict(orient="records"), output_dir / "cpi_scores_raw.json")
    logger.info("Saved CPI data (%d rows) to %s", len(df), output_dir)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = fetch_cpi_data()
    print(df.head(10))
    print(f"\nTotal CPI records: {len(df)}")
