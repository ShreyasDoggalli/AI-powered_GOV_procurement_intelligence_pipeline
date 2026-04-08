"""
ingestion/fetch_gdp.py
──────────────────────
Fetch GDP data from the World Bank Open Data API.

Indicator: NY.GDP.MKTP.CD (GDP at current US$)
Endpoint : https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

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

DEFAULT_GDP_URL = (
    "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD"
)
PER_PAGE = 300
DATE_RANGE = "2015:2023"


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def fetch_gdp_data(
    date_range: str = DATE_RANGE,
    per_page: int = PER_PAGE,
    max_pages: int = 20,
) -> pd.DataFrame:
    """
    Paginate through the World Bank GDP indicator API.

    Parameters
    ----------
    date_range : str
        Year range filter, e.g. ``"2015:2023"``.
    per_page : int
        Records per page.
    max_pages : int
        Safety cap on pages.

    Returns
    -------
    pd.DataFrame
        Columns include country_name, country_iso3, year, gdp_usd.
    """
    load_env()
    base_url = os.getenv("WORLDBANK_GDP_API_BASE", DEFAULT_GDP_URL)
    output_dir = get_raw_data_dir("gdp")

    all_records: List[Dict[str, Any]] = []

    logger.info(
        "Starting World Bank GDP ingestion (date=%s) …", date_range
    )

    for page in range(1, max_pages + 1):
        params = {
            "format": "json",
            "per_page": per_page,
            "page": page,
            "date": date_range,
        }

        try:
            response = fetch_with_retry(base_url, params=params)
            data = response.json()
        except Exception as exc:
            logger.error("GDP API request failed on page %d: %s", page, exc)
            break

        # World Bank API returns [metadata, records]
        if not isinstance(data, list) or len(data) < 2:
            logger.warning("Unexpected GDP API response format on page %d.", page)
            break

        metadata = data[0]
        records_raw: Optional[List[Dict[str, Any]]] = data[1]

        if not records_raw:
            logger.info("No more GDP records at page %d.", page)
            break

        for rec in records_raw:
            country_info = rec.get("country", {})
            parsed = {
                "country_name": country_info.get("value", ""),
                "country_iso3": rec.get("countryiso3code", ""),
                "country_id": country_info.get("id", ""),
                "indicator_id": rec.get("indicator", {}).get("id", ""),
                "indicator_name": rec.get("indicator", {}).get("value", ""),
                "year": rec.get("date", ""),
                "gdp_usd": rec.get("value"),
            }
            all_records.append(parsed)

        total_pages = metadata.get("pages", 1)
        logger.info(
            "GDP page %d/%d | records_this_page=%d | total=%d",
            page, total_pages, len(records_raw), len(all_records),
        )

        if page >= total_pages:
            break

    if not all_records:
        logger.warning("No GDP records fetched.")
        return pd.DataFrame()

    # Persist
    save_raw_json(all_records, output_dir / "gdp_data_raw.json")
    df = pd.DataFrame(all_records)
    save_raw_csv(df, output_dir / "gdp_data_raw.csv")
    logger.info("Saved %d GDP records to %s", len(df), output_dir)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = fetch_gdp_data()
    print(df.head(10))
    print(f"\nTotal GDP records: {len(df)}")
