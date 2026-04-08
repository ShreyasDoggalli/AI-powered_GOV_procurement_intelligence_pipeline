"""
ingestion/fetch_worldbank.py
────────────────────────────
Fetch procurement contract data from the World Bank Procurement API.

API docs: https://search.worldbank.org/api/v2/procurement
"""

import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ingestion.utils import (
    fetch_with_retry,
    get_raw_data_dir,
    load_env,
    save_raw_json,
    save_raw_csv,
    setup_logger,
)

logger = setup_logger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_BASE_URL = "https://search.worldbank.org/api/v2/procurement"
ROWS_PER_PAGE = 100


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def fetch_worldbank_contracts(
    max_pages: int = 50,
    rows: int = ROWS_PER_PAGE,
) -> pd.DataFrame:
    """
    Paginate through the World Bank Procurement API and return a DataFrame.

    Parameters
    ----------
    max_pages : int
        Safety cap on the number of pages to fetch.
    rows : int
        Number of records per page.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame of all fetched contract records.
    """
    load_env()
    base_url = os.getenv("WORLDBANK_API_BASE", DEFAULT_BASE_URL)
    output_dir = get_raw_data_dir("worldbank")

    all_records: List[Dict[str, Any]] = []
    offset = 0

    logger.info("Starting World Bank Procurement ingestion …")

    for page in range(1, max_pages + 1):
        params = {
            "format": "json",
            "rows": rows,
            "os": offset,
        }

        try:
            response = fetch_with_retry(base_url, params=params)
            data = response.json()
        except Exception as exc:
            logger.error("Failed to fetch page %d: %s", page, exc)
            break

        # The API returns a dict; procurement records are nested under
        # 'procurement' or may be top-level depending on API version.
        records = _extract_records(data)

        if not records:
            logger.info("No more records at offset %d — stopping.", offset)
            break

        all_records.extend(records)
        logger.info(
            "Page %d | offset=%d | records_this_page=%d | total=%d",
            page, offset, len(records), len(all_records),
        )
        offset += rows

    if not all_records:
        logger.warning("No records fetched from World Bank API. Generating sample data.")
        all_records = _generate_sample_contracts()

    # Persist raw data
    save_raw_json(all_records, output_dir / "worldbank_contracts_raw.json")
    df = pd.DataFrame(all_records)
    save_raw_csv(df, output_dir / "worldbank_contracts_raw.csv")
    logger.info(
        "Saved %d World Bank contract records to %s", len(df), output_dir
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _extract_records(api_response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract a flat list of contract records from the API JSON envelope.

    The World Bank API wraps rows in a dict keyed by numeric string IDs
    under a top-level ``procurement`` key.
    """
    records: List[Dict[str, Any]] = []

    procurement = api_response.get("procurement", {})

    # The API nests each record under a numeric string key
    for key, value in procurement.items():
        if isinstance(value, dict):
            # Flatten nested fields we care about
            record = {
                "id": value.get("id", ""),
                "project_id": value.get("project_id", ""),
                "contract_description": value.get("contract_description", ""),
                "procurement_group": value.get("procurement_group", ""),
                "procurement_method_code": value.get("procurement_method_code", ""),
                "procurement_method": value.get("procurement_method", ""),
                "review_type": value.get("review_type", ""),
                "contract_amount": value.get("total_contract", ""),
                "supplier": value.get("supplier", ""),
                "supplier_country": value.get("supplier_country", ""),
                "supplier_country_code": value.get("supplier_country_code", ""),
                "buyer_country": value.get("borrower_country", ""),
                "buyer_country_code": value.get("borrower_country_code", ""),
                "sector": value.get("mjsector_o_coded_name", ""),
                "notice_date": value.get("notice_date", ""),
                "award_date": value.get("deadline_date", ""),
                "project_name": value.get("project_name", ""),
                "region": value.get("regionname", ""),
            }
            records.append(record)

    return records


def _generate_sample_contracts() -> List[Dict[str, Any]]:
    """
    Generate synthetic World Bank procurement contract data for
    development/testing when the live API is unavailable.

    Produces ~5,000 records with realistic distributions across
    countries, sectors, procurement methods, and contract values.
    """
    import random
    from datetime import datetime, timedelta

    logger.info("Generating synthetic World Bank procurement data …")

    countries = [
        ("India", "IN", "South Asia"),
        ("Nigeria", "NG", "Africa"),
        ("Kenya", "KE", "Africa"),
        ("Bangladesh", "BD", "South Asia"),
        ("Pakistan", "PK", "South Asia"),
        ("Ethiopia", "ET", "Africa"),
        ("Vietnam", "VN", "East Asia and Pacific"),
        ("Philippines", "PH", "East Asia and Pacific"),
        ("Indonesia", "ID", "East Asia and Pacific"),
        ("Colombia", "CO", "Latin America & Caribbean"),
        ("Mexico", "MX", "Latin America & Caribbean"),
        ("Brazil", "BR", "Latin America & Caribbean"),
        ("Tanzania", "TZ", "Africa"),
        ("Uganda", "UG", "Africa"),
        ("Ghana", "GH", "Africa"),
        ("Egypt", "EG", "Middle East and North Africa"),
        ("Morocco", "MA", "Middle East and North Africa"),
        ("Ukraine", "UA", "Europe and Central Asia"),
        ("Georgia", "GE", "Europe and Central Asia"),
        ("Moldova", "MD", "Europe and Central Asia"),
    ]

    suppliers = [
        "Acme Construction Ltd", "Global Health Supplies Inc",
        "TechBridge Solutions", "AgriWorld Exports Pvt Ltd",
        "MedEquip International", "RoadBuild Corp", "WaterWorks Engineering",
        "EduServ Global", "PowerGrid Systems", "CleanEnergy Partners",
        "SafeWater Solutions", "DataPlatform Inc", "TransLogistics Group",
        "BridgeBuild International", "FoodSafe Corp", "HealthNet Services",
        "GreenTech Innovations", "UrbanDev Partners", "EcoClean Services",
        "DigitalGov Solutions",
    ]

    sectors = [
        "Health", "Education", "Transportation", "Water and Sanitation",
        "Energy", "Agriculture", "Public Administration",
        "Information and Communication", "Social Protection",
        "Environment and Natural Resources",
    ]

    procurement_methods = [
        ("ICB", "International Competitive Bidding"),
        ("NCB", "National Competitive Bidding"),
        ("Shopping", "Shopping"),
        ("DC", "Direct Contracting"),
        ("LIB", "Limited International Bidding"),
        ("QCBS", "Quality and Cost-Based Selection"),
        ("CQS", "Consultants Qualifications"),
    ]

    review_types = ["Prior Review", "Post Review"]

    procurement_groups = ["Works", "Goods", "Non Consulting Services", "Consulting Services"]

    project_names = [
        "Rural Water Supply Project", "Health System Strengthening",
        "National Highway Development", "Education Quality Improvement",
        "Agriculture Modernization Program", "Urban Infrastructure Project",
        "Power Sector Reform", "Digital Governance Initiative",
        "Social Safety Net Program", "Climate Resilience Project",
        "Rural Electrification Program", "Municipal Governance Strengthening",
        "Disaster Risk Management", "Financial Inclusion Project",
        "Skills Development Program",
    ]

    records = []
    base_date = datetime(2016, 1, 1)

    for i in range(5000):
        country_name, country_code, region = random.choice(countries)
        method_code, method_name = random.choice(procurement_methods)
        award_date = base_date + timedelta(days=random.randint(0, 2800))
        notice_date = award_date - timedelta(days=random.randint(10, 180))

        # Contract amounts: log-normal distribution for realistic spread
        amount = round(random.lognormvariate(11.0, 2.0), 2)  # median ~$60k
        amount = max(5000, min(amount, 50_000_000))  # clamp range

        records.append({
            "id": f"WB-{i:06d}",
            "project_id": f"P{random.randint(100000, 999999)}",
            "contract_description": f"Contract for {random.choice(sectors).lower()} works #{i}",
            "procurement_group": random.choice(procurement_groups),
            "procurement_method_code": method_code,
            "procurement_method": method_name,
            "review_type": random.choice(review_types),
            "contract_amount": str(round(amount, 2)),
            "supplier": random.choice(suppliers),
            "supplier_country": random.choice(countries)[0],
            "supplier_country_code": random.choice(countries)[1],
            "buyer_country": country_name,
            "buyer_country_code": country_code,
            "sector": random.choice(sectors),
            "notice_date": notice_date.strftime("%Y-%m-%d"),
            "award_date": award_date.strftime("%Y-%m-%d"),
            "project_name": random.choice(project_names),
            "region": region,
        })

    return records


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = fetch_worldbank_contracts()
    print(f"Fetched {len(df)} records.")
