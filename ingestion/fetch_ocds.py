"""
ingestion/fetch_ocds.py
───────────────────────
Fetch Open Contracting Data Standard (OCDS) sample datasets.

OCDS data is typically distributed as bulk JSON packages.  This module
downloads a sample package from the OCDS registry API and persists
the releases locally for downstream processing.

Source: https://data.open-contracting.org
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

DEFAULT_OCDS_API = (
    "https://data.open-contracting.org/api/action/package_search?q=&rows=5"
)


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def fetch_ocds_data() -> pd.DataFrame:
    """
    Download OCDS release packages and flatten them into a DataFrame.

    The function hits the OCDS registry API, iterates over available
    packages, downloads each one, and extracts individual releases.

    Returns
    -------
    pd.DataFrame
        Flattened release-level records.
    """
    load_env()
    api_url = os.getenv("OCDS_SAMPLE_URL", DEFAULT_OCDS_API)
    output_dir = get_raw_data_dir("ocds")

    logger.info("Starting OCDS ingestion from %s …", api_url)

    all_releases: List[Dict[str, Any]] = []

    try:
        response = fetch_with_retry(api_url)
        registry_data = response.json()
    except Exception as exc:
        logger.warning("Failed to fetch OCDS registry index: %s. Will use fallback data.", exc)
        registry_data = {}

    # Navigate the CKAN-style API response
    results = registry_data.get("result", {}).get("results", [])

    if not results:
        logger.warning("No packages found in OCDS registry response.")
        # Fall back to a synthetic sample so downstream code still works
        all_releases = _generate_sample_releases()
    else:
        for idx, package_meta in enumerate(results):
            package_url = package_meta.get("url") or package_meta.get("resources", [{}])[0].get("url", "")
            if not package_url:
                logger.warning("Package %d has no downloadable URL — skipping.", idx)
                continue

            try:
                pkg_resp = fetch_with_retry(package_url, timeout=60)
                package = pkg_resp.json()
            except Exception as exc:
                logger.warning("Could not download package %d (%s): %s", idx, package_url, exc)
                continue

            releases = package.get("releases", [])
            for release in releases:
                flat = _flatten_release(release)
                all_releases.append(flat)

            logger.info(
                "Package %d/%d: extracted %d releases (total=%d)",
                idx + 1, len(results), len(releases), len(all_releases),
            )

    if not all_releases:
        logger.warning("No OCDS releases extracted. Generating sample data.")
        all_releases = _generate_sample_releases()

    # Persist
    save_raw_json(all_releases, output_dir / "ocds_releases_raw.json")
    df = pd.DataFrame(all_releases)
    save_raw_csv(df, output_dir / "ocds_releases_raw.csv")
    logger.info("Saved %d OCDS release records to %s", len(df), output_dir)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _flatten_release(release: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten a single OCDS release into a dict suitable for tabular storage.

    Extracts key fields from nested ``tender``, ``awards``, and ``parties``.
    """
    tender = release.get("tender", {})
    awards = release.get("awards", [])
    parties = release.get("parties", [])

    # Extract first award
    first_award = awards[0] if awards else {}
    award_value = first_award.get("value", {})

    # Extract buyer/supplier from parties by role
    buyer_name, buyer_country = "", ""
    supplier_name, supplier_country = "", ""
    for party in parties:
        roles = party.get("roles", [])
        if "buyer" in roles:
            buyer_name = party.get("name", "")
            buyer_country = (
                party.get("address", {}).get("countryName", "")
            )
        if "supplier" in roles or "tenderer" in roles:
            supplier_name = party.get("name", "")
            supplier_country = (
                party.get("address", {}).get("countryName", "")
            )

    return {
        "ocid": release.get("ocid", ""),
        "release_id": release.get("id", ""),
        "release_date": release.get("date", ""),
        "tag": ",".join(release.get("tag", [])),
        "tender_id": tender.get("id", ""),
        "tender_title": tender.get("title", ""),
        "tender_status": tender.get("status", ""),
        "procurement_method": tender.get("procurementMethod", ""),
        "procurement_method_details": tender.get("procurementMethodDetails", ""),
        "submission_method": ",".join(tender.get("submissionMethod", [])),
        "num_tenderers": tender.get("numberOfTenderers", None),
        "tender_amount": tender.get("value", {}).get("amount", None),
        "tender_currency": tender.get("value", {}).get("currency", ""),
        "award_id": first_award.get("id", ""),
        "award_status": first_award.get("status", ""),
        "award_date": first_award.get("date", ""),
        "award_amount": award_value.get("amount", None),
        "award_currency": award_value.get("currency", ""),
        "buyer_name": buyer_name,
        "buyer_country": buyer_country,
        "supplier_name": supplier_name,
        "supplier_country": supplier_country,
        "sector": tender.get("mainProcurementCategory", ""),
    }


def _generate_sample_releases() -> List[Dict[str, Any]]:
    """
    Generate synthetic OCDS-like sample data for development/testing.

    Returns a list of dicts mimicking flattened OCDS releases so the
    rest of the pipeline has data to work with even when the live API
    is unavailable or empty.
    """
    import random
    from datetime import datetime, timedelta

    logger.info("Generating synthetic OCDS sample data …")

    countries = ["United Kingdom", "Colombia", "Kenya", "Mexico", "Nigeria",
                 "Paraguay", "Moldova", "Ukraine", "Georgia", "Uruguay"]
    methods = ["open", "selective", "limited", "direct"]
    sectors = ["goods", "works", "services", "consultingServices"]
    suppliers = [
        "Acme Corp", "Global Build Ltd", "Tech Solutions Inc",
        "MediSupply GmbH", "AgriTech Pvt Ltd", "ConstructAll SA",
        "DataServ LLC", "EnviroClean Co", "FoodSafe International",
        "TransLogistics Group",
    ]
    buyers = [
        "Ministry of Health", "Ministry of Education",
        "Department of Transport", "Municipal Government",
        "National Water Authority", "Energy Commission",
    ]

    records = []
    base_date = datetime(2018, 1, 1)

    for i in range(500):
        country = random.choice(countries)
        award_date = base_date + timedelta(days=random.randint(0, 2000))
        notice_date = award_date - timedelta(days=random.randint(5, 120))
        records.append({
            "ocid": f"ocds-sample-{i:06d}",
            "release_id": f"rel-{i:06d}",
            "release_date": notice_date.strftime("%Y-%m-%d"),
            "tag": "award",
            "tender_id": f"tender-{i:06d}",
            "tender_title": f"Procurement #{i}",
            "tender_status": "complete",
            "procurement_method": random.choice(methods),
            "procurement_method_details": "",
            "submission_method": "electronicSubmission",
            "num_tenderers": random.choice([1, 1, 2, 3, 4, 5, 6, 8, 10]),
            "tender_amount": round(random.uniform(5_000, 5_000_000), 2),
            "tender_currency": "USD",
            "award_id": f"award-{i:06d}",
            "award_status": "active",
            "award_date": award_date.strftime("%Y-%m-%d"),
            "award_amount": round(random.uniform(5_000, 5_000_000), 2),
            "award_currency": "USD",
            "buyer_name": random.choice(buyers),
            "buyer_country": country,
            "supplier_name": random.choice(suppliers),
            "supplier_country": random.choice(countries),
            "sector": random.choice(sectors),
        })

    return records


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = fetch_ocds_data()
    print(f"Fetched {len(df)} OCDS release records.")
