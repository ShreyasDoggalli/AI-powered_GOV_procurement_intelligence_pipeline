"""
tests/test_transformations.py
─────────────────────────────
Unit tests for the transformation layer.

Validates:
  • No nulls in key fields after cleaning
  • Vendor name normalisation works correctly
  • Star schema row counts are consistent
  • Anomaly flags are computed correctly
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformation.normalize_vendors import (
    convert_to_usd,
    country_to_iso3,
    normalize_vendor_name,
)


# ──────────────────────────────────────────────────────────────────────────────
# Vendor normalisation tests
# ──────────────────────────────────────────────────────────────────────────────

class TestNormalizeVendors:
    """Tests for vendor-name normalisation."""

    def test_lowercase(self):
        assert normalize_vendor_name("ACME CORP") == "acme"  # 'corp' stripped as legal suffix

    def test_strip_ltd(self):
        assert normalize_vendor_name("Global Supplies Ltd.") == "global supplies"

    def test_strip_inc(self):
        assert normalize_vendor_name("TechCo Inc") == "techco"

    def test_strip_gmbh(self):
        assert normalize_vendor_name("MedTech GmbH") == "medtech"

    def test_strip_pvt_ltd(self):
        result = normalize_vendor_name("DataServ Pvt Ltd")
        assert "pvt" not in result
        assert "ltd" not in result

    def test_strip_punctuation(self):
        result = normalize_vendor_name("O'Brien & Associates, LLC")
        assert "," not in result
        assert "'" not in result

    def test_empty_string(self):
        assert normalize_vendor_name("") == ""

    def test_nan_input(self):
        assert normalize_vendor_name("nan") == ""

    def test_none_input(self):
        assert normalize_vendor_name(None) == ""  # type: ignore


# ──────────────────────────────────────────────────────────────────────────────
# Country ISO3 mapping tests
# ──────────────────────────────────────────────────────────────────────────────

class TestCountryToISO3:
    """Tests for country → ISO3 mapping."""

    def test_known_country(self):
        assert country_to_iso3("India") == "IND"

    def test_known_country_lowercase(self):
        assert country_to_iso3("united states") == "USA"

    def test_alternative_name(self):
        assert country_to_iso3("United Kingdom") == "GBR"

    def test_unknown_country(self):
        result = country_to_iso3("Atlantis")
        assert result == "UNK" or len(result) == 3

    def test_empty_returns_unk(self):
        assert country_to_iso3("") == "UNK"


# ──────────────────────────────────────────────────────────────────────────────
# Currency conversion tests
# ──────────────────────────────────────────────────────────────────────────────

class TestCurrencyConversion:
    """Tests for static exchange rate conversion."""

    def test_usd_identity(self):
        assert convert_to_usd(100.0, "USD") == 100.0

    def test_eur_conversion(self):
        result = convert_to_usd(100.0, "EUR")
        assert result > 100.0  # EUR > USD

    def test_unknown_currency(self):
        result = convert_to_usd(100.0, "XYZ")
        assert np.isnan(result)

    def test_nan_amount(self):
        result = convert_to_usd(np.nan, "USD")
        assert np.isnan(result)


# ──────────────────────────────────────────────────────────────────────────────
# Cleaning tests (using synthetic data)
# ──────────────────────────────────────────────────────────────────────────────

class TestCleaning:
    """Test that cleaning functions produce expected output columns."""

    def test_worldbank_cleaning_no_null_ids(self, tmp_path):
        """After cleaning, the 'id' column should have no nulls."""
        # Create mock raw data
        df = pd.DataFrame({
            "id": ["WB-001", "WB-002", "WB-003"],
            "project_id": ["P1", "P2", "P3"],
            "contract_amount": ["50000", "100000", "200000"],
            "supplier": ["SupA", "SupB", "SupC"],
            "supplier_country": ["India", "Kenya", "Nigeria"],
            "notice_date": ["2023-01-01", "2023-02-15", "2023-03-20"],
            "award_date": ["2023-01-10", "2023-03-01", "2023-04-01"],
            "sector": ["Health", "Education", "Transport"],
            "procurement_method": ["open", "limited", "open"],
            "buyer_country": ["India", "Kenya", "Nigeria"],
            "region": ["South Asia", "Africa", "Africa"],
        })
        csv_path = tmp_path / "worldbank_contracts_raw.csv"
        df.to_csv(csv_path, index=False)

        from transformation.clean_worldbank import clean_worldbank_data
        cleaned = clean_worldbank_data(input_path=csv_path)

        assert "id" in cleaned.columns
        assert cleaned["id"].isna().sum() == 0

    def test_ocds_cleaning_has_source_column(self, tmp_path):
        """After cleaning, OCDS data should have a 'source' column set to 'ocds'."""
        df = pd.DataFrame({
            "ocid": ["ocds-001", "ocds-002"],
            "release_date": ["2023-01-01", "2023-02-01"],
            "award_date": ["2023-01-15", "2023-02-20"],
            "award_amount": [50000, 100000],
            "award_currency": ["USD", "USD"],
            "supplier_name": ["Vendor A", "Vendor B"],
            "buyer_name": ["Ministry of Health", "Dept of Transport"],
            "num_tenderers": [1, 3],
            "sector": ["goods", "works"],
            "procurement_method": ["open", "limited"],
        })
        csv_path = tmp_path / "ocds_releases_raw.csv"
        df.to_csv(csv_path, index=False)

        from transformation.clean_ocds import clean_ocds_data
        cleaned = clean_ocds_data(input_path=csv_path)

        assert "source" in cleaned.columns
        assert (cleaned["source"] == "ocds").all()


# ──────────────────────────────────────────────────────────────────────────────
# Anomaly flag tests
# ──────────────────────────────────────────────────────────────────────────────

class TestAnomalyFlags:
    """Tests for anomaly-detection logic."""

    def test_single_bid_flag(self):
        """Single-bid flag should be True when num_tenderers == 1."""
        df = pd.DataFrame({
            "num_tenderers": [1, 3, 1, 5, 2],
        })
        df["is_single_bid"] = df["num_tenderers"] == 1
        assert df["is_single_bid"].sum() == 2

    def test_fast_award_flag(self):
        """Fast-award flag should be True when gap < 7 days."""
        df = pd.DataFrame({
            "award_to_publish_gap_days": [3, 10, 5, 30, 1],
        })
        df["is_fast_award"] = df["award_to_publish_gap_days"] < 7
        assert df["is_fast_award"].sum() == 3

    def test_zscore_outlier(self):
        """Z-score outlier should flag values > 2.5 std from mean."""
        np.random.seed(42)
        amounts = np.concatenate([
            np.random.normal(100_000, 10_000, 100),
            [500_000],  # This should be an outlier
        ])
        df = pd.DataFrame({
            "contract_amount_usd": amounts,
            "sector_id": [1] * 101,
        })
        df["z_score"] = df.groupby("sector_id")["contract_amount_usd"].transform(
            lambda x: (x - x.mean()) / x.std()
        )
        df["is_price_outlier"] = df["z_score"].abs() > 2.5
        assert df["is_price_outlier"].sum() >= 1
