"""
tests/test_ingestion.py
───────────────────────
Unit tests for the ingestion layer.

Validates:
  • API responses are not empty
  • Raw data files are created after ingestion
  • Helper functions work correctly
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.utils import (
    ensure_dir,
    get_project_root,
    get_raw_data_dir,
    save_raw_csv,
    save_raw_json,
    setup_logger,
)


# ──────────────────────────────────────────────────────────────────────────────
# Utility tests
# ──────────────────────────────────────────────────────────────────────────────

class TestUtils:
    """Tests for ingestion.utils helper functions."""

    def test_setup_logger_returns_logger(self):
        """setup_logger should return a logging.Logger instance."""
        import logging
        lgr = setup_logger("test_logger")
        assert isinstance(lgr, logging.Logger)
        assert lgr.name == "test_logger"

    def test_get_project_root_exists(self):
        """get_project_root should return a valid directory."""
        root = get_project_root()
        assert root.exists()
        assert root.is_dir()

    def test_ensure_dir_creates_directory(self, tmp_path):
        """ensure_dir should create a directory if it doesn't exist."""
        new_dir = tmp_path / "test_subdir" / "nested"
        result = ensure_dir(new_dir)
        assert new_dir.exists()
        assert result == new_dir

    def test_save_and_load_json(self, tmp_path):
        """save_raw_json should persist JSON that can be loaded."""
        data = [{"name": "test", "value": 42}]
        filepath = tmp_path / "test.json"
        save_raw_json(data, filepath)
        assert filepath.exists()

        import json
        with open(filepath) as f:
            loaded = json.load(f)
        assert loaded == data

    def test_save_raw_csv(self, tmp_path):
        """save_raw_csv should persist a DataFrame as CSV."""
        df = pd.DataFrame({"col_a": [1, 2, 3], "col_b": ["x", "y", "z"]})
        filepath = tmp_path / "test.csv"
        save_raw_csv(df, filepath)
        assert filepath.exists()

        loaded = pd.read_csv(filepath)
        assert len(loaded) == 3
        assert list(loaded.columns) == ["col_a", "col_b"]


# ──────────────────────────────────────────────────────────────────────────────
# World Bank ingestion tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchWorldBank:
    """Tests for the World Bank procurement ingestion."""

    @patch("ingestion.fetch_worldbank.fetch_with_retry")
    def test_fetch_returns_dataframe(self, mock_fetch):
        """fetch_worldbank_contracts should return a DataFrame."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "procurement": {
                "0": {
                    "id": "WB-001",
                    "project_id": "P12345",
                    "contract_description": "Test contract",
                    "supplier": "Test Supplier Ltd",
                    "supplier_country": "India",
                    "total_contract": "100000",
                },
            },
        }
        mock_fetch.return_value = mock_response

        from ingestion.fetch_worldbank import fetch_worldbank_contracts
        df = fetch_worldbank_contracts(max_pages=1)

        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1
        assert "id" in df.columns

    @patch("ingestion.fetch_worldbank.fetch_with_retry")
    def test_empty_response_uses_fallback(self, mock_fetch):
        """Empty API response should trigger fallback sample data generation."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"procurement": {}}
        mock_fetch.return_value = mock_response

        from ingestion.fetch_worldbank import fetch_worldbank_contracts
        df = fetch_worldbank_contracts(max_pages=1)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5000  # Fallback generates 5000 sample records


# ──────────────────────────────────────────────────────────────────────────────
# OCDS ingestion tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchOCDS:
    """Tests for OCDS ingestion."""

    def test_sample_generation_not_empty(self):
        """Synthetic OCDS sample should produce records."""
        from ingestion.fetch_ocds import _generate_sample_releases
        samples = _generate_sample_releases()
        assert len(samples) > 0
        assert "ocid" in samples[0]
        assert "award_amount" in samples[0]


# ──────────────────────────────────────────────────────────────────────────────
# CPI ingestion tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchCPI:
    """Tests for CPI ingestion."""

    def test_fallback_data_not_empty(self):
        """Built-in CPI fallback data should not be empty."""
        from ingestion.fetch_cpi import _FALLBACK_CPI
        assert len(_FALLBACK_CPI) > 0
        assert "country" in _FALLBACK_CPI[0]
        assert "cpi_score" in _FALLBACK_CPI[0]


# ──────────────────────────────────────────────────────────────────────────────
# GDP ingestion tests
# ──────────────────────────────────────────────────────────────────────────────

class TestFetchGDP:
    """Tests for World Bank GDP ingestion."""

    @patch("ingestion.fetch_gdp.fetch_with_retry")
    def test_gdp_parsing(self, mock_fetch):
        """GDP API response should be parsed correctly."""
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {"page": 1, "pages": 1, "per_page": 300, "total": 1},
            [
                {
                    "country": {"id": "IN", "value": "India"},
                    "countryiso3code": "IND",
                    "indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP"},
                    "date": "2023",
                    "value": 3385090000000,
                },
            ],
        ]
        mock_fetch.return_value = mock_response

        from ingestion.fetch_gdp import fetch_gdp_data
        df = fetch_gdp_data(max_pages=1)

        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 1
        assert "country_iso3" in df.columns
