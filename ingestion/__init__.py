"""
ingestion — Data-ingestion sub-package.

Provides fetch functions for all four data sources:
  • World Bank Procurement contracts
  • OCDS (Open Contracting Data Standard)
  • Transparency International CPI scores
  • World Bank GDP indicator
"""

from ingestion.fetch_worldbank import fetch_worldbank_contracts
from ingestion.fetch_ocds import fetch_ocds_data
from ingestion.fetch_cpi import fetch_cpi_data
from ingestion.fetch_gdp import fetch_gdp_data

__all__ = [
    "fetch_worldbank_contracts",
    "fetch_ocds_data",
    "fetch_cpi_data",
    "fetch_gdp_data",
]
