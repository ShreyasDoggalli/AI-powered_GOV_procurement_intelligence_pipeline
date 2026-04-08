"""
transformation/normalize_vendors.py
────────────────────────────────────
Vendor-name normalisation, country ISO3 mapping, and currency conversion.

Responsibilities:
  • Lowercase and strip whitespace
  • Remove legal suffixes (Ltd, Inc, GmbH, Pvt, etc.)
  • Strip punctuation
  • Map country names → ISO3 codes
  • Static exchange-rate lookup for USD conversion
"""

import re
from typing import Dict, Optional

import numpy as np
import pandas as pd

from ingestion.utils import setup_logger

logger = setup_logger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Legal-suffix patterns to strip
# ──────────────────────────────────────────────────────────────────────────────

_LEGAL_SUFFIXES = re.compile(
    r"\b("
    r"ltd\.?|limited|inc\.?|incorporated|corp\.?|corporation|"
    r"gmbh|ag|sa|s\.a\.?|s\.r\.l\.?|srl|"
    r"pvt\.?\s*ltd\.?|private\s+limited|"
    r"llc|llp|plc|co\.?|company|"
    r"pty\.?\s*ltd\.?|bv|b\.v\.?|nv|n\.v\.?"
    r")\s*$",
    flags=re.IGNORECASE,
)

_PUNCTUATION = re.compile(r"[^\w\s]")


# ──────────────────────────────────────────────────────────────────────────────
# Country → ISO3 mapping (curated subset + pycountry fallback)
# ──────────────────────────────────────────────────────────────────────────────

_COUNTRY_ISO3_MAP: Dict[str, str] = {
    "united states": "USA", "united states of america": "USA",
    "united kingdom": "GBR", "great britain": "GBR",
    "china": "CHN", "india": "IND", "brazil": "BRA",
    "germany": "DEU", "france": "FRA", "japan": "JPN",
    "italy": "ITA", "south korea": "KOR", "korea": "KOR",
    "russia": "RUS", "russian federation": "RUS",
    "mexico": "MEX", "colombia": "COL", "kenya": "KEN",
    "nigeria": "NGA", "south africa": "ZAF",
    "paraguay": "PRY", "moldova": "MDA", "ukraine": "UKR",
    "georgia": "GEO", "uruguay": "URY",
    "denmark": "DNK", "finland": "FIN", "norway": "NOR",
    "sweden": "SWE", "switzerland": "CHE", "netherlands": "NLD",
    "new zealand": "NZL", "singapore": "SGP", "chile": "CHL",
    "argentina": "ARG", "peru": "PER", "indonesia": "IDN",
    "philippines": "PHL", "egypt": "EGY", "turkey": "TUR",
    "pakistan": "PAK", "bangladesh": "BGD", "ireland": "IRL",
    "luxembourg": "LUX",
}


def country_to_iso3(country_name: str) -> str:
    """
    Map a country name to its ISO3 code.

    Uses a curated lookup table first, then falls back to ``pycountry``.

    Parameters
    ----------
    country_name : str
        Human-readable country name.

    Returns
    -------
    str
        ISO 3166-1 alpha-3 code, or ``"UNK"`` if unresolvable.
    """
    if not country_name or country_name.lower() in ("nan", "none", ""):
        return "UNK"

    key = country_name.strip().lower()
    if key in _COUNTRY_ISO3_MAP:
        return _COUNTRY_ISO3_MAP[key]

    # Fallback: try pycountry
    try:
        import pycountry

        match = pycountry.countries.search_fuzzy(country_name)
        if match:
            return match[0].alpha_3
    except Exception:
        pass

    return "UNK"


# ──────────────────────────────────────────────────────────────────────────────
# Static exchange-rate table (→ USD)
# ──────────────────────────────────────────────────────────────────────────────

EXCHANGE_RATES_TO_USD: Dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.10,
    "GBP": 1.27,
    "JPY": 0.0067,
    "CNY": 0.14,
    "INR": 0.012,
    "BRL": 0.20,
    "MXN": 0.058,
    "KES": 0.0065,
    "NGN": 0.00065,
    "ZAR": 0.053,
    "COP": 0.00025,
    "PYG": 0.00014,
    "MDL": 0.056,
    "UAH": 0.027,
    "GEL": 0.37,
    "UYU": 0.025,
    "ARS": 0.0012,
    "PEN": 0.27,
    "IDR": 0.000064,
    "PHP": 0.018,
    "EGP": 0.032,
    "TRY": 0.034,
    "PKR": 0.0036,
    "BDT": 0.0091,
    "CHF": 1.13,
    "SEK": 0.096,
    "NOK": 0.095,
    "DKK": 0.15,
    "NZD": 0.62,
    "SGD": 0.74,
    "CLP": 0.0011,
    "KRW": 0.00076,
    "RUB": 0.011,
    "CAD": 0.74,
    "AUD": 0.65,
}


def convert_to_usd(
    amount: float,
    currency: str,
    rates: Optional[Dict[str, float]] = None,
) -> float:
    """
    Convert an amount to USD using a static exchange-rate table.

    Parameters
    ----------
    amount : float
        Monetary amount in the source currency.
    currency : str
        ISO 4217 currency code.
    rates : dict, optional
        Custom exchange-rate table. Defaults to the built-in table.

    Returns
    -------
    float
        Amount in USD (``NaN`` if the currency is unknown).
    """
    if pd.isna(amount):
        return np.nan
    rates = rates or EXCHANGE_RATES_TO_USD
    code = str(currency).upper().strip()
    rate = rates.get(code)
    if rate is None:
        return np.nan
    return round(amount * rate, 2)


# ──────────────────────────────────────────────────────────────────────────────
# Vendor-name normalisation
# ──────────────────────────────────────────────────────────────────────────────

def normalize_vendor_name(name: str) -> str:
    """
    Normalise a vendor name for deduplication.

    Steps:
      1. Lowercase
      2. Strip leading/trailing whitespace
      3. Remove legal suffixes (Ltd, Inc, …)
      4. Remove remaining punctuation
      5. Collapse whitespace

    Parameters
    ----------
    name : str
        Raw vendor name.

    Returns
    -------
    str
        Normalised vendor name.
    """
    if not name or str(name).lower() in ("nan", "none", ""):
        return ""
    text = str(name).lower().strip()
    text = _LEGAL_SUFFIXES.sub("", text).strip()
    text = _PUNCTUATION.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ──────────────────────────────────────────────────────────────────────────────
# DataFrame-level helpers
# ──────────────────────────────────────────────────────────────────────────────

def normalize_vendor_column(df: pd.DataFrame, col: str = "supplier") -> pd.DataFrame:
    """
    Add a ``vendor_name_normalized`` column derived from *col*.

    Parameters
    ----------
    df : pd.DataFrame
    col : str
        Column containing raw vendor names.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with the new column appended.
    """
    logger.info("Normalising vendor names from column '%s' …", col)
    df["vendor_name_normalized"] = df[col].apply(normalize_vendor_name)
    return df


def add_iso3_column(
    df: pd.DataFrame,
    country_col: str = "supplier_country",
    target_col: str = "vendor_iso3",
) -> pd.DataFrame:
    """
    Add an ISO3 column derived from a country-name column.

    Parameters
    ----------
    df : pd.DataFrame
    country_col : str
        Source column with country names.
    target_col : str
        New column for ISO3 codes.

    Returns
    -------
    pd.DataFrame
    """
    logger.info("Mapping '%s' → ISO3 codes …", country_col)
    df[target_col] = df[country_col].apply(country_to_iso3)
    return df


def add_contract_amount_usd(
    df: pd.DataFrame,
    amount_col: str = "contract_amount",
    currency_col: str = "contract_currency",
) -> pd.DataFrame:
    """
    Add a ``contract_amount_usd`` column.

    If *currency_col* does not exist, assume amounts are already in USD.

    Parameters
    ----------
    df : pd.DataFrame
    amount_col : str
    currency_col : str

    Returns
    -------
    pd.DataFrame
    """
    if currency_col in df.columns:
        logger.info("Converting %s to USD using static exchange rates …", amount_col)
        df["contract_amount_usd"] = df.apply(
            lambda row: convert_to_usd(row[amount_col], row[currency_col]),
            axis=1,
        )
    else:
        logger.info("No currency column found — assuming USD.")
        df["contract_amount_usd"] = df[amount_col]
    return df
