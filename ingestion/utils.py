"""
ingestion/utils.py
─────────────────
Shared utilities for the ingestion layer: logging, file I/O, HTTP helpers.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv

# ──────────────────────────────────────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────────────────────────────────────

def load_env() -> None:
    """Load environment variables from the project root .env file."""
    project_root = Path(__file__).resolve().parent.parent
    dotenv_path = project_root / ".env"
    load_dotenv(dotenv_path)


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent


# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

def setup_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Create and return a configured logger.

    Parameters
    ----------
    name : str
        Logger name (typically ``__name__`` of the calling module).
    level : str, optional
        Logging level. Falls back to the ``LOG_LEVEL`` env-var, then ``INFO``.

    Returns
    -------
    logging.Logger
    """
    load_env()
    log_level = level or os.getenv("LOG_LEVEL", "INFO")
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


# ──────────────────────────────────────────────────────────────────────────────
# File I/O helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist, then return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_raw_json(data: Any, filepath: Path) -> None:
    """
    Persist a Python object as pretty-printed JSON.

    Parameters
    ----------
    data : Any
        JSON-serialisable object.
    filepath : Path
        Destination file path.
    """
    ensure_dir(filepath.parent)
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)


def save_raw_csv(df: pd.DataFrame, filepath: Path) -> None:
    """
    Save a DataFrame as a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        Data to save.
    filepath : Path
        Destination file path.
    """
    ensure_dir(filepath.parent)
    df.to_csv(filepath, index=False, encoding="utf-8")


def load_raw_json(filepath: Path) -> Any:
    """Load and return a JSON file as a Python object."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_raw_csv(filepath: Path) -> pd.DataFrame:
    """Load and return a CSV file as a DataFrame."""
    return pd.read_csv(filepath, encoding="utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ──────────────────────────────────────────────────────────────────────────────

def fetch_with_retry(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    max_retries: int = 3,
    backoff_factor: float = 2.0,
    timeout: int = 30,
) -> requests.Response:
    """
    GET *url* with exponential-backoff retries.

    Parameters
    ----------
    url : str
        Target URL.
    params : dict, optional
        Query-string parameters.
    max_retries : int
        Maximum number of attempts.
    backoff_factor : float
        Multiplier for sleep between retries.
    timeout : int
        Request timeout in seconds.

    Returns
    -------
    requests.Response

    Raises
    ------
    requests.exceptions.RequestException
        After all retries are exhausted.
    """
    logger = setup_logger("http_client")
    last_exception: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.debug("GET %s (attempt %d/%d)", url, attempt, max_retries)
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as exc:
            last_exception = exc
            if attempt < max_retries:
                wait = backoff_factor ** attempt
                logger.warning(
                    "Request failed (%s). Retrying in %.1fs …", exc, wait
                )
                time.sleep(wait)
            else:
                logger.error("All %d retries exhausted for %s", max_retries, url)

    raise last_exception  # type: ignore[misc]


def get_raw_data_dir(source: str) -> Path:
    """Return the raw-data directory for a given source name."""
    load_env()
    base = os.getenv("RAW_DATA_DIR", "data/raw")
    return get_project_root() / base / source


def get_processed_data_dir(stage: str) -> Path:
    """Return the processed-data directory for a given stage (staging/marts)."""
    load_env()
    base = os.getenv("PROCESSED_DATA_DIR", "data/processed")
    return get_project_root() / base / stage
