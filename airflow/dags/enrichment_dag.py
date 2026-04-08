"""
airflow/dags/enrichment_dag.py
──────────────────────────────
Monthly DAG to refresh enrichment data (CPI scores and GDP figures)
and update the ``dim_countries`` dimension table.

Schedule : @monthly
Retries  : 2 per task, 5 min delay
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# ── Ensure project root is on sys.path ────────────────────────────────────────
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Default args ──────────────────────────────────────────────────────────────

default_args = {
    "owner": "procurement_team",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

# ── Task callables ────────────────────────────────────────────────────────────

def _refresh_cpi(**kwargs):
    """Re-fetch CPI data from Transparency International."""
    from ingestion.fetch_cpi import fetch_cpi_data
    df = fetch_cpi_data()
    kwargs["ti"].xcom_push(key="cpi_rows", value=len(df))
    return f"Refreshed CPI data: {len(df)} rows."


def _refresh_gdp(**kwargs):
    """Re-fetch GDP data from World Bank API."""
    from ingestion.fetch_gdp import fetch_gdp_data
    df = fetch_gdp_data()
    kwargs["ti"].xcom_push(key="gdp_rows", value=len(df))
    return f"Refreshed GDP data: {len(df)} rows."


def _update_dim_countries(**kwargs):
    """
    Rebuild dim_countries with latest CPI and GDP data, then
    reload the table into PostgreSQL.
    """
    import numpy as np
    import pandas as pd

    from ingestion.utils import (
        get_processed_data_dir,
        get_raw_data_dir,
        load_raw_csv,
        save_raw_csv,
        setup_logger,
    )
    from database.db_connect import get_engine

    logger = setup_logger("enrichment_dag.update_dim_countries")
    marts = get_processed_data_dir("marts")
    dim_path = marts / "dim_countries.csv"

    if not dim_path.exists():
        logger.warning("dim_countries.csv not found — nothing to update.")
        return "No dim_countries to update."

    dim = load_raw_csv(dim_path)
    dim.columns = [c.strip().lower().replace(" ", "_") for c in dim.columns]

    # ── Merge fresh CPI ──────────────────────────────────────────────────
    cpi_path = get_raw_data_dir("cpi") / "cpi_scores_raw.csv"
    if cpi_path.exists():
        cpi = load_raw_csv(cpi_path)
        cpi.columns = [c.strip().lower().replace(" ", "_") for c in cpi.columns]
        if "iso3" in cpi.columns and "cpi_score" in cpi.columns:
            cpi_latest = (
                cpi.sort_values("year", ascending=False)
                .drop_duplicates("iso3", keep="first")[["iso3", "cpi_score"]]
            )
            dim = dim.drop(columns=["cpi_score"], errors="ignore")
            dim = dim.merge(cpi_latest, on="iso3", how="left")
            logger.info("Updated CPI scores in dim_countries.")

    # ── Merge fresh GDP ──────────────────────────────────────────────────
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
                .rename(columns={iso_col: "iso3"})[["iso3", "gdp_usd"]]
            )
            dim = dim.drop(columns=["gdp_usd"], errors="ignore")
            dim = dim.merge(gdp_latest, on="iso3", how="left")
            logger.info("Updated GDP figures in dim_countries.")

    # ── Save updated CSV ─────────────────────────────────────────────────
    save_raw_csv(dim, dim_path)
    logger.info("Saved updated dim_countries (%d rows).", len(dim))

    # ── Reload into PostgreSQL ────────────────────────────────────────────
    try:
        engine = get_engine()
        dim.to_sql("dim_countries", engine, if_exists="replace", index=False)
        logger.info("Reloaded dim_countries into PostgreSQL.")
    except Exception as exc:
        logger.error("Failed to reload dim_countries into PostgreSQL: %s", exc)

    return f"Updated dim_countries with {len(dim)} rows."


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    dag_id="enrichment_dag",
    description="Monthly refresh of CPI and GDP enrichment data",
    default_args=default_args,
    schedule_interval="@monthly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["procurement", "enrichment"],
) as dag:

    refresh_cpi_task = PythonOperator(
        task_id="refresh_cpi",
        python_callable=_refresh_cpi,
    )

    refresh_gdp_task = PythonOperator(
        task_id="refresh_gdp",
        python_callable=_refresh_gdp,
    )

    update_dim_countries_task = PythonOperator(
        task_id="update_dim_countries",
        python_callable=_update_dim_countries,
    )

    # CPI and GDP refresh can run in parallel, then update dim_countries
    [refresh_cpi_task, refresh_gdp_task] >> update_dim_countries_task
