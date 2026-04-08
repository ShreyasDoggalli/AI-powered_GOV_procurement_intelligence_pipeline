"""
airflow/dags/procurement_pipeline_dag.py
────────────────────────────────────────
Main weekly ETL DAG for the Government Procurement Intelligence Pipeline.

Task chain:
  fetch_worldbank → fetch_ocds → fetch_cpi → fetch_gdp
      ↓ (all ingestion done)
  clean_and_transform → build_star_schema → load_to_postgres → run_anomaly_flags

Schedule : @weekly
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

def _fetch_worldbank(**kwargs):
    from ingestion.fetch_worldbank import fetch_worldbank_contracts
    df = fetch_worldbank_contracts()
    kwargs["ti"].xcom_push(key="worldbank_rows", value=len(df))
    return f"Fetched {len(df)} World Bank records."


def _fetch_ocds(**kwargs):
    from ingestion.fetch_ocds import fetch_ocds_data
    df = fetch_ocds_data()
    kwargs["ti"].xcom_push(key="ocds_rows", value=len(df))
    return f"Fetched {len(df)} OCDS records."


def _fetch_cpi(**kwargs):
    from ingestion.fetch_cpi import fetch_cpi_data
    df = fetch_cpi_data()
    kwargs["ti"].xcom_push(key="cpi_rows", value=len(df))
    return f"Fetched {len(df)} CPI records."


def _fetch_gdp(**kwargs):
    from ingestion.fetch_gdp import fetch_gdp_data
    df = fetch_gdp_data()
    kwargs["ti"].xcom_push(key="gdp_rows", value=len(df))
    return f"Fetched {len(df)} GDP records."


def _clean_and_transform(**kwargs):
    from transformation.clean_worldbank import clean_worldbank_data
    from transformation.clean_ocds import clean_ocds_data

    wb = clean_worldbank_data()
    ocds = clean_ocds_data()
    total = len(wb) + len(ocds)
    kwargs["ti"].xcom_push(key="staged_rows", value=total)
    return f"Cleaned & staged {total} rows (WB={len(wb)}, OCDS={len(ocds)})."


def _build_star_schema(**kwargs):
    from transformation.build_star_schema import build_star_schema
    tables = build_star_schema()
    summary = {name: len(df) for name, df in tables.items()}
    kwargs["ti"].xcom_push(key="schema_tables", value=summary)
    return f"Built star schema: {summary}"


def _load_to_postgres(**kwargs):
    from database.load_data import load_all_tables
    load_all_tables()
    return "Loaded all tables to PostgreSQL."


def _run_anomaly_flags(**kwargs):
    from transformation.anomaly_flags import run_anomaly_flags
    df = run_anomaly_flags()
    flag_cols = [c for c in df.columns if c.startswith("is_")]
    summary = {col: int(df[col].sum()) for col in flag_cols}
    kwargs["ti"].xcom_push(key="anomaly_summary", value=summary)
    return f"Anomaly flags applied: {summary}"


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    dag_id="procurement_pipeline_dag",
    description="Weekly ETL: ingest → clean → star schema → load → anomaly flags",
    default_args=default_args,
    schedule_interval="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["procurement", "etl", "pipeline"],
) as dag:

    fetch_worldbank_task = PythonOperator(
        task_id="fetch_worldbank",
        python_callable=_fetch_worldbank,
    )

    fetch_ocds_task = PythonOperator(
        task_id="fetch_ocds",
        python_callable=_fetch_ocds,
    )

    fetch_cpi_task = PythonOperator(
        task_id="fetch_cpi",
        python_callable=_fetch_cpi,
    )

    fetch_gdp_task = PythonOperator(
        task_id="fetch_gdp",
        python_callable=_fetch_gdp,
    )

    clean_and_transform_task = PythonOperator(
        task_id="clean_and_transform",
        python_callable=_clean_and_transform,
    )

    build_star_schema_task = PythonOperator(
        task_id="build_star_schema",
        python_callable=_build_star_schema,
    )

    load_to_postgres_task = PythonOperator(
        task_id="load_to_postgres",
        python_callable=_load_to_postgres,
    )

    run_anomaly_flags_task = PythonOperator(
        task_id="run_anomaly_flags",
        python_callable=_run_anomaly_flags,
    )

    # ── Task dependencies ─────────────────────────────────────────────────
    # Ingestion chain (sequential to be kind to APIs)
    fetch_worldbank_task >> fetch_ocds_task >> [fetch_cpi_task, fetch_gdp_task]

    # After all ingestion is done
    [fetch_cpi_task, fetch_gdp_task] >> clean_and_transform_task

    # Downstream pipeline
    (
        clean_and_transform_task
        >> build_star_schema_task
        >> load_to_postgres_task
        >> run_anomaly_flags_task
    )
