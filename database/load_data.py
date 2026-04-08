"""
database/load_data.py
─────────────────────
Load star-schema CSVs from ``data/processed/marts/`` into PostgreSQL.

Uses ``pandas.to_sql`` with ``if_exists='replace'`` for idempotent loads.
Dimensions are loaded first (order matters for FK constraints).
"""

from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from database.db_connect import execute_sql_file, get_engine
from ingestion.utils import (
    get_processed_data_dir,
    get_project_root,
    load_raw_csv,
    setup_logger,
)

logger = setup_logger(__name__)

# Load order: dimensions first, then fact
_TABLE_LOAD_ORDER = [
    "dim_vendors",
    "dim_buyers",
    "dim_countries",
    "dim_sectors",
    "dim_date",
    "fact_contracts",
]


def load_all_tables(engine: Optional[Engine] = None) -> None:
    """
    Load all mart CSVs into PostgreSQL.

    Steps:
      1. Execute ``create_tables.sql`` to (re)create the schema.
      2. Load each CSV into its corresponding table.

    Parameters
    ----------
    engine : Engine, optional
        SQLAlchemy engine. Created automatically if not provided.
    """
    if engine is None:
        engine = get_engine()

    # ── 1. Create/recreate schema ─────────────────────────────────────────
    sql_path = get_project_root() / "database" / "create_tables.sql"
    if sql_path.exists():
        logger.info("Creating database schema from %s …", sql_path)
        execute_sql_file(str(sql_path), engine=engine)
    else:
        logger.warning("create_tables.sql not found at %s — skipping DDL.", sql_path)

    # ── 2. Load each table ────────────────────────────────────────────────
    marts = get_processed_data_dir("marts")
    for table_name in _TABLE_LOAD_ORDER:
        csv_path = marts / f"{table_name}.csv"
        if not csv_path.exists():
            logger.warning("CSV not found for %s — skipping.", table_name)
            continue

        _load_table(table_name, csv_path, engine)


def _load_table(
    table_name: str,
    csv_path: Path,
    engine: Engine,
) -> None:
    """
    Load a single CSV into a PostgreSQL table.

    Parameters
    ----------
    table_name : str
        Target table name (must already exist).
    csv_path : Path
        Path to source CSV.
    engine : Engine
        SQLAlchemy engine.
    """
    logger.info("Loading %s from %s …", table_name, csv_path)
    df = load_raw_csv(csv_path)

    # Ensure the ID column is present and typed correctly
    # Only cast to numeric for dimension tables (SERIAL integer PKs),
    # not for fact_contracts which uses VARCHAR contract_id
    id_col = _get_id_column(table_name)
    if id_col and id_col in df.columns and table_name != "fact_contracts":
        df[id_col] = pd.to_numeric(df[id_col], errors="coerce")

    # Drop rows where the primary key is null
    if id_col and id_col in df.columns:
        before = len(df)
        df = df.dropna(subset=[id_col])
        if before - len(df) > 0:
            logger.warning(
                "Dropped %d rows with null PK (%s) in %s.",
                before - len(df), id_col, table_name,
            )

    # Filter DataFrame columns to match the database table schema
    try:
        from sqlalchemy import inspect as sa_inspect
        inspector = sa_inspect(engine)
        db_columns = [col["name"] for col in inspector.get_columns(table_name)]
        csv_cols = set(df.columns)
        extra = csv_cols - set(db_columns)
        if extra:
            logger.info("Trimming %d extra columns not in DB schema: %s", len(extra), extra)
            df = df[[c for c in df.columns if c in db_columns]]
    except Exception:
        pass  # If table doesn't exist yet, let to_sql create it

    # Write to database
    try:
        df.to_sql(
            table_name,
            engine,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=500,
        )
        logger.info(
            "✓ Loaded %d rows into %s.", len(df), table_name
        )
    except Exception as exc:
        logger.error("Failed to load %s: %s", table_name, exc)
        raise


def _get_id_column(table_name: str) -> Optional[str]:
    """Return the primary key column name for a given table."""
    pk_map = {
        "dim_vendors": "vendor_id",
        "dim_buyers": "buyer_id",
        "dim_countries": "country_id",
        "dim_sectors": "sector_id",
        "dim_date": "date_id",
        "fact_contracts": "contract_id",
    }
    return pk_map.get(table_name)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_all_tables()
    print("All tables loaded successfully.")
