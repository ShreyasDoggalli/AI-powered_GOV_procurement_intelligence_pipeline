"""
database/db_connect.py
──────────────────────
Database connection helpers using SQLAlchemy and psycopg2.

Reads credentials from the ``.env`` file and provides reusable
engine / connection factories.
"""

import os
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ingestion.utils import load_env, setup_logger

logger = setup_logger(__name__)


def get_connection_string() -> str:
    """
    Build a PostgreSQL connection string from environment variables.

    Expected env vars: ``DB_HOST``, ``DB_PORT``, ``DB_USER``,
    ``DB_PASSWORD``, ``DB_NAME``.

    Returns
    -------
    str
        SQLAlchemy connection URL.
    """
    load_env()
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    user = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "")
    dbname = os.getenv("DB_NAME", "procurement_intelligence")

    # URL-encode password to handle special characters like @ # etc.
    from urllib.parse import quote_plus
    encoded_password = quote_plus(password)

    return f"postgresql+psycopg2://{user}:{encoded_password}@{host}:{port}/{dbname}"


def get_engine(echo: bool = False) -> Engine:
    """
    Create and return a SQLAlchemy ``Engine``.

    Parameters
    ----------
    echo : bool
        If ``True``, log all SQL statements.

    Returns
    -------
    sqlalchemy.engine.Engine
    """
    conn_str = get_connection_string()
    logger.info("Creating SQLAlchemy engine → %s:****@%s/%s",
                os.getenv("DB_USER", "postgres"),
                os.getenv("DB_HOST", "localhost"),
                os.getenv("DB_NAME", "procurement_intelligence"))
    return create_engine(conn_str, echo=echo, pool_pre_ping=True)


def test_connection() -> bool:
    """
    Verify that the database connection works.

    Returns
    -------
    bool
        ``True`` if the connection succeeded.
    """
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1"))
            result.fetchone()
        logger.info("Database connection test PASSED.")
        return True
    except Exception as exc:
        logger.error("Database connection test FAILED: %s", exc)
        return False


def execute_sql_file(filepath: str, engine: Optional[Engine] = None) -> None:
    """
    Execute a ``.sql`` file against the database.

    Parameters
    ----------
    filepath : str
        Path to the SQL file.
    engine : Engine, optional
        SQLAlchemy engine. Created automatically if not provided.
    """
    if engine is None:
        engine = get_engine()

    logger.info("Executing SQL file: %s", filepath)
    with open(filepath, "r", encoding="utf-8") as fh:
        sql = fh.read()

    with engine.connect() as conn:
        # Split on semicolons to execute each statement
        statements = [s.strip() for s in sql.split(";") if s.strip()]
        for stmt in statements:
            conn.execute(text(stmt))
        conn.commit()
    logger.info("SQL file executed successfully: %s", filepath)
