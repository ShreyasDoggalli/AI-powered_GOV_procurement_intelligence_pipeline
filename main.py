#!/usr/bin/env python3
"""
main.py
───────
CLI entry-point for the Government Procurement Intelligence Pipeline.

Usage:
  python main.py                  # Run the full pipeline
  python main.py --step ingest    # Run only ingestion
  python main.py --step transform # Run only transformation
  python main.py --step load      # Run only database load
  python main.py --step anomaly   # Run only anomaly detection
  python main.py --step dashboard # Launch the Dash dashboard
"""

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import setup_logger

logger = setup_logger("main")


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline steps
# ──────────────────────────────────────────────────────────────────────────────

def step_ingest() -> None:
    """Run all data ingestion tasks."""
    logger.info("=" * 60)
    logger.info("STEP 1: DATA INGESTION")
    logger.info("=" * 60)

    from ingestion.fetch_worldbank import fetch_worldbank_contracts
    from ingestion.fetch_ocds import fetch_ocds_data
    from ingestion.fetch_cpi import fetch_cpi_data
    from ingestion.fetch_gdp import fetch_gdp_data

    wb_df = fetch_worldbank_contracts()
    logger.info("World Bank contracts: %d records", len(wb_df))

    ocds_df = fetch_ocds_data()
    logger.info("OCDS releases: %d records", len(ocds_df))

    cpi_df = fetch_cpi_data()
    logger.info("CPI scores: %d records", len(cpi_df))

    gdp_df = fetch_gdp_data()
    logger.info("GDP data: %d records", len(gdp_df))

    total = len(wb_df) + len(ocds_df) + len(cpi_df) + len(gdp_df)
    logger.info("Total ingested records: %d", total)


def step_transform() -> None:
    """Run cleaning and star-schema transformation."""
    logger.info("=" * 60)
    logger.info("STEP 2: TRANSFORMATION")
    logger.info("=" * 60)

    from transformation.clean_worldbank import clean_worldbank_data
    from transformation.clean_ocds import clean_ocds_data
    from transformation.build_star_schema import build_star_schema

    wb = clean_worldbank_data()
    logger.info("Cleaned World Bank: %d rows", len(wb))

    ocds = clean_ocds_data()
    logger.info("Cleaned OCDS: %d rows", len(ocds))

    tables = build_star_schema()
    for name, df in tables.items():
        logger.info("  %s: %d rows", name, len(df))


def step_load() -> None:
    """Load star-schema data into PostgreSQL."""
    logger.info("=" * 60)
    logger.info("STEP 3: DATABASE LOAD")
    logger.info("=" * 60)

    from database.db_connect import test_connection
    from database.load_data import load_all_tables

    if not test_connection():
        logger.error("Cannot connect to database. Check .env credentials.")
        logger.info("Skipping database load. Data is available as CSVs in data/processed/marts/")
        return

    load_all_tables()
    logger.info("All tables loaded to PostgreSQL.")


def step_anomaly() -> None:
    """Run anomaly detection on fact_contracts."""
    logger.info("=" * 60)
    logger.info("STEP 4: ANOMALY DETECTION")
    logger.info("=" * 60)

    from transformation.anomaly_flags import run_anomaly_flags

    df = run_anomaly_flags()
    flag_cols = [c for c in df.columns if c.startswith("is_")]
    for col in flag_cols:
        count = int(df[col].sum())
        pct = 100 * count / max(len(df), 1)
        logger.info("  %s: %d (%.1f%%)", col, count, pct)


def step_ai_train() -> None:
    """Train PyTorch autoencoder and TensorFlow risk scorer."""
    logger.info("=" * 60)
    logger.info("STEP 5: AI MODEL TRAINING (PyTorch + TensorFlow)")
    logger.info("=" * 60)

    from ai.train_models import train_all_models

    results = train_all_models()
    for framework, meta in results.items():
        status = meta.get("status", "unknown")
        logger.info("  %s: %s", framework, status)


def step_ai_predict() -> None:
    """Run AI inference: autoencoder anomalies + risk scoring + LLM analysis."""
    logger.info("=" * 60)
    logger.info("STEP 6: AI PREDICTIONS & LLM ANALYSIS")
    logger.info("=" * 60)

    from ai.predict import run_ai_predictions

    df = run_ai_predictions()
    ai_cols = [c for c in df.columns if c.startswith(("ae_", "tf_"))]
    logger.info("AI-enriched columns: %s", ai_cols)
    logger.info("Total contracts scored: %d", len(df))


def step_ai_analyze() -> None:
    """Run LLM-powered contract analysis and insight generation."""
    logger.info("=" * 60)
    logger.info("STEP 7: LLM CONTRACT ANALYSIS & GenAI INSIGHTS")
    logger.info("=" * 60)

    from ai.llm_contract_analyzer import run_full_analysis
    from ingestion.utils import get_processed_data_dir, load_raw_csv

    marts = get_processed_data_dir("marts")
    fact_path = marts / "fact_contracts.csv"
    if fact_path.exists():
        df = load_raw_csv(fact_path)
    else:
        import numpy as np
        logger.warning("No data found. Using synthetic demo data.")
        df = _synthetic_demo_data()

    results = run_full_analysis(df, output_dir=marts / "ai_reports")
    for name in results:
        logger.info("  Generated: %s", name)


def step_code_quality() -> None:
    """Run AI-assisted code quality analysis on the project."""
    logger.info("=" * 60)
    logger.info("CODE QUALITY ANALYSIS (AST + AI-assisted)")
    logger.info("=" * 60)

    from ai.code_analyzer import analyze_project

    results = analyze_project()
    logger.info("Files analyzed: %d", results["files_analyzed"])
    logger.info("Total LOC: %d", results["total_lines_of_code"])
    logger.info("Total issues: %d", results["total_issues"])
    logger.info("Avg quality score: %.1f/100", results["average_quality_score"])


def step_dashboard() -> None:
    """Launch the Plotly Dash dashboard."""
    logger.info("=" * 60)
    logger.info("LAUNCHING DASHBOARD")
    logger.info("=" * 60)

    from dashboard.app import app
    app.run(debug=True, host="0.0.0.0", port=8050)


def _synthetic_demo_data():
    """Generate synthetic demo data for LLM analysis."""
    import numpy as np
    import pandas as pd
    np.random.seed(42)
    return pd.DataFrame({
        "contract_amount_usd": np.random.lognormal(11, 2, 500),
        "num_tenderers": np.random.randint(1, 10, 500),
        "award_to_publish_gap_days": np.random.randint(1, 60, 500),
        "is_single_bid": np.random.choice([True, False], 500, p=[0.3, 0.7]),
        "is_fast_award": np.random.choice([True, False], 500, p=[0.2, 0.8]),
        "is_price_outlier": np.random.choice([True, False], 500, p=[0.05, 0.95]),
        "is_vendor_concentrated": np.random.choice([True, False], 500, p=[0.15, 0.85]),
        "is_contract_splitting": np.random.choice([True, False], 500, p=[0.1, 0.9]),
        "is_repeat_vendor": np.random.choice([True, False], 500, p=[0.2, 0.8]),
    })


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_full_pipeline() -> None:
    """Execute all pipeline steps sequentially."""
    start = time.time()
    logger.info("🚀 Starting Government Procurement Intelligence Pipeline")

    step_ingest()
    step_transform()
    step_anomaly()

    # Database load is optional — will skip if DB isn't configured
    try:
        step_load()
    except Exception as exc:
        logger.warning("Database load skipped: %s", exc)
        logger.info("Data is available as CSVs in data/processed/marts/")

    # AI steps — optional, skip gracefully if dependencies missing
    try:
        step_ai_train()
        step_ai_predict()
    except Exception as exc:
        logger.warning("AI steps skipped: %s", exc)
        logger.info("Install torch & tensorflow to enable AI features.")

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info("✅ Pipeline complete in %.1f seconds.", elapsed)
    logger.info("=" * 60)
    logger.info("Next steps:")
    logger.info("  • Run the dashboard:   python main.py --step dashboard")
    logger.info("  • AI analysis:         python main.py --step ai-analyze")
    logger.info("  • Code quality:        python main.py --step code-quality")
    logger.info("  • Open notebooks:      jupyter notebook notebooks/")
    logger.info("  • Review data:         ls data/processed/marts/")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Parse CLI arguments and dispatch to the appropriate step."""
    parser = argparse.ArgumentParser(
        description="Government Procurement Intelligence Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Steps:
  ingest     Fetch data from all 4 sources
  transform  Clean data and build star schema
  load       Load star schema into PostgreSQL
  anomaly    Run anomaly detection flags
  dashboard  Launch the Plotly Dash dashboard
  all        Run the full pipeline (default)
        """,
    )
    parser.add_argument(
        "--step",
        choices=[
            "ingest", "transform", "load", "anomaly",
            "ai-train", "ai-predict", "ai-analyze", "code-quality",
            "dashboard", "all",
        ],
        default="all",
        help="Pipeline step to run (default: all)",
    )

    args = parser.parse_args()

    step_map = {
        "ingest": step_ingest,
        "transform": step_transform,
        "load": step_load,
        "anomaly": step_anomaly,
        "ai-train": step_ai_train,
        "ai-predict": step_ai_predict,
        "ai-analyze": step_ai_analyze,
        "code-quality": step_code_quality,
        "dashboard": step_dashboard,
        "all": run_full_pipeline,
    }

    step_map[args.step]()


if __name__ == "__main__":
    main()
