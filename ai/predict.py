"""
ai/predict.py
─────────────
Unified AI inference pipeline — runs all models and LLM analysis.

Skills demonstrated:
  • PyTorch inference
  • TensorFlow inference
  • LLM / GenAI integration
  • Pandas DataFrame merging
"""

import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import (
    get_processed_data_dir,
    load_raw_csv,
    save_raw_csv,
    setup_logger,
)

logger = setup_logger("ai_predict")

MODELS_DIR = PROJECT_ROOT / "models"


def run_ai_predictions(
    df: Optional[pd.DataFrame] = None,
    models_dir: Optional[Path] = None,
    run_llm: bool = True,
) -> pd.DataFrame:
    """
    Run all AI predictions on the fact contracts table.

    Parameters
    ----------
    df : pd.DataFrame, optional
        Fact contracts DataFrame. Loaded from marts if None.
    models_dir : Path, optional
        Directory containing trained models.
    run_llm : bool
        Whether to run LLM analysis (generates report files).

    Returns
    -------
    pd.DataFrame
        Input DataFrame enriched with AI prediction columns.
    """
    marts = get_processed_data_dir("marts")
    if df is None:
        fact_path = marts / "fact_contracts.csv"
        if not fact_path.exists():
            logger.error("No fact_contracts data found. Run the pipeline first.")
            raise FileNotFoundError(f"Missing {fact_path}")
        df = load_raw_csv(fact_path)

    if models_dir is None:
        models_dir = MODELS_DIR

    start = time.time()
    logger.info("Running AI predictions on %d contracts...", len(df))

    # ── 1. PyTorch Anomaly Detection ─────────────────────────────────────
    pt_path = models_dir / "pytorch_autoencoder.pt"
    if pt_path.exists():
        logger.info("Loading PyTorch model...")
        try:
            from ai.pytorch_anomaly_detector import (
                load_model as load_pt,
                detect_anomalies,
            )
            pt_model, pt_meta = load_pt(pt_path)
            df = detect_anomalies(pt_model, df, pt_meta)
            logger.info("PyTorch anomaly detection complete.")
        except Exception as e:
            logger.warning("PyTorch inference failed: %s", e)
    else:
        logger.info("No PyTorch model found at %s. Skipping.", pt_path)

    # ── 2. TensorFlow Risk Scoring ───────────────────────────────────────
    tf_path = models_dir / "tensorflow_risk_scorer"
    if tf_path.exists():
        logger.info("Loading TensorFlow model...")
        try:
            from ai.tensorflow_risk_scorer import (
                load_model as load_tf,
                predict_risk_scores,
            )
            tf_model, tf_meta = load_tf(tf_path)
            df = predict_risk_scores(tf_model, df)
            logger.info("TensorFlow risk scoring complete.")
        except Exception as e:
            logger.warning("TensorFlow inference failed: %s", e)
    else:
        logger.info("No TensorFlow model found at %s. Skipping.", tf_path)

    # ── 3. LLM Analysis ─────────────────────────────────────────────────
    if run_llm:
        logger.info("Running LLM contract analysis...")
        try:
            from ai.llm_contract_analyzer import run_full_analysis
            reports_dir = marts / "ai_reports"
            run_full_analysis(df, output_dir=reports_dir)
            logger.info("LLM analysis complete. Reports saved to %s", reports_dir)
        except Exception as e:
            logger.warning("LLM analysis failed: %s", e)

    # ── Save enriched data ───────────────────────────────────────────────
    output_path = marts / "fact_contracts_ai_enriched.csv"
    save_raw_csv(df, output_path)
    logger.info("AI-enriched data saved → %s", output_path)

    elapsed = time.time() - start
    logger.info("AI predictions complete in %.1f seconds.", elapsed)

    # Summary
    ai_cols = [c for c in df.columns if c.startswith(("ae_", "tf_"))]
    if ai_cols:
        logger.info("AI columns added: %s", ai_cols)

    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = run_ai_predictions()
    print(f"\nAI-enriched DataFrame: {df.shape}")
    ai_cols = [c for c in df.columns if c.startswith(("ae_", "tf_"))]
    if ai_cols:
        print(df[ai_cols].describe())
