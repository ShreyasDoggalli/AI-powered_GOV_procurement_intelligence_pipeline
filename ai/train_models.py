"""
ai/train_models.py
──────────────────
Unified model training entry point for PyTorch and TensorFlow models.

Skills demonstrated:
  • PyTorch model training pipeline
  • TensorFlow model training pipeline
  • NumPy / Pandas data handling
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import get_processed_data_dir, load_raw_csv, setup_logger

logger = setup_logger("train_models")

# Default model save directory
MODELS_DIR = PROJECT_ROOT / "models"


def train_all_models(
    data_path: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    pytorch_epochs: int = 50,
    tensorflow_epochs: int = 50,
) -> dict:
    """
    Train both PyTorch autoencoder and TensorFlow risk scorer.

    Parameters
    ----------
    data_path : Path, optional
        Path to fact_contracts CSV.
    models_dir : Path, optional
        Directory to save trained models.
    pytorch_epochs : int
        Training epochs for PyTorch model.
    tensorflow_epochs : int
        Training epochs for TensorFlow model.

    Returns
    -------
    dict
        Training results with metadata for both models.
    """
    marts = get_processed_data_dir("marts")
    if data_path is None:
        data_path = marts / "fact_contracts.csv"
    if models_dir is None:
        models_dir = MODELS_DIR

    models_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if not data_path.exists():
        logger.warning("No fact_contracts data found at %s. Generating synthetic data...", data_path)
        df = _generate_synthetic_data()
    else:
        df = load_raw_csv(data_path)

    logger.info("Training data: %d rows, %d columns", len(df), len(df.columns))
    results = {}

    # ── 1. PyTorch Autoencoder ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Training PyTorch Autoencoder...")
    logger.info("=" * 60)
    start = time.time()
    try:
        from ai.pytorch_anomaly_detector import (
            train_autoencoder,
            save_model as save_pytorch_model,
        )

        pt_model, pt_meta = train_autoencoder(df, epochs=pytorch_epochs)
        pt_path = models_dir / "pytorch_autoencoder.pt"
        save_pytorch_model(pt_model, pt_meta, pt_path)

        results["pytorch"] = {
            "status": "success",
            "model_path": str(pt_path),
            "final_loss": pt_meta["final_loss"],
            "threshold": pt_meta["threshold"],
            "training_time": round(time.time() - start, 2),
        }
        logger.info("PyTorch training complete in %.1fs", time.time() - start)
    except Exception as e:
        logger.error("PyTorch training failed: %s", e)
        results["pytorch"] = {"status": "failed", "error": str(e)}

    # ── 2. TensorFlow Risk Scorer ─────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Training TensorFlow Risk Scorer...")
    logger.info("=" * 60)
    start = time.time()
    try:
        from ai.tensorflow_risk_scorer import (
            train_risk_model,
            save_model as save_tf_model,
        )

        tf_model, tf_meta = train_risk_model(df, epochs=tensorflow_epochs)
        tf_path = models_dir / "tensorflow_risk_scorer"
        save_tf_model(tf_model, tf_meta, tf_path)

        results["tensorflow"] = {
            "status": "success",
            "model_path": str(tf_path),
            "final_train_loss": tf_meta["final_train_loss"],
            "final_val_loss": tf_meta["final_val_loss"],
            "training_time": round(time.time() - start, 2),
        }
        logger.info("TensorFlow training complete in %.1fs", time.time() - start)
    except Exception as e:
        logger.error("TensorFlow training failed: %s", e)
        results["tensorflow"] = {"status": "failed", "error": str(e)}

    # Save training summary
    summary_path = models_dir / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Training summary saved → %s", summary_path)

    return results


def _generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    """Generate synthetic procurement data for model training demos."""
    import numpy as np

    np.random.seed(42)

    df = pd.DataFrame({
        "contract_amount_usd": np.random.lognormal(11, 2, n_samples),
        "num_tenderers": np.random.randint(1, 15, n_samples),
        "award_to_publish_gap_days": np.random.randint(1, 90, n_samples),
        "sector_id": np.random.randint(1, 10, n_samples),
        "buyer_id": np.random.randint(1, 50, n_samples),
        "vendor_id": np.random.randint(1, 200, n_samples),
        "country_id": np.random.randint(1, 30, n_samples),
    })

    # Generate realistic anomaly flags
    df["is_single_bid"] = df["num_tenderers"] == 1
    df["is_fast_award"] = df["award_to_publish_gap_days"] < 7
    df["is_price_outlier"] = df.groupby("sector_id")["contract_amount_usd"].transform(
        lambda x: ((x - x.mean()) / x.std()).abs() > 2.5
    )
    df["is_vendor_concentrated"] = False
    df["is_contract_splitting"] = False
    df["is_repeat_vendor"] = False

    logger.info("Generated %d synthetic samples for training", n_samples)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = train_all_models()
    print("\nTraining Results:")
    print(json.dumps(results, indent=2))
