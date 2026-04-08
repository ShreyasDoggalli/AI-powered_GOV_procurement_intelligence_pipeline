"""
ai/tensorflow_risk_scorer.py
─────────────────────────────
TensorFlow / Keras DNN for contract risk scoring.

Skills demonstrated:
  • TensorFlow / Keras (Sequential model, callbacks, training)
  • NumPy (array operations, feature engineering)
  • Pandas (DataFrame manipulation)

The model learns to predict a risk score (0–1) for each contract based on
its numeric features. Training labels are derived from the existing rule-based
anomaly flags (is_single_bid, is_price_outlier, etc.).
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import setup_logger

logger = setup_logger("tensorflow_risk_scorer")

# Lazy import TensorFlow to keep module importable even without TF installed
_tf = None
_keras = None


def _import_tf():
    """Lazy-import TensorFlow and Keras."""
    global _tf, _keras
    if _tf is None:
        import os
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # suppress TF info logs
        import tensorflow as tf
        _tf = tf
        _keras = tf.keras
    return _tf, _keras


# ──────────────────────────────────────────────────────────────────────────────
# Feature configuration
# ──────────────────────────────────────────────────────────────────────────────

FEATURE_COLUMNS = [
    "contract_amount_usd",
    "num_tenderers",
    "award_to_publish_gap_days",
]

FLAG_COLUMNS = [
    "is_single_bid",
    "is_fast_award",
    "is_price_outlier",
    "is_vendor_concentrated",
    "is_contract_splitting",
    "is_repeat_vendor",
]


# ──────────────────────────────────────────────────────────────────────────────
# Data preparation
# ──────────────────────────────────────────────────────────────────────────────

def _prepare_training_data(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare features (X) and labels (y) for the risk scoring model.

    Labels are computed as the mean of available anomaly flag columns,
    giving a continuous risk score between 0 and 1.

    Returns
    -------
    X_train, X_val, y_train, y_val : np.ndarray
        80/20 train/validation split.
    """
    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    available_flags = [c for c in FLAG_COLUMNS if c in df.columns]

    if not available_features:
        raise ValueError(f"No feature columns found. Expected: {FEATURE_COLUMNS}")

    X = df[available_features].copy()
    for col in available_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].median())

    X_arr = X.values.astype(np.float32)

    # Z-score normalisation
    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0)
    stds[stds == 0] = 1.0
    X_arr = (X_arr - means) / stds

    # Create labels from anomaly flags
    if available_flags:
        flag_df = df[available_flags].copy()
        for col in available_flags:
            flag_df[col] = flag_df[col].astype(float)
        y = flag_df.mean(axis=1).values.astype(np.float32)
    else:
        # If no flags, create synthetic labels based on outlier scores
        z_scores = np.abs(X_arr)
        y = np.clip(np.mean(z_scores, axis=1) / 3.0, 0, 1).astype(np.float32)

    # 80/20 split
    n = len(X_arr)
    split_idx = int(0.8 * n)
    indices = np.random.permutation(n)

    X_train = X_arr[indices[:split_idx]]
    X_val = X_arr[indices[split_idx:]]
    y_train = y[indices[:split_idx]]
    y_val = y[indices[split_idx:]]

    return X_train, X_val, y_train, y_val


# ──────────────────────────────────────────────────────────────────────────────
# Model architecture
# ──────────────────────────────────────────────────────────────────────────────

def build_risk_model(input_dim: int) -> "tf.keras.Model":
    """
    Build a Keras Sequential DNN for risk scoring.

    Architecture:
        Input(N) → Dense(128, relu) → Dropout(0.3) → BatchNorm
                 → Dense(64, relu)  → Dropout(0.2) → BatchNorm
                 → Dense(32, relu)  → Dropout(0.1)
                 → Dense(1, sigmoid)  ← risk score ∈ [0, 1]

    Parameters
    ----------
    input_dim : int
        Number of input features.

    Returns
    -------
    tf.keras.Model
        Compiled Keras model.
    """
    tf, keras = _import_tf()

    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),

        keras.layers.Dense(128, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.3),
        keras.layers.BatchNormalization(),

        keras.layers.Dense(64, activation="relu",
                           kernel_regularizer=keras.regularizers.l2(0.001)),
        keras.layers.Dropout(0.2),
        keras.layers.BatchNormalization(),

        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(0.1),

        keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["mae", "AUC"],
    )

    return model


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_risk_model(
    df: pd.DataFrame,
    epochs: int = 50,
    batch_size: int = 64,
) -> Tuple["tf.keras.Model", dict]:
    """
    Train the risk scoring model on procurement data.

    Parameters
    ----------
    df : pd.DataFrame
        Fact table with numeric features and optional anomaly flag columns.
    epochs : int
        Training epochs.
    batch_size : int
        Mini-batch size.

    Returns
    -------
    model : tf.keras.Model
        Trained Keras model.
    metadata : dict
        Training metadata (history, input_dim, metrics).
    """
    tf, keras = _import_tf()

    X_train, X_val, y_train, y_val = _prepare_training_data(df)
    input_dim = X_train.shape[1]
    logger.info(
        "Training TF risk model: %d train, %d val, %d features",
        len(X_train), len(X_val), input_dim,
    )

    model = build_risk_model(input_dim)
    model.summary(print_fn=logger.info)

    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
        ),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    # Evaluate
    val_metrics = model.evaluate(X_val, y_val, verbose=0)
    metric_names = model.metrics_names
    logger.info("Validation metrics:")
    for name, value in zip(metric_names, val_metrics):
        logger.info("  %s: %.4f", name, value)

    metadata = {
        "input_dim": input_dim,
        "epochs_trained": len(history.history["loss"]),
        "final_train_loss": float(history.history["loss"][-1]),
        "final_val_loss": float(history.history["val_loss"][-1]),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }

    return model, metadata


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────

def predict_risk_scores(
    model: "tf.keras.Model",
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Predict risk scores for procurement contracts.

    Parameters
    ----------
    model : tf.keras.Model
        Trained risk scoring model.
    df : pd.DataFrame
        Fact table with numeric features.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with added columns:
        - ``tf_risk_score`` — predicted risk (0–1)
        - ``tf_risk_level`` — categorical: LOW / MEDIUM / HIGH / CRITICAL
    """
    available_features = [c for c in FEATURE_COLUMNS if c in df.columns]

    X = df[available_features].copy()
    for col in available_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        X[col] = X[col].fillna(X[col].median())

    X_arr = X.values.astype(np.float32)

    # Normalise
    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0)
    stds[stds == 0] = 1.0
    X_arr = (X_arr - means) / stds

    # Predict
    scores = model.predict(X_arr, verbose=0).flatten()

    df = df.copy()
    df["tf_risk_score"] = scores

    # Categorise risk levels
    conditions = [
        scores < 0.25,
        scores < 0.50,
        scores < 0.75,
    ]
    choices = ["LOW", "MEDIUM", "HIGH"]
    df["tf_risk_level"] = np.select(conditions, choices, default="CRITICAL")

    # Log summary
    for level in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
        count = (df["tf_risk_level"] == level).sum()
        logger.info("  %s risk: %d contracts (%.1f%%)", level, count, 100 * count / max(len(df), 1))

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Model persistence
# ──────────────────────────────────────────────────────────────────────────────

def save_model(model: "tf.keras.Model", metadata: dict, path: Path) -> None:
    """Save the trained Keras model and metadata."""
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path / "risk_model.keras"))

    with open(path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("TensorFlow model saved → %s", path)


def load_model(path: Path) -> Tuple["tf.keras.Model", dict]:
    """Load a trained Keras model from disk."""
    import json

    tf, keras = _import_tf()

    model = keras.models.load_model(str(path / "risk_model.keras"))

    with open(path / "metadata.json") as f:
        metadata = json.load(f)

    logger.info("TensorFlow model loaded ← %s", path)
    return model, metadata


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.utils import get_processed_data_dir, load_raw_csv

    marts = get_processed_data_dir("marts")
    fact_path = marts / "fact_contracts.csv"

    if fact_path.exists():
        df = load_raw_csv(fact_path)
        model, meta = train_risk_model(df, epochs=30)
        result = predict_risk_scores(model, df)
        print("\nRisk Score Distribution:")
        print(result["tf_risk_score"].describe())
        print("\nRisk Levels:")
        print(result["tf_risk_level"].value_counts())
    else:
        print(f"No data found at {fact_path}. Run the pipeline first.")
