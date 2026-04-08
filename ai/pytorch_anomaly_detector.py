"""
ai/pytorch_anomaly_detector.py
──────────────────────────────
PyTorch autoencoder for unsupervised anomaly detection on procurement contracts.

Skills demonstrated:
  • PyTorch (nn.Module, DataLoader, training loop, GPU support)
  • NumPy (feature scaling, threshold computation)
  • Pandas (DataFrame manipulation)

Architecture:
  Input(N) → Dense(64) → ReLU → Dense(32) → ReLU → Dense(16)  ← bottleneck
           → Dense(32) → ReLU → Dense(64) → ReLU → Output(N)

Anomalies are detected via reconstruction error: contracts that the autoencoder
cannot reconstruct well are flagged as anomalous.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import setup_logger

logger = setup_logger("pytorch_anomaly_detector")

# ──────────────────────────────────────────────────────────────────────────────
# Feature configuration
# ──────────────────────────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "contract_amount_usd",
    "num_tenderers",
    "award_to_publish_gap_days",
]

# ──────────────────────────────────────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────────────────────────────────────

class ProcurementAutoencoder(nn.Module):
    """
    Symmetric autoencoder for procurement contract anomaly detection.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    latent_dim : int
        Size of the bottleneck layer.
    """

    def __init__(self, input_dim: int, latent_dim: int = 16):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, latent_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode then decode."""
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Return the latent (bottleneck) representation."""
        return self.encoder(x)


# ──────────────────────────────────────────────────────────────────────────────
# Data preparation
# ──────────────────────────────────────────────────────────────────────────────

def _prepare_features(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract numeric features, impute NaNs, and z-score normalise.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled feature matrix.
    means : np.ndarray
        Column means (for inverse transform).
    stds : np.ndarray
        Column standard deviations (for inverse transform).
    """
    features = features or NUMERIC_FEATURES
    available = [f for f in features if f in df.columns]
    if not available:
        raise ValueError(f"None of {features} found in DataFrame columns: {list(df.columns)}")

    X = df[available].copy()

    # Impute missing values with column median (NumPy)
    for col in available:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        median_val = np.nanmedian(X[col].values)
        X[col] = X[col].fillna(median_val)

    X_arr = X.values.astype(np.float32)

    # Z-score normalisation (NumPy)
    means = np.mean(X_arr, axis=0)
    stds = np.std(X_arr, axis=0)
    stds[stds == 0] = 1.0  # avoid division by zero
    X_scaled = (X_arr - means) / stds

    return X_scaled, means, stds


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_autoencoder(
    df: pd.DataFrame,
    features: list[str] | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    latent_dim: int = 16,
    device: Optional[str] = None,
) -> Tuple["ProcurementAutoencoder", dict]:
    """
    Train the autoencoder on procurement contract features.

    Parameters
    ----------
    df : pd.DataFrame
        Fact table with numeric columns.
    features : list[str], optional
        Feature columns to use.
    epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        Adam optimiser learning rate.
    latent_dim : int
        Bottleneck layer size.
    device : str, optional
        'cuda', 'mps', or 'cpu'. Auto-detected if None.

    Returns
    -------
    model : ProcurementAutoencoder
        Trained model.
    metadata : dict
        Training metadata (loss history, means, stds, threshold).
    """
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    logger.info("Using device: %s", device)

    # Prepare data
    X_scaled, means, stds = _prepare_features(df, features)
    input_dim = X_scaled.shape[1]
    logger.info("Training autoencoder: %d samples, %d features", len(X_scaled), input_dim)

    # DataLoader
    tensor_data = torch.FloatTensor(X_scaled)
    dataset = TensorDataset(tensor_data, tensor_data)  # input == target
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Model, loss, optimiser
    model = ProcurementAutoencoder(input_dim, latent_dim).to(device)
    criterion = nn.MSELoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    loss_history = []
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_y)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            epoch_loss += loss.item() * len(batch_x)

        avg_loss = epoch_loss / len(X_scaled)
        loss_history.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            logger.info("  Epoch %3d/%d — loss: %.6f", epoch, epochs, avg_loss)

    # Compute anomaly threshold (mean + 2*std of reconstruction errors)
    model.eval()
    with torch.no_grad():
        all_data = torch.FloatTensor(X_scaled).to(device)
        recon = model(all_data).cpu().numpy()
        errors = np.mean((X_scaled - recon) ** 2, axis=1)
        threshold = float(np.mean(errors) + 2 * np.std(errors))

    logger.info("Training complete. Threshold: %.6f", threshold)

    metadata = {
        "loss_history": loss_history,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "threshold": threshold,
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "epochs": epochs,
        "final_loss": loss_history[-1],
        "device": device,
    }

    return model, metadata


# ──────────────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────────────

def detect_anomalies(
    model: ProcurementAutoencoder,
    df: pd.DataFrame,
    metadata: dict,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """
    Use the trained autoencoder to detect anomalies in procurement data.

    Parameters
    ----------
    model : ProcurementAutoencoder
        Trained autoencoder.
    df : pd.DataFrame
        Fact table (same schema as training data).
    metadata : dict
        Training metadata containing means, stds, and threshold.
    features : list[str], optional
        Feature columns.

    Returns
    -------
    pd.DataFrame
        Input DataFrame with added columns:
        - ``ae_reconstruction_error`` — per-row MSE
        - ``ae_is_anomaly`` — True if error > threshold
        - ``ae_anomaly_score`` — normalised anomaly score (0–1)
    """
    features = features or NUMERIC_FEATURES
    available = [f for f in features if f in df.columns]

    X = df[available].copy()
    for col in available:
        X[col] = pd.to_numeric(X[col], errors="coerce")
        median_val = np.nanmedian(X[col].values)
        X[col] = X[col].fillna(median_val)

    X_arr = X.values.astype(np.float32)

    # Apply same scaling as training
    means = np.array(metadata["means"])
    stds = np.array(metadata["stds"])
    X_scaled = (X_arr - means) / stds

    # Reconstruct
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        tensor_in = torch.FloatTensor(X_scaled).to(device)
        recon = model(tensor_in).cpu().numpy()

    # Compute reconstruction error (MSE per row)
    errors = np.mean((X_scaled - recon) ** 2, axis=1)
    threshold = metadata["threshold"]

    # Normalise to 0–1 score
    max_error = max(np.max(errors), threshold * 2)
    scores = np.clip(errors / max_error, 0, 1)

    df = df.copy()
    df["ae_reconstruction_error"] = errors
    df["ae_is_anomaly"] = errors > threshold
    df["ae_anomaly_score"] = scores

    n_anomalies = df["ae_is_anomaly"].sum()
    logger.info(
        "Autoencoder anomalies: %d / %d (%.1f%%) — threshold=%.4f",
        n_anomalies, len(df), 100 * n_anomalies / max(len(df), 1), threshold,
    )

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Model persistence
# ──────────────────────────────────────────────────────────────────────────────

def save_model(model: ProcurementAutoencoder, metadata: dict, path: Path) -> None:
    """Save the trained model and metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "metadata": metadata},
        path,
    )
    logger.info("PyTorch model saved → %s", path)


def load_model(path: Path, device: Optional[str] = None) -> Tuple[ProcurementAutoencoder, dict]:
    """Load a trained model from disk."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    metadata = checkpoint["metadata"]

    model = ProcurementAutoencoder(metadata["input_dim"], metadata["latent_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    logger.info("PyTorch model loaded ← %s", path)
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
        model, meta = train_autoencoder(df, epochs=30)
        result = detect_anomalies(model, df, meta)
        print(f"\nAnomalies detected: {result['ae_is_anomaly'].sum()}")
        print(result[["ae_reconstruction_error", "ae_is_anomaly", "ae_anomaly_score"]].describe())
    else:
        print(f"No data found at {fact_path}. Run the pipeline first.")
