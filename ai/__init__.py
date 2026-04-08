"""
ai/
──────────────────────────────────────────────
AI & Machine Learning module for Procurement Intelligence.

Sub-modules
-----------
- pytorch_anomaly_detector : PyTorch autoencoder for unsupervised anomaly detection
- tensorflow_risk_scorer   : TensorFlow/Keras DNN for contract risk scoring
- llm_contract_analyzer    : LLM-powered contract analysis & GenAI insights
- prompts                  : Prompt engineering templates for all LLM tasks
- code_analyzer            : AST-based code analysis + AI-assisted coding suggestions
- train_models             : Unified model training entry point
- predict                  : Unified inference pipeline
"""

from ai.pytorch_anomaly_detector import (
    ProcurementAutoencoder,
    train_autoencoder,
    detect_anomalies,
)
from ai.tensorflow_risk_scorer import (
    build_risk_model,
    train_risk_model,
    predict_risk_scores,
)
from ai.llm_contract_analyzer import (
    analyze_contracts,
    generate_procurement_insights,
    summarize_anomalies,
)
from ai.code_analyzer import (
    analyze_code_quality,
    analyze_project,
)

__all__ = [
    "ProcurementAutoencoder",
    "train_autoencoder",
    "detect_anomalies",
    "build_risk_model",
    "train_risk_model",
    "predict_risk_scores",
    "analyze_contracts",
    "generate_procurement_insights",
    "summarize_anomalies",
    "analyze_code_quality",
    "analyze_project",
]
