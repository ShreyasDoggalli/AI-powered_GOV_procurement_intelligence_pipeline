"""
tests/test_ai.py
─────────────────
Unit tests for the AI / ML module.

Tests:
  • PyTorch autoencoder — model creation, training, anomaly detection
  • TensorFlow risk scorer — model build, training, prediction
  • LLM contract analyzer — mock mode, prompt formatting, analysis
  • Code analyzer — AST analysis, quality scoring
  • Prompt engineering — template formatting, message building
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_contracts_df():
    """Create a synthetic contracts DataFrame for testing."""
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "contract_amount_usd": np.random.lognormal(11, 2, n),
        "num_tenderers": np.random.randint(1, 10, n),
        "award_to_publish_gap_days": np.random.randint(1, 60, n),
        "sector_id": np.random.randint(1, 5, n),
        "buyer_id": np.random.randint(1, 20, n),
        "vendor_id": np.random.randint(1, 50, n),
        "country_id": np.random.randint(1, 10, n),
        "is_single_bid": np.random.choice([True, False], n, p=[0.3, 0.7]),
        "is_fast_award": np.random.choice([True, False], n, p=[0.2, 0.8]),
        "is_price_outlier": np.random.choice([True, False], n, p=[0.05, 0.95]),
        "is_vendor_concentrated": np.random.choice([True, False], n, p=[0.15, 0.85]),
        "is_contract_splitting": np.random.choice([True, False], n, p=[0.1, 0.9]),
        "is_repeat_vendor": np.random.choice([True, False], n, p=[0.2, 0.8]),
    })


@pytest.fixture
def sample_python_file(tmp_path):
    """Create a sample Python file for code analysis testing."""
    code = '''
"""A sample module for testing."""

import os
from pathlib import Path

def greet(name: str) -> str:
    """Return a greeting message."""
    if not name:
        return "Hello, World!"
    return f"Hello, {name}!"

def add_numbers(a, b):
    return a + b

class Calculator:
    """A simple calculator class."""

    def multiply(self, x: int, y: int) -> int:
        """Multiply two numbers."""
        return x * y

    def divide(self, x, y):
        if y == 0:
            raise ValueError("Division by zero")
        return x / y
'''
    filepath = tmp_path / "sample.py"
    filepath.write_text(code)
    return filepath


# ──────────────────────────────────────────────────────────────────────────────
# Prompt Engineering Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestPrompts:
    """Tests for prompt engineering templates and utilities."""

    def test_format_prompt_basic(self):
        """format_prompt should substitute variables correctly."""
        from ai.prompts import format_prompt
        result = format_prompt("Hello {name}!", name="World")
        assert result == "Hello World!"

    def test_format_prompt_missing_key(self):
        """format_prompt should handle missing keys gracefully."""
        from ai.prompts import format_prompt
        result = format_prompt("Hello {name}! Your age is {age}.", name="Alice")
        assert "Alice" in result
        assert "<NOT_PROVIDED>" in result

    def test_build_messages(self):
        """build_messages should create OpenAI-compatible message list."""
        from ai.prompts import build_messages
        messages = build_messages("You are a bot.", "Hello!")
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[0]["content"] == "You are a bot."
        assert messages[1]["content"] == "Hello!"

    def test_contract_analysis_prompt_exists(self):
        """Contract analysis prompt templates should be defined."""
        from ai.prompts import CONTRACT_ANALYSIS_SYSTEM, CONTRACT_ANALYSIS_USER
        assert len(CONTRACT_ANALYSIS_SYSTEM) > 50
        assert "{total_contracts}" in CONTRACT_ANALYSIS_USER
        assert "{single_bid_pct:.1f}" in CONTRACT_ANALYSIS_USER

    def test_insight_generation_prompt_has_examples(self):
        """Insight generation prompt should contain few-shot examples."""
        from ai.prompts import INSIGHT_GENERATION_USER
        assert "Example 1" in INSIGHT_GENERATION_USER
        assert "Example 2" in INSIGHT_GENERATION_USER

    def test_code_review_prompt_has_placeholders(self):
        """Code review prompt should have all required placeholders."""
        from ai.prompts import CODE_REVIEW_USER
        assert "{file_path}" in CODE_REVIEW_USER
        assert "{complexity}" in CODE_REVIEW_USER
        assert "{issues}" in CODE_REVIEW_USER


# ──────────────────────────────────────────────────────────────────────────────
# PyTorch Anomaly Detector Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestPyTorchAnomalyDetector:
    """Tests for the PyTorch autoencoder anomaly detector."""

    def test_model_creation(self):
        """ProcurementAutoencoder should be instantiable."""
        import torch
        from ai.pytorch_anomaly_detector import ProcurementAutoencoder
        model = ProcurementAutoencoder(input_dim=3, latent_dim=8)
        assert isinstance(model, torch.nn.Module)

    def test_forward_pass(self):
        """Model forward pass should produce correct output shape."""
        import torch
        from ai.pytorch_anomaly_detector import ProcurementAutoencoder
        model = ProcurementAutoencoder(input_dim=3, latent_dim=8)
        model.eval()
        x = torch.randn(10, 3)
        output = model(x)
        assert output.shape == (10, 3)

    def test_latent_representation(self):
        """get_latent should return bottleneck-sized output."""
        import torch
        from ai.pytorch_anomaly_detector import ProcurementAutoencoder
        model = ProcurementAutoencoder(input_dim=3, latent_dim=8)
        model.eval()
        x = torch.randn(10, 3)
        latent = model.get_latent(x)
        assert latent.shape == (10, 8)

    def test_train_autoencoder(self, sample_contracts_df):
        """train_autoencoder should return a model and metadata."""
        from ai.pytorch_anomaly_detector import train_autoencoder
        model, metadata = train_autoencoder(
            sample_contracts_df, epochs=5, batch_size=32, device="cpu"
        )
        assert model is not None
        assert "loss_history" in metadata
        assert "threshold" in metadata
        assert len(metadata["loss_history"]) == 5

    def test_detect_anomalies(self, sample_contracts_df):
        """detect_anomalies should add anomaly columns to DataFrame."""
        from ai.pytorch_anomaly_detector import train_autoencoder, detect_anomalies
        model, metadata = train_autoencoder(
            sample_contracts_df, epochs=3, device="cpu"
        )
        result = detect_anomalies(model, sample_contracts_df, metadata)
        assert "ae_reconstruction_error" in result.columns
        assert "ae_is_anomaly" in result.columns
        assert "ae_anomaly_score" in result.columns
        assert result["ae_anomaly_score"].min() >= 0
        assert result["ae_anomaly_score"].max() <= 1

    def test_model_save_load(self, sample_contracts_df, tmp_path):
        """Model should be saveable and loadable."""
        from ai.pytorch_anomaly_detector import (
            train_autoencoder, save_model, load_model,
        )
        model, metadata = train_autoencoder(
            sample_contracts_df, epochs=3, device="cpu"
        )
        save_path = tmp_path / "test_model.pt"
        save_model(model, metadata, save_path)
        assert save_path.exists()

        loaded_model, loaded_meta = load_model(save_path, device="cpu")
        assert loaded_meta["threshold"] == metadata["threshold"]


# ──────────────────────────────────────────────────────────────────────────────
# TensorFlow Risk Scorer Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestTensorFlowRiskScorer:
    """Tests for the TensorFlow risk scoring model."""

    def test_build_model(self):
        """build_risk_model should return a compiled Keras model."""
        from ai.tensorflow_risk_scorer import build_risk_model
        model = build_risk_model(input_dim=3)
        assert model is not None
        assert len(model.layers) > 0

    def test_model_output_shape(self):
        """Model should output a single value per input."""
        from ai.tensorflow_risk_scorer import build_risk_model
        model = build_risk_model(input_dim=3)
        test_input = np.random.randn(10, 3).astype(np.float32)
        output = model.predict(test_input, verbose=0)
        assert output.shape == (10, 1)

    def test_output_range(self):
        """Model output should be between 0 and 1 (sigmoid)."""
        from ai.tensorflow_risk_scorer import build_risk_model
        model = build_risk_model(input_dim=3)
        test_input = np.random.randn(50, 3).astype(np.float32)
        output = model.predict(test_input, verbose=0).flatten()
        assert np.all(output >= 0)
        assert np.all(output <= 1)

    def test_train_risk_model(self, sample_contracts_df):
        """train_risk_model should return model and metadata."""
        from ai.tensorflow_risk_scorer import train_risk_model
        model, metadata = train_risk_model(sample_contracts_df, epochs=3)
        assert model is not None
        assert "input_dim" in metadata
        assert "epochs_trained" in metadata

    def test_predict_risk_scores(self, sample_contracts_df):
        """predict_risk_scores should add risk columns to DataFrame."""
        from ai.tensorflow_risk_scorer import train_risk_model, predict_risk_scores
        model, _ = train_risk_model(sample_contracts_df, epochs=3)
        result = predict_risk_scores(model, sample_contracts_df)
        assert "tf_risk_score" in result.columns
        assert "tf_risk_level" in result.columns
        assert set(result["tf_risk_level"].unique()).issubset(
            {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        )


# ──────────────────────────────────────────────────────────────────────────────
# LLM Contract Analyzer Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestLLMContractAnalyzer:
    """Tests for the LLM-powered contract analysis (mock mode)."""

    def test_llm_client_mock_mode(self):
        """LLMClient should default to mock mode without API key."""
        from ai.llm_contract_analyzer import LLMClient
        client = LLMClient(api_key=None)
        assert client.mock_mode is True

    def test_analyze_contracts(self, sample_contracts_df):
        """analyze_contracts should return a non-empty analysis string."""
        from ai.llm_contract_analyzer import analyze_contracts
        result = analyze_contracts(sample_contracts_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_generate_insights(self, sample_contracts_df):
        """generate_procurement_insights should return insights."""
        from ai.llm_contract_analyzer import generate_procurement_insights
        result = generate_procurement_insights(sample_contracts_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_summarize_anomalies(self, sample_contracts_df):
        """summarize_anomalies should return a summary."""
        from ai.llm_contract_analyzer import summarize_anomalies
        result = summarize_anomalies(sample_contracts_df)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_full_analysis_saves_files(self, sample_contracts_df, tmp_path):
        """run_full_analysis should save report files to disk."""
        from ai.llm_contract_analyzer import run_full_analysis
        results = run_full_analysis(sample_contracts_df, output_dir=tmp_path)
        assert "risk_analysis" in results
        assert "insights" in results
        assert "anomaly_summary" in results
        assert (tmp_path / "risk_analysis.md").exists()
        assert (tmp_path / "insights.md").exists()


# ──────────────────────────────────────────────────────────────────────────────
# Code Analyzer Tests
# ──────────────────────────────────────────────────────────────────────────────

class TestCodeAnalyzer:
    """Tests for the AST-based code quality analyzer."""

    def test_analyze_code_quality(self, sample_python_file):
        """analyze_code_quality should return a FileAnalysis object."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        assert result.lines_of_code > 0
        assert result.num_functions >= 3  # greet, add_numbers, multiply, divide
        assert result.num_classes >= 1  # Calculator

    def test_docstring_detection(self, sample_python_file):
        """Analyzer should detect presence/absence of docstrings."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        # Some functions have docstrings, some don't
        assert 0 < result.docstring_coverage < 100

    def test_type_hint_detection(self, sample_python_file):
        """Analyzer should detect type hints."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        assert result.type_hint_coverage > 0  # greet has type hints

    def test_quality_score_range(self, sample_python_file):
        """Quality score should be between 0 and 100."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        assert 0 <= result.quality_score <= 100

    def test_issues_found(self, sample_python_file):
        """Analyzer should find issues in sample code."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        # add_numbers lacks docstring and type hints
        assert len(result.issues) > 0

    def test_to_dict(self, sample_python_file):
        """FileAnalysis.to_dict should return a serializable dictionary."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality(sample_python_file)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "quality_score" in d
        assert "issues" in d

    def test_nonexistent_file(self):
        """Analyzer should handle nonexistent files gracefully."""
        from ai.code_analyzer import analyze_code_quality
        result = analyze_code_quality("/nonexistent/file.py")
        assert len(result.issues) > 0
        assert result.issues[0].severity == "error"

    def test_generate_suggestions(self, sample_python_file):
        """generate_code_suggestions should return non-empty string."""
        from ai.code_analyzer import analyze_code_quality, generate_code_suggestions
        analysis = analyze_code_quality(sample_python_file)
        suggestions = generate_code_suggestions(analysis, use_llm=False)
        assert isinstance(suggestions, str)
        assert len(suggestions) > 0
