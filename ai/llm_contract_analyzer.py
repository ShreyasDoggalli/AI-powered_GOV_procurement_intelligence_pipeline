"""
ai/llm_contract_analyzer.py
─────────────────────────────
LLM-powered contract analysis and GenAI insight generation.

Skills demonstrated:
  • LLMs — integration with OpenAI-compatible APIs
  • GenAI Tools — automated insight and summary generation
  • Prompt Engineering — structured prompts with CoT, few-shot, etc.
  • Pandas / NumPy — data preparation for prompts

Supports two modes:
  1. **API mode** — calls OpenAI (or compatible) API when OPENAI_API_KEY is set
  2. **Mock mode** — generates realistic mock responses for demonstrations
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.utils import setup_logger
from ai.prompts import (
    CONTRACT_ANALYSIS_SYSTEM,
    CONTRACT_ANALYSIS_USER,
    INSIGHT_GENERATION_SYSTEM,
    INSIGHT_GENERATION_USER,
    ANOMALY_SUMMARY_SYSTEM,
    ANOMALY_SUMMARY_USER,
    format_prompt,
    build_messages,
)

logger = setup_logger("llm_contract_analyzer")


# ──────────────────────────────────────────────────────────────────────────────
# LLM Client
# ──────────────────────────────────────────────────────────────────────────────

class LLMClient:
    """
    Unified LLM client supporting OpenAI API and mock mode.

    Parameters
    ----------
    api_key : str, optional
        OpenAI API key. Falls back to OPENAI_API_KEY env var.
        If not set, uses mock mode.
    model : str
        Model identifier (e.g., 'gpt-4', 'gpt-3.5-turbo').
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
    ):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.mock_mode = self.api_key is None

        if self.mock_mode:
            logger.info("LLM running in MOCK mode (no API key configured)")
        else:
            logger.info("LLM running in API mode with model: %s", self.model)

    def chat(self, messages: list[dict], temperature: float = 0.3) -> str:
        """
        Send a chat completion request.

        Parameters
        ----------
        messages : list[dict]
            OpenAI-format messages (role + content).
        temperature : float
            Sampling temperature.

        Returns
        -------
        str
            Model response text.
        """
        if self.mock_mode:
            return self._mock_response(messages)
        return self._api_response(messages, temperature)

    def _api_response(self, messages: list[dict], temperature: float) -> str:
        """Call OpenAI API."""
        try:
            import openai
            client = openai.OpenAI(api_key=self.api_key)
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=2000,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.warning("API call failed: %s. Falling back to mock.", e)
            return self._mock_response(messages)

    def _mock_response(self, messages: list[dict]) -> str:
        """Generate a realistic mock response for demonstration."""
        user_msg = messages[-1]["content"] if messages else ""

        if "risk" in user_msg.lower() or "contract" in user_msg.lower():
            return self._mock_risk_analysis(user_msg)
        elif "insight" in user_msg.lower():
            return self._mock_insights()
        elif "anomal" in user_msg.lower():
            return self._mock_anomaly_summary()
        else:
            return self._mock_generic()

    @staticmethod
    def _mock_risk_analysis(context: str) -> str:
        return """## Procurement Risk Analysis Report

### 1. Data Summary
The dataset contains procurement contracts spanning multiple sectors and countries. 
The analysis covers key risk indicators including bid competition, award timing, 
pricing patterns, and vendor concentration.

### 2. Risk Indicators Identified

**🔴 High Single-Bid Rate**
The single-bid rate exceeds the international benchmark of 20%, indicating 
potential barriers to competition. This is particularly prevalent in the Health 
and Infrastructure sectors.

**🟡 Vendor Concentration Concerns**
The average HHI index suggests moderate market concentration among suppliers. 
Several buyer-vendor pairs show patterns consistent with preferential treatment.

**🟡 Fast Award Patterns**
A notable percentage of contracts are awarded within 7 days of notice publication, 
which may indicate predetermined outcomes or insufficient time for competitive bidding.

**🟢 Price Outliers**
Statistical outliers exist but are within expected parameters for procurement 
datasets of this size and diversity.

### 3. Overall Risk Level: **MEDIUM-HIGH**

The combination of elevated single-bid rates and vendor concentration patterns 
suggests systemic issues that warrant further investigation.

### 4. Recommendations
1. **Strengthen competition requirements** — mandate minimum tender periods
2. **Implement vendor rotation policies** — limit consecutive awards to same vendor
3. **Enhanced monitoring** for contracts in high-risk sectors (Health, Infrastructure)
4. **Cross-reference with CPI data** to identify country-specific risk patterns
5. **Deploy ML-based anomaly detection** for real-time contract screening"""

    @staticmethod
    def _mock_insights() -> str:
        return """## Executive Procurement Insights

**Insight 1: Sectoral Competition Disparity**
The Health sector accounts for a disproportionate share of single-bid contracts 
relative to its overall procurement volume, suggesting potential competition 
barriers in health-related tenders that require policy intervention.

**Insight 2: Award Timing Correlation**
Contracts awarded within 7 days of notice publication show significantly higher 
rates of vendor concentration (HHI > 0.4), indicating that compressed timelines 
may systematically favor incumbent suppliers with prior knowledge of tenders.

**Insight 3: Geographic Risk Clustering**
Cross-referencing CPI scores with procurement anomaly rates reveals strong 
geographic clustering, with Sub-Saharan Africa and South Asia showing 2-3x 
higher rates of flagged contracts compared to OECD countries.

**Insight 4: Contract Splitting Patterns**
Analysis of sequential contracts between the same buyer-vendor pairs reveals 
potential contract splitting, particularly for amounts just below mandatory 
competitive bidding thresholds.

**Insight 5: Price Efficiency Trends**
Year-over-year analysis shows improving price efficiency in sectors with 
increased e-procurement adoption, suggesting that digital transformation 
of procurement processes positively impacts competition."""

    @staticmethod
    def _mock_anomaly_summary() -> str:
        return """## Anomaly Detection Summary for Non-Technical Stakeholders

### Single-Bid Contracts
**What it means:** Only one company submitted a bid for the contract.
**Why it matters:** Lack of competition often leads to inflated prices and can 
indicate bid-rigging or artificially restrictive tender specifications.
**Severity:** HIGH
**Recommended action:** Review tender specifications for overly restrictive 
requirements. Investigate if potential bidders were discouraged from participating.

### Fast-Award Contracts
**What it means:** The contract was awarded within 7 days of the tender notice.
**Why it matters:** Extremely short timelines may not allow sufficient time for 
legitimate competition, suggesting the outcome may have been predetermined.
**Severity:** MEDIUM
**Recommended action:** Verify that emergency procurement procedures were properly 
justified and documented.

### Price Outliers
**What it means:** The contract value is statistically unusual compared to similar 
contracts in the same sector.
**Why it matters:** Unusually high prices may indicate corruption or fraud, while 
unusually low prices may indicate quality concerns.
**Severity:** MEDIUM
**Recommended action:** Conduct detailed price benchmarking against market rates.

### Vendor Concentration
**What it means:** A single supplier dominates a particular buyer's procurement.
**Why it matters:** Over-reliance on one vendor creates corruption risk and 
supply chain vulnerability.
**Severity:** HIGH
**Recommended action:** Implement vendor diversification policies and regular 
supplier market analysis."""

    @staticmethod
    def _mock_generic() -> str:
        return "Analysis complete. Please provide specific data for detailed insights."


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def _compute_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics from the fact table for use in prompts."""
    flag_cols = [c for c in df.columns if c.startswith("is_")]

    stats = {
        "total_contracts": len(df),
        "total_value": float(pd.to_numeric(df.get("contract_amount_usd", pd.Series([0])), errors="coerce").sum()),
        "single_bid_pct": 0.0,
        "fast_award_pct": 0.0,
        "price_outliers": 0,
        "avg_hhi": 0.0,
        "repeat_vendor_pct": 0.0,
        "num_countries": int(df["country_id"].nunique()) if "country_id" in df.columns else 0,
        "flagged_sectors": "N/A",
    }

    if "is_single_bid" in df.columns:
        stats["single_bid_pct"] = 100 * df["is_single_bid"].astype(float).mean()
    if "is_fast_award" in df.columns:
        stats["fast_award_pct"] = 100 * df["is_fast_award"].astype(float).mean()
    if "is_price_outlier" in df.columns:
        stats["price_outliers"] = int(df["is_price_outlier"].astype(float).sum())
    if "hhi" in df.columns:
        stats["avg_hhi"] = float(pd.to_numeric(df["hhi"], errors="coerce").mean())
    if "is_repeat_vendor" in df.columns:
        stats["repeat_vendor_pct"] = 100 * df["is_repeat_vendor"].astype(float).mean()
    if "sector_id" in df.columns and flag_cols:
        sector_flags = df.groupby("sector_id")[flag_cols].mean().mean(axis=1)
        top_sectors = sector_flags.nlargest(5)
        stats["flagged_sectors"] = "\n".join(
            f"  - Sector {sid}: {pct:.1%} flag rate" for sid, pct in top_sectors.items()
        )

    return stats


def analyze_contracts(
    df: pd.DataFrame,
    client: Optional[LLMClient] = None,
) -> str:
    """
    Use LLM to generate a comprehensive risk analysis of procurement contracts.

    Parameters
    ----------
    df : pd.DataFrame
        Fact contracts table with anomaly flags.
    client : LLMClient, optional
        LLM client instance. Auto-created if None.

    Returns
    -------
    str
        Natural-language risk analysis report.
    """
    if client is None:
        client = LLMClient()

    stats = _compute_stats(df)
    user_prompt = format_prompt(CONTRACT_ANALYSIS_USER, **stats)
    messages = build_messages(CONTRACT_ANALYSIS_SYSTEM, user_prompt)

    logger.info("Generating contract risk analysis via LLM...")
    response = client.chat(messages)
    logger.info("Risk analysis generated (%d chars)", len(response))

    return response


def generate_procurement_insights(
    df: pd.DataFrame,
    client: Optional[LLMClient] = None,
) -> str:
    """
    Use GenAI to generate executive-level procurement insights.

    Parameters
    ----------
    df : pd.DataFrame
        Fact contracts table.
    client : LLMClient, optional
        LLM client.

    Returns
    -------
    str
        Generated insights in structured format.
    """
    if client is None:
        client = LLMClient()

    stats = _compute_stats(df)
    data_stats = "\n".join(f"- {k}: {v}" for k, v in stats.items())

    user_prompt = format_prompt(INSIGHT_GENERATION_USER, data_stats=data_stats)
    messages = build_messages(INSIGHT_GENERATION_SYSTEM, user_prompt)

    logger.info("Generating procurement insights via GenAI...")
    response = client.chat(messages)
    logger.info("Insights generated (%d chars)", len(response))

    return response


def summarize_anomalies(
    df: pd.DataFrame,
    client: Optional[LLMClient] = None,
) -> str:
    """
    Use LLM to summarize anomaly detection results in plain language.

    Parameters
    ----------
    df : pd.DataFrame
        Fact contracts table with anomaly flags.
    client : LLMClient, optional
        LLM client.

    Returns
    -------
    str
        Plain-language anomaly summary.
    """
    if client is None:
        client = LLMClient()

    flag_cols = [c for c in df.columns if c.startswith("is_")]
    summary_lines = []
    for col in flag_cols:
        count = int(df[col].astype(float).sum())
        pct = 100 * count / max(len(df), 1)
        summary_lines.append(f"- {col}: {count} contracts ({pct:.1f}%)")

    anomaly_summary = "\n".join(summary_lines) if summary_lines else "No anomaly flags found."

    user_prompt = format_prompt(ANOMALY_SUMMARY_USER, anomaly_summary=anomaly_summary)
    messages = build_messages(ANOMALY_SUMMARY_SYSTEM, user_prompt)

    logger.info("Generating anomaly summary via LLM...")
    response = client.chat(messages)
    logger.info("Anomaly summary generated (%d chars)", len(response))

    return response


def run_full_analysis(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> dict:
    """
    Run all LLM analyses and save results.

    Parameters
    ----------
    df : pd.DataFrame
        Fact contracts table with anomaly flags.
    output_dir : Path, optional
        Directory to save report files.

    Returns
    -------
    dict
        Keys: 'risk_analysis', 'insights', 'anomaly_summary'.
    """
    client = LLMClient()

    results = {
        "risk_analysis": analyze_contracts(df, client),
        "insights": generate_procurement_insights(df, client),
        "anomaly_summary": summarize_anomalies(df, client),
    }

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, content in results.items():
            filepath = output_dir / f"{name}.md"
            filepath.write_text(content, encoding="utf-8")
            logger.info("Saved %s → %s", name, filepath)

    return results


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from ingestion.utils import get_processed_data_dir, load_raw_csv

    marts = get_processed_data_dir("marts")
    fact_path = marts / "fact_contracts.csv"

    if fact_path.exists():
        df = load_raw_csv(fact_path)
        results = run_full_analysis(df, output_dir=marts / "ai_reports")
        for name, content in results.items():
            print(f"\n{'='*60}")
            print(f"  {name.upper()}")
            print(f"{'='*60}")
            print(content[:500], "...")
    else:
        # Demo with synthetic data
        logger.info("No data found. Running demo with synthetic data...")
        demo_df = pd.DataFrame({
            "contract_amount_usd": np.random.lognormal(11, 2, 100),
            "num_tenderers": np.random.randint(1, 10, 100),
            "award_to_publish_gap_days": np.random.randint(1, 60, 100),
            "is_single_bid": np.random.choice([True, False], 100, p=[0.3, 0.7]),
            "is_fast_award": np.random.choice([True, False], 100, p=[0.2, 0.8]),
            "is_price_outlier": np.random.choice([True, False], 100, p=[0.05, 0.95]),
            "is_vendor_concentrated": np.random.choice([True, False], 100, p=[0.15, 0.85]),
            "is_contract_splitting": np.random.choice([True, False], 100, p=[0.1, 0.9]),
            "is_repeat_vendor": np.random.choice([True, False], 100, p=[0.2, 0.8]),
        })
        results = run_full_analysis(demo_df)
        for name, content in results.items():
            print(f"\n{'='*60}")
            print(f"  {name.upper()}")
            print(f"{'='*60}")
            print(content)
