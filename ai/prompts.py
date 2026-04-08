"""
ai/prompts.py
─────────────
Prompt Engineering templates for LLM-powered procurement analysis.

Demonstrates:
  • System / user prompt separation
  • Chain-of-thought (CoT) reasoning
  • Few-shot examples
  • Structured output formatting
  • Variable interpolation with .format()
"""

# ──────────────────────────────────────────────────────────────────────────────
# 1. Contract Risk Analysis — Chain-of-Thought Prompt
# ──────────────────────────────────────────────────────────────────────────────

CONTRACT_ANALYSIS_SYSTEM = """You are a senior procurement auditor specializing in 
government contract risk assessment. You analyze contract data to identify 
corruption risks, bid-rigging, and procurement fraud patterns.

Always structure your analysis using the following framework:
1. Data Summary — key statistics about the contracts
2. Risk Indicators — specific red flags identified
3. Risk Level — LOW / MEDIUM / HIGH / CRITICAL
4. Recommendations — actionable next steps"""

CONTRACT_ANALYSIS_USER = """Analyze the following procurement contract data for 
corruption and fraud risks.

**Contract Details:**
- Total Contracts: {total_contracts}
- Total Value (USD): ${total_value:,.2f}
- Single-Bid Rate: {single_bid_pct:.1f}%
- Fast-Award Rate: {fast_award_pct:.1f}%
- Price Outliers: {price_outliers}
- Average HHI (Vendor Concentration): {avg_hhi:.3f}
- Repeat Vendor Rate: {repeat_vendor_pct:.1f}%
- Countries Covered: {num_countries}

**Top Flagged Sectors:**
{flagged_sectors}

**Think step by step:**
1. First, assess the overall single-bid rate against the international benchmark (< 20% is normal).
2. Then, evaluate vendor concentration using HHI (< 0.15 is competitive, > 0.25 is concentrated).
3. Check for contract-splitting patterns based on the fast-award and repeat-vendor data.
4. Synthesize your findings into a risk level and provide specific recommendations.

Provide your analysis in a structured format."""


# ──────────────────────────────────────────────────────────────────────────────
# 2. Insight Generation — Few-Shot Prompt
# ──────────────────────────────────────────────────────────────────────────────

INSIGHT_GENERATION_SYSTEM = """You are a data analyst generating executive-level 
insights from government procurement data. Your insights should be concise, 
data-driven, and actionable."""

INSIGHT_GENERATION_USER = """Based on the procurement data statistics below, generate 
3-5 executive-level insights.

**Data Statistics:**
{data_stats}

**Examples of good insights:**

Example 1:
"The Health sector accounts for 34% of all single-bid contracts despite representing 
only 12% of total procurement volume, suggesting potential competition barriers in 
health-related tenders."

Example 2:
"Contracts awarded within 7 days of notice publication show a 3.2x higher rate of 
vendor concentration (HHI > 0.4), indicating that accelerated timelines may 
systematically favor incumbent suppliers."

Example 3:
"Cross-referencing CPI scores with single-bid rates reveals a strong negative 
correlation (r = -0.72), with countries scoring below 40 on CPI showing 2.8x 
higher single-bid rates."

Now generate similar insights from the provided data:"""


# ──────────────────────────────────────────────────────────────────────────────
# 3. Anomaly Explanation — Structured Output Prompt
# ──────────────────────────────────────────────────────────────────────────────

ANOMALY_SUMMARY_SYSTEM = """You are a procurement fraud detection specialist. 
When presented with flagged anomalies, you explain them in plain language that 
non-technical stakeholders can understand."""

ANOMALY_SUMMARY_USER = """Summarize the following anomaly detection results for 
a non-technical audience. For each flag type, explain what it means and why it 
matters.

**Anomaly Summary:**
{anomaly_summary}

For each anomaly type, provide:
1. **What it means** — plain-language explanation
2. **Why it matters** — potential impact or risk
3. **Severity** — LOW / MEDIUM / HIGH
4. **Recommended action** — what should be done

Format your response as a structured report with clear headings."""


# ──────────────────────────────────────────────────────────────────────────────
# 4. Code Review — AI-Assisted Coding Prompt
# ──────────────────────────────────────────────────────────────────────────────

CODE_REVIEW_SYSTEM = """You are a senior Python developer conducting a code review.
Focus on:
- Code quality and maintainability
- Security vulnerabilities
- Performance bottlenecks
- Type safety and documentation
- Adherence to PEP 8 and Python best practices"""

CODE_REVIEW_USER = """Review the following code analysis results and provide 
improvement suggestions.

**File:** {file_path}
**Analysis Results:**
- Cyclomatic Complexity: {complexity}
- Lines of Code: {loc}
- Functions: {num_functions}
- Classes: {num_classes}
- Docstring Coverage: {docstring_coverage:.0f}%
- Type Hint Coverage: {type_hint_coverage:.0f}%

**Issues Found:**
{issues}

Provide specific, actionable improvement suggestions ranked by priority."""


# ──────────────────────────────────────────────────────────────────────────────
# 5. Data Quality Assessment Prompt
# ──────────────────────────────────────────────────────────────────────────────

DATA_QUALITY_SYSTEM = """You are a data quality engineer reviewing procurement 
datasets. Assess data completeness, consistency, and reliability."""

DATA_QUALITY_USER = """Assess the quality of the following procurement dataset.

**Dataset Overview:**
- Total Records: {total_records}
- Columns: {num_columns}
- Date Range: {date_range}

**Missing Values:**
{missing_values}

**Data Type Issues:**
{dtype_issues}

**Duplicate Records:** {duplicates}

Provide a data quality score (0-100) and specific recommendations for improving 
data quality. Use the following scoring rubric:
- 90-100: Excellent — production ready
- 70-89: Good — minor issues to address
- 50-69: Fair — significant cleaning needed
- Below 50: Poor — requires major remediation"""


# ──────────────────────────────────────────────────────────────────────────────
# Helper: format prompt with variables
# ──────────────────────────────────────────────────────────────────────────────

def format_prompt(template: str, **kwargs) -> str:
    """
    Safely format a prompt template with the given keyword arguments.

    Missing keys are replaced with '<NOT_PROVIDED>' to avoid KeyError.

    Parameters
    ----------
    template : str
        Prompt template with {variable} placeholders.
    **kwargs
        Values to substitute into the template.

    Returns
    -------
    str
        Formatted prompt string.
    """
    from string import Formatter

    formatter = Formatter()
    fields = [
        field_name
        for _, field_name, _, _ in formatter.parse(template)
        if field_name is not None
    ]
    # Fill in defaults for missing keys
    safe_kwargs = {field: kwargs.get(field, "<NOT_PROVIDED>") for field in fields}
    return template.format(**safe_kwargs)


def build_messages(system_prompt: str, user_prompt: str) -> list[dict]:
    """
    Build an OpenAI-compatible messages list from system and user prompts.

    Parameters
    ----------
    system_prompt : str
        The system-level instruction.
    user_prompt : str
        The user-level query with data.

    Returns
    -------
    list[dict]
        List of message dicts with 'role' and 'content' keys.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
