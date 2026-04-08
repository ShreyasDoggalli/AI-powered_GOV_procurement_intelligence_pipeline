#!/usr/bin/env bash
# ============================================================================
# scripts/code_quality_check.sh
# ──────────────────────────────
# Run AI-powered code analysis across the project.
#
# Skills demonstrated: Linux, Bash scripting, code analysis automation
#
# Usage:
#   bash scripts/code_quality_check.sh                    # Full project scan
#   bash scripts/code_quality_check.sh --file ai/prompts.py  # Single file
# ============================================================================

set -euo pipefail

# ── Configuration ───────────────────────────────────────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"

# ── Color output ────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
log_success() { echo -e "${GREEN}[✓]${NC} $*"; }
log_warn()    { echo -e "${YELLOW}[!]${NC} $*"; }

# ── Parse arguments ─────────────────────────────────────────────────────────
SINGLE_FILE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --file)
            SINGLE_FILE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [--file <path>]"
            echo "  --file <path>  Analyze a single Python file"
            echo "  (no args)      Analyze entire project"
            exit 0
            ;;
        *)
            log_warn "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ── Run analysis ───────────────────────────────────────────────────────────
cd "${PROJECT_ROOT}"

echo -e "\n${CYAN}━━━ AI-POWERED CODE QUALITY ANALYSIS ━━━${NC}\n"

if [[ -n "${SINGLE_FILE}" ]]; then
    log_info "Analyzing single file: ${SINGLE_FILE}"
    ${PYTHON} -c "
import sys; sys.path.insert(0, '.')
from ai.code_analyzer import analyze_code_quality, generate_code_suggestions

result = analyze_code_quality('${SINGLE_FILE}')
print(f'Quality Score: {result.quality_score:.1f}/100')
print(f'Lines of Code: {result.lines_of_code}')
print(f'Functions: {result.num_functions}')
print(f'Classes: {result.num_classes}')
print(f'Complexity: {result.cyclomatic_complexity}')
print(f'Docstring Coverage: {result.docstring_coverage:.0f}%')
print(f'Type Hint Coverage: {result.type_hint_coverage:.0f}%')
print(f'Issues: {len(result.issues)}')
print()
for issue in result.issues:
    severity_icon = {'info': 'ℹ️', 'warning': '⚠️', 'error': '❌'}
    print(f\"  {severity_icon.get(issue.severity, '?')} [{issue.severity.upper()}] Line {issue.line}: {issue.message}\")
print()
print(generate_code_suggestions(result, use_llm=False))
"
else
    log_info "Analyzing entire project: ${PROJECT_ROOT}"
    ${PYTHON} ai/code_analyzer.py
fi

echo ""
log_success "Code quality analysis complete!"
