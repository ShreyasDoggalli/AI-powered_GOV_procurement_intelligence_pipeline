#!/usr/bin/env bash
# ============================================================================
# scripts/run_pipeline.sh
# ────────────────────────
# Full pipeline execution script: data validation → ETL → AI inference.
#
# Skills demonstrated: Linux, Bash scripting, process management, health checks
#
# Usage:
#   bash scripts/run_pipeline.sh              # Full pipeline
#   bash scripts/run_pipeline.sh --skip-ai    # ETL only
#   bash scripts/run_pipeline.sh --ai-only    # AI only
# ============================================================================

set -euo pipefail

# ── Configuration ───────────────────────────────────────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

# ── Color output ────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info()    { echo -e "${BLUE}[INFO]${NC} $(date +%H:%M:%S) $*"; }
log_success() { echo -e "${GREEN}[✓]${NC} $(date +%H:%M:%S) $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $(date +%H:%M:%S) $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $(date +%H:%M:%S) $*" >&2; }
log_step()    { echo -e "\n${CYAN}━━━ $* ━━━${NC}"; }

# ── Parse arguments ─────────────────────────────────────────────────────────
SKIP_AI=false
AI_ONLY=false
SKIP_TESTS=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-ai)    SKIP_AI=true;    shift ;;
        --ai-only)    AI_ONLY=true;    shift ;;
        --skip-tests) SKIP_TESTS=true; shift ;;
        --help)
            echo "Usage: $0 [--skip-ai] [--ai-only] [--skip-tests]"
            echo "  --skip-ai      Run ETL pipeline only (no AI models)"
            echo "  --ai-only      Run AI inference only (needs existing data)"
            echo "  --skip-tests   Skip test execution"
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ── Setup ───────────────────────────────────────────────────────────────────
mkdir -p "${LOG_DIR}"

log_step "GOVERNMENT PROCUREMENT INTELLIGENCE PIPELINE"
log_info "Started at: $(date)"
log_info "Project root: ${PROJECT_ROOT}"
log_info "Log file: ${LOG_FILE}"
PIPELINE_START=$(date +%s)

cd "${PROJECT_ROOT}"

# ── Step 1: Environment Validation ──────────────────────────────────────────
log_step "STEP 1: ENVIRONMENT VALIDATION"

# Check Python
if ! command -v ${PYTHON} &> /dev/null; then
    log_error "Python not found!"
    exit 1
fi
log_success "Python: $(${PYTHON} --version 2>&1)"

# Check disk space (at least 1GB free)
FREE_SPACE=$(df -m "${PROJECT_ROOT}" | tail -1 | awk '{print $4}')
if [[ ${FREE_SPACE} -lt 1024 ]]; then
    log_warn "Low disk space: ${FREE_SPACE}MB free"
else
    log_success "Disk space: ${FREE_SPACE}MB free"
fi

# Check data directories
for dir in data/raw data/processed/staging data/processed/marts; do
    mkdir -p "${PROJECT_ROOT}/${dir}"
    log_success "Directory exists: ${dir}"
done

# ── Step 2: Run Tests ───────────────────────────────────────────────────────
if [[ "${SKIP_TESTS}" == false ]]; then
    log_step "STEP 2: RUNNING TESTS"
    if ${PYTHON} -m pytest tests/ -v --tb=short 2>&1 | tee -a "${LOG_FILE}"; then
        log_success "All tests passed!"
    else
        log_warn "Some tests failed. Continuing pipeline..."
    fi
else
    log_info "Skipping tests (--skip-tests)"
fi

# ── Step 3: ETL Pipeline ───────────────────────────────────────────────────
if [[ "${AI_ONLY}" == false ]]; then
    log_step "STEP 3: ETL PIPELINE (Ingest → Transform → Anomaly)"

    ${PYTHON} main.py --step ingest 2>&1 | tee -a "${LOG_FILE}"
    log_success "Ingestion complete"

    ${PYTHON} main.py --step transform 2>&1 | tee -a "${LOG_FILE}"
    log_success "Transformation complete"

    ${PYTHON} main.py --step anomaly 2>&1 | tee -a "${LOG_FILE}"
    log_success "Anomaly detection complete"

    # Validate output
    FACT_FILE="${PROJECT_ROOT}/data/processed/marts/fact_contracts.csv"
    if [[ -f "${FACT_FILE}" ]]; then
        ROWS=$(wc -l < "${FACT_FILE}" | tr -d ' ')
        log_success "fact_contracts.csv: ${ROWS} rows"
    else
        log_error "fact_contracts.csv not generated!"
        exit 1
    fi
else
    log_info "Skipping ETL (--ai-only)"
fi

# ── Step 4: AI Model Inference ──────────────────────────────────────────────
if [[ "${SKIP_AI}" == false ]]; then
    log_step "STEP 4: AI MODEL INFERENCE"

    # Check if models exist; if not, train them first
    if [[ ! -f "${PROJECT_ROOT}/models/pytorch_autoencoder.pt" ]]; then
        log_info "No trained models found. Training models first..."
        ${PYTHON} -c "
import sys; sys.path.insert(0, '.')
from ai.train_models import train_all_models
train_all_models(pytorch_epochs=30, tensorflow_epochs=30)
" 2>&1 | tee -a "${LOG_FILE}"
        log_success "Model training complete"
    fi

    # Run predictions
    ${PYTHON} -c "
import sys; sys.path.insert(0, '.')
from ai.predict import run_ai_predictions
df = run_ai_predictions()
print(f'AI predictions: {len(df)} contracts enriched')
" 2>&1 | tee -a "${LOG_FILE}"
    log_success "AI inference complete"
else
    log_info "Skipping AI inference (--skip-ai)"
fi

# ── Step 5: Health Check ───────────────────────────────────────────────────
log_step "STEP 5: PIPELINE HEALTH CHECK"

# Check output files
OUTPUT_FILES=(
    "data/processed/marts/fact_contracts.csv"
    "data/processed/marts/dim_vendors.csv"
    "data/processed/marts/dim_buyers.csv"
)

HEALTHY=true
for f in "${OUTPUT_FILES[@]}"; do
    if [[ -f "${PROJECT_ROOT}/${f}" ]]; then
        SIZE=$(du -h "${PROJECT_ROOT}/${f}" | cut -f1)
        log_success "${f} (${SIZE})"
    else
        log_warn "Missing: ${f}"
        HEALTHY=false
    fi
done

# Check AI outputs if applicable
if [[ "${SKIP_AI}" == false ]]; then
    AI_FILE="${PROJECT_ROOT}/data/processed/marts/fact_contracts_ai_enriched.csv"
    if [[ -f "${AI_FILE}" ]]; then
        SIZE=$(du -h "${AI_FILE}" | cut -f1)
        log_success "AI-enriched data: ${AI_FILE} (${SIZE})"
    fi
fi

# ── Summary ─────────────────────────────────────────────────────────────────
PIPELINE_END=$(date +%s)
DURATION=$((PIPELINE_END - PIPELINE_START))

log_step "PIPELINE COMPLETE"
log_info "Duration: ${DURATION} seconds"
log_info "Log file: ${LOG_FILE}"

if [[ "${HEALTHY}" == true ]]; then
    log_success "Pipeline completed successfully! ✅"
else
    log_warn "Pipeline completed with warnings. Check log for details."
fi

echo ""
log_info "Next steps:"
log_info "  • Launch dashboard:  ${PYTHON} main.py --step dashboard"
log_info "  • Run code analysis: bash scripts/code_quality_check.sh"
log_info "  • View AI reports:   ls data/processed/marts/ai_reports/"
