#!/usr/bin/env bash
# ============================================================================
# scripts/train_models.sh
# ────────────────────────
# Linux shell script for training PyTorch and TensorFlow models.
#
# Skills demonstrated: Linux, Bash scripting, GPU detection, environment setup
#
# Usage:
#   bash scripts/train_models.sh                  # Train with defaults
#   bash scripts/train_models.sh --epochs 100     # Custom epochs
#   bash scripts/train_models.sh --gpu             # Force GPU usage
# ============================================================================

set -euo pipefail  # Exit on error, undefined vars, pipe failures

# ── Configuration ───────────────────────────────────────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
EPOCHS="${EPOCHS:-50}"
MODELS_DIR="${PROJECT_ROOT}/models"
LOG_DIR="${PROJECT_ROOT}/logs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/training_${TIMESTAMP}.log"

# ── Color output ────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()    { echo -e "${BLUE}[INFO]${NC} $*"; }
log_success() { echo -e "${GREEN}[✓]${NC} $*"; }
log_warn()    { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; }

# ── Parse arguments ─────────────────────────────────────────────────────────
USE_GPU=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --gpu)
            USE_GPU=true
            shift
            ;;
        --help)
            echo "Usage: $0 [--epochs N] [--gpu]"
            echo "  --epochs N   Number of training epochs (default: 50)"
            echo "  --gpu        Force GPU usage (fails if no GPU)"
            exit 0
            ;;
        *)
            log_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ── Setup ───────────────────────────────────────────────────────────────────
mkdir -p "${MODELS_DIR}" "${LOG_DIR}"

log_info "========================================"
log_info "  AI Model Training Pipeline"
log_info "========================================"
log_info "Project root: ${PROJECT_ROOT}"
log_info "Python:       $(${PYTHON} --version 2>&1)"
log_info "Epochs:       ${EPOCHS}"
log_info "Models dir:   ${MODELS_DIR}"
log_info "Log file:     ${LOG_FILE}"
log_info "Timestamp:    ${TIMESTAMP}"

# ── GPU Detection ───────────────────────────────────────────────────────────
log_info "Checking GPU availability..."

GPU_STATUS="none"
if command -v nvidia-smi &> /dev/null; then
    GPU_STATUS="nvidia"
    log_success "NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
elif system_profiler SPDisplaysDataType 2>/dev/null | grep -qi "apple"; then
    GPU_STATUS="apple_mps"
    log_success "Apple Silicon GPU detected (MPS backend)"
else
    log_warn "No GPU detected. Training will use CPU."
fi

if [[ "${USE_GPU}" == true && "${GPU_STATUS}" == "none" ]]; then
    log_error "GPU requested but no GPU found!"
    exit 1
fi

# ── Check dependencies ──────────────────────────────────────────────────────
log_info "Checking Python dependencies..."

check_module() {
    local module="$1"
    if ${PYTHON} -c "import ${module}" 2>/dev/null; then
        log_success "${module} ✓"
        return 0
    else
        log_warn "${module} not installed"
        return 1
    fi
}

MISSING_DEPS=0
check_module torch    || ((MISSING_DEPS++))
check_module tensorflow || ((MISSING_DEPS++))
check_module numpy    || ((MISSING_DEPS++))
check_module pandas   || ((MISSING_DEPS++))

if [[ ${MISSING_DEPS} -gt 0 ]]; then
    log_warn "${MISSING_DEPS} dependencies missing. Install with:"
    log_warn "  pip install -r ${PROJECT_ROOT}/requirements.txt"
fi

# ── Check data ──────────────────────────────────────────────────────────────
DATA_FILE="${PROJECT_ROOT}/data/processed/marts/fact_contracts.csv"
if [[ -f "${DATA_FILE}" ]]; then
    ROW_COUNT=$(wc -l < "${DATA_FILE}" | tr -d ' ')
    log_success "Training data found: ${DATA_FILE} (${ROW_COUNT} lines)"
else
    log_warn "No training data found. Will use synthetic data."
fi

# ── Train models ────────────────────────────────────────────────────────────
log_info "========================================"
log_info "  Starting model training..."
log_info "========================================"

cd "${PROJECT_ROOT}"

# Train both models
${PYTHON} -c "
import sys
sys.path.insert(0, '.')
from ai.train_models import train_all_models
import json

results = train_all_models(
    pytorch_epochs=${EPOCHS},
    tensorflow_epochs=${EPOCHS},
)

print(json.dumps(results, indent=2))
" 2>&1 | tee "${LOG_FILE}"

TRAIN_EXIT=$?

# ── Summary ─────────────────────────────────────────────────────────────────
echo ""
log_info "========================================"
if [[ ${TRAIN_EXIT} -eq 0 ]]; then
    log_success "  Training complete!"
    
    # List saved models
    log_info "Saved models:"
    if [[ -d "${MODELS_DIR}" ]]; then
        find "${MODELS_DIR}" -type f | while read -r f; do
            SIZE=$(du -h "$f" | cut -f1)
            log_info "  ${f##*/} (${SIZE})"
        done
    fi
else
    log_error "  Training failed! Check ${LOG_FILE} for details."
fi
log_info "========================================"

exit ${TRAIN_EXIT}
