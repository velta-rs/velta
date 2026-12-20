#!/usr/bin/env bash
# Velta Day-1 Ascend 950PR Verification Orchestrator (Stages B / C / D / E / F)
#
# Orchestrates:
#   - tools/probe_950_abi.sh
#   - velta doctor --probe-950
#   - velta microbench
#   - tools/eval/run_t1_t5_suite.py (t1-ppl, t2-eval, t3-niah, t4-vlm, t5-serve)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROBE_SCRIPT="${SCRIPT_DIR}/probe_950_abi.sh"
EVAL_SCRIPT="${SCRIPT_DIR}/eval/run_t1_t5_suite.py"

STAGE="B"
VELTA_BIN="${VELTA_BIN:-./velta}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DEVICE_ID="${VELTA_DEVICE:-0}"
MODEL_DIR=""
BASELINE_MODEL_DIR=""
DATASET_PATH=""
GOLDEN_PATH=""
PRECISION="mxfp4"
BASE_URL="http://127.0.0.1:8080"
MODEL_NAME="velta"
SERVER_PID=""
SHAREGPT_JSON=""
NIAH_LENGTHS="65536,131072,262144"
SOAK_SECS="10800"
OUT_DIR=""
USE_EVALSCOPE=0
USE_VLMEVAL=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: tools/verify_950pr.sh [options]

Options:
  --stage <B|C|D|E|F|all>   Stage to execute (default: B)
  --velta <path>            Path to velta binary (default: ./velta)
  --python <bin>            Python 3 executable (default: python3)
  --device <id>             Ascend NPU device index (default: 0)
  --model <dir>             Candidate model directory (for eval-ppl / verify)
  --baseline-model <dir>    Optional BF16 baseline model directory (for T1 PPL drift)
  --dataset <path>          WikiText-2 dataset path (for T1 eval-ppl)
  --golden <file.vgold>     Golden reference file (for `velta verify` in Stage C/D)
  --precision <tier>        Precision tier for T1 drift gate: bf16|fp8|w4a16|mxfp4 (default: mxfp4)
  --base-url <url>          Running `velta serve` OpenAI base URL (default: http://127.0.0.1:8080)
  --model-name <name>       Model identifier sent to /v1/chat/completions (default: velta)
  --server-pid <pid>        Optional PID of `velta serve` for /proc/<pid>/status VmRSS tracking
  --sharegpt-json <path>    ShareGPT JSON dataset path for Stage E/F T5 serving benchmarks
  --niah-lengths <csv>      Context lengths for T3 NIAH (default: 65536,131072,262144)
  --soak-secs <secs>        Stage F chaos soak duration in seconds (default: 10800 = 3h)
  --out-dir <dir>           Directory for logs and reports (default: ./verify_950pr_<utc>)
  --evalscope               Enable EvalScope passthrough during T2
  --vlmeval                 Enable VLMEvalKit passthrough during T4
  --dry-run                 Print commands without executing them
  -h, --help                Show this help message
EOF
}

require_arg() {
    if [[ $# -lt 2 ]]; then
        echo "Option '$1' requires an argument" >&2
        usage >&2
        exit 2
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage) require_arg "$@"; STAGE="$2"; shift 2 ;;
        --velta) require_arg "$@"; VELTA_BIN="$2"; shift 2 ;;
        --python) require_arg "$@"; PYTHON_BIN="$2"; shift 2 ;;
        --device) require_arg "$@"; DEVICE_ID="$2"; shift 2 ;;
        --model) require_arg "$@"; MODEL_DIR="$2"; shift 2 ;;
        --baseline-model) require_arg "$@"; BASELINE_MODEL_DIR="$2"; shift 2 ;;
        --dataset) require_arg "$@"; DATASET_PATH="$2"; shift 2 ;;
        --golden) require_arg "$@"; GOLDEN_PATH="$2"; shift 2 ;;
        --precision) require_arg "$@"; PRECISION="$2"; shift 2 ;;
        --base-url) require_arg "$@"; BASE_URL="$2"; shift 2 ;;
        --model-name) require_arg "$@"; MODEL_NAME="$2"; shift 2 ;;
        --server-pid) require_arg "$@"; SERVER_PID="$2"; shift 2 ;;
        --sharegpt-json) require_arg "$@"; SHAREGPT_JSON="$2"; shift 2 ;;
        --niah-lengths) require_arg "$@"; NIAH_LENGTHS="$2"; shift 2 ;;
        --soak-secs) require_arg "$@"; SOAK_SECS="$2"; shift 2 ;;
        --out-dir) require_arg "$@"; OUT_DIR="$2"; shift 2 ;;
        --evalscope) USE_EVALSCOPE=1; shift ;;
        --vlmeval) USE_VLMEVAL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_BIN="python"
    fi
fi

STAGE_UPPER="$(printf '%s' "$STAGE" | tr '[:lower:]' '[:upper:]')"
case "$STAGE_UPPER" in
    B|C|D|E|F|ALL) ;;
    *)
        echo "Invalid --stage '$STAGE' (expected B, C, D, E, F, or all)" >&2
        exit 2
        ;;
esac

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="./verify_950pr_$(date -u '+%Y%m%dT%H%M%SZ')"
fi
mkdir -p "$OUT_DIR"
SUMMARY_MD="${OUT_DIR}/VERIFY_950PR_SUMMARY.md"

export ASCEND_COREDUMP_SIGNAL=none

cat > "$SUMMARY_MD" <<EOF
# Velta Ascend 950PR Verification Run (Stage ${STAGE_UPPER})

> UTC Start: \`$(date -u '+%Y-%m-%dT%H:%M:%SZ')\`
> Velta Binary: \`${VELTA_BIN}\` | Device: \`${DEVICE_ID}\` | Dry-Run: \`${DRY_RUN}\`

| Step | Status | Log / Artifact |
| :--- | :---: | :--- |
EOF

FAIL_COUNT=0

run_step() {
    local label="$1"
    local log_file="$2"
    shift 2

    echo ""
    echo "=== [verify_950pr] ${label} ==="
    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run]'
        printf ' %q' "$@"
        printf '\n'
        echo "| ${label} | \`DRY_RUN\` | \`${log_file}\` |" >> "$SUMMARY_MD"
        return 0
    fi

    set +e
    "$@" 2>&1 | tee "$log_file"
    local rc="${PIPESTATUS[0]}"
    set -e

    if [[ "$rc" -eq 0 ]]; then
        echo "| ${label} | **PASS** | \`${log_file}\` |" >> "$SUMMARY_MD"
    else
        echo "| ${label} | **FAIL (rc=${rc})** | \`${log_file}\` |" >> "$SUMMARY_MD"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
    return 0
}

run_t1_ppl_if_configured() {
    local tag="$1"
    if [[ -z "$MODEL_DIR" ]]; then
        echo "[verify_950pr] Skipping ${tag} T1 PPL (--model not supplied)."
        echo "| ${tag} T1 PPL | \`SKIP\` | — |" >> "$SUMMARY_MD"
        return 0
    fi
    local cmd=(
        "$PYTHON_BIN" "$EVAL_SCRIPT" t1-ppl
        --velta "$VELTA_BIN"
        --model "$MODEL_DIR"
        --precision "$PRECISION"
        --device "$DEVICE_ID"
        --out-json "${OUT_DIR}/${tag}_t1_ppl.json"
        --out-md "${OUT_DIR}/${tag}_t1_ppl.md"
    )
    [[ -n "$BASELINE_MODEL_DIR" ]] && cmd+=(--baseline-model "$BASELINE_MODEL_DIR")
    [[ -n "$DATASET_PATH" ]] && cmd+=(--text-file "$DATASET_PATH")
    run_step "${tag}: T1 PPL (${PRECISION})" "${OUT_DIR}/${tag}_t1_ppl.log" "${cmd[@]}"
}

run_t2_eval() {
    local tag="$1"
    local cmd=(
        "$PYTHON_BIN" "$EVAL_SCRIPT" t2-eval
        --base-url "$BASE_URL"
        --model "$MODEL_NAME"
        --out-json "${OUT_DIR}/${tag}_t2_eval.json"
        --out-md "${OUT_DIR}/${tag}_t2_eval.md"
    )
    [[ "$USE_EVALSCOPE" -eq 1 ]] && cmd+=(--evalscope)
    run_step "${tag}: T2 Eval + BFCL" "${OUT_DIR}/${tag}_t2_eval.log" "${cmd[@]}"
}

run_t3_niah() {
    local tag="$1"
    local lengths="$2"
    local cmd=(
        "$PYTHON_BIN" "$EVAL_SCRIPT" t3-niah
        --base-url "$BASE_URL"
        --model "$MODEL_NAME"
        --lengths "$lengths"
        --depths "10,50,90"
        --sample-npu-smi
        --device "$DEVICE_ID"
        --out-json "${OUT_DIR}/${tag}_t3_niah.json"
        --out-md "${OUT_DIR}/${tag}_t3_niah.md"
    )
    run_step "${tag}: T3 NIAH (${lengths})" "${OUT_DIR}/${tag}_t3_niah.log" "${cmd[@]}"
}

run_t4_vlm() {
    local tag="$1"
    local cmd=(
        "$PYTHON_BIN" "$EVAL_SCRIPT" t4-vlm
        --base-url "$BASE_URL"
        --model "$MODEL_NAME"
        --out-json "${OUT_DIR}/${tag}_t4_vlm.json"
        --out-md "${OUT_DIR}/${tag}_t4_vlm.md"
    )
    [[ "$USE_VLMEVAL" -eq 1 ]] && cmd+=(--vlmeval)
    run_step "${tag}: T4 VLM" "${OUT_DIR}/${tag}_t4_vlm.log" "${cmd[@]}"
}

run_t5_serve() {
    local tag="$1"
    local conc_list="$2"
    local num_prompts="$3"
    local chaos_rate="$4"
    local duration="$5"
    local cmd=(
        "$PYTHON_BIN" "$EVAL_SCRIPT" t5-serve
        --base-url "$BASE_URL"
        --model "$MODEL_NAME"
        --concurrency-list "$conc_list"
        --num-prompts "$num_prompts"
        --chaos-abort-rate "$chaos_rate"
        --duration-secs "$duration"
        --sample-npu-smi
        --device "$DEVICE_ID"
        --out-json "${OUT_DIR}/${tag}_t5_serve.json"
        --out-md "${OUT_DIR}/${tag}_t5_serve.md"
    )
    [[ -n "$SHAREGPT_JSON" ]] && cmd+=(--sharegpt-json "$SHAREGPT_JSON")
    [[ -n "$SERVER_PID" ]] && cmd+=(--server-pid "$SERVER_PID")
    run_step "${tag}: T5 Serve (conc=${conc_list}, chaos=${chaos_rate}, dur=${duration}s)" \
        "${OUT_DIR}/${tag}_t5_serve.log" "${cmd[@]}"
}

run_stage_b() {
    run_step "Stage B: CANN 950 ABI Probe" "${OUT_DIR}/stage_b_probe.log" \
        bash "$PROBE_SCRIPT" --velta "$VELTA_BIN" --device "$DEVICE_ID" --skip-velta --out "${OUT_DIR}/CANN_950_ABI_PROBE.md"

    local doc_cmd=("$VELTA_BIN" doctor --probe-950)
    [[ "$DEVICE_ID" != "0" ]] && doc_cmd+=(--device "$DEVICE_ID")
    run_step "Stage B: velta doctor --probe-950" "${OUT_DIR}/stage_b_doctor.log" "${doc_cmd[@]}"

    local mb_cmd=("$VELTA_BIN" microbench)
    [[ "$DEVICE_ID" != "0" ]] && mb_cmd+=(--device "$DEVICE_ID")
    run_step "Stage B: velta microbench" "${OUT_DIR}/stage_b_microbench.log" "${mb_cmd[@]}"

    run_step "Stage B: Eval Harness Self-Test" "${OUT_DIR}/stage_b_selftest.log" \
        "$PYTHON_BIN" "$EVAL_SCRIPT" --self-test
}

run_stage_c() {
    if [[ -n "$MODEL_DIR" && -n "$GOLDEN_PATH" ]]; then
        run_step "Stage C: Golden-Diff Parity" "${OUT_DIR}/stage_c_verify.log" \
            "$VELTA_BIN" verify --model "$MODEL_DIR" --golden "$GOLDEN_PATH" --min-cosine 0.9995 --device "$DEVICE_ID"
    else
        echo "| Stage C: Golden-Diff Parity | \`SKIP\` | — |" >> "$SUMMARY_MD"
    fi
    run_t1_ppl_if_configured "stage_c"
    run_t2_eval "stage_c"
    run_t5_serve "stage_c" "1,4" 16 0.0 0
}

run_stage_d() {
    if [[ -n "$MODEL_DIR" && -n "$GOLDEN_PATH" ]]; then
        run_step "Stage D: Qwen4 Golden-Diff" "${OUT_DIR}/stage_d_verify.log" \
            "$VELTA_BIN" verify --model "$MODEL_DIR" --golden "$GOLDEN_PATH" --min-cosine 0.9995 --device "$DEVICE_ID"
    fi
    run_t1_ppl_if_configured "stage_d"
    run_t2_eval "stage_d"
    run_t3_niah "stage_d" "$NIAH_LENGTHS"
    run_t4_vlm "stage_d"
    run_t5_serve "stage_d" "1,4" 16 0.0 0
}

run_stage_e() {
    run_t1_ppl_if_configured "stage_e"
    run_t2_eval "stage_e"
    run_t5_serve "stage_e" "1,4,16,32,64" 32 0.0 0
}

run_stage_f() {
    run_t2_eval "stage_f"
    run_t3_niah "stage_f" "$NIAH_LENGTHS"
    run_t4_vlm "stage_f"
    run_t5_serve "stage_f_soak" "8" 0 0.15 "$SOAK_SECS"
}

case "$STAGE_UPPER" in
    B) run_stage_b ;;
    C) run_stage_c ;;
    D) run_stage_d ;;
    E) run_stage_e ;;
    F) run_stage_f ;;
    ALL)
        run_stage_b
        run_stage_c
        run_stage_d
        run_stage_e
        run_stage_f
        ;;
esac

echo "" >> "$SUMMARY_MD"
echo "Completed (UTC): \`$(date -u '+%Y-%m-%dT%H:%M:%SZ')\` | Failed Steps: \`${FAIL_COUNT}\`" >> "$SUMMARY_MD"

echo ""
echo "[verify_950pr] Summary written to ${SUMMARY_MD} (failed steps: ${FAIL_COUNT})"
if [[ "$FAIL_COUNT" -ne 0 ]]; then
    exit 1
fi
