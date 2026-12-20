#!/usr/bin/env bash
# Velta Stage B — Day-1 Ascend 950PR CANN ABI & Hardware Probe
#
# Harvests OS/NPU/CANN metadata, libopapi.so exported symbols, exact C prototypes
# from $ASCEND_HOME_PATH/include/aclnnop/, and runs `velta doctor --probe-950`
# plus `velta microbench`, writing a structured report to CANN_950_ABI_PROBE.md.

set -euo pipefail

VELTA_BIN="${VELTA_BIN:-./velta}"
OUT_FILE="${OUT_FILE:-CANN_950_ABI_PROBE.md}"
ASCEND_HOME_OVERRIDE="${ASCEND_HOME_PATH:-}"
DEVICE_ID="${VELTA_DEVICE:-0}"
SKIP_VELTA=0
MAX_SYM_LINES=200

usage() {
    cat <<'EOF'
Usage: tools/probe_950_abi.sh [options]

Options:
  --velta <path>        Path to velta binary (default: ./velta)
  --out <path>          Output markdown report path (default: CANN_950_ABI_PROBE.md)
  --ascend-home <dir>   Override ASCEND_HOME_PATH for CANN libs/headers
  --device <id>         Ascend NPU device index (default: 0)
  --skip-velta          Skip running `velta doctor --probe-950` and `velta microbench`
  -h, --help            Show this help message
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
        --velta)
            require_arg "$@"
            VELTA_BIN="$2"
            shift 2
            ;;
        --out)
            require_arg "$@"
            OUT_FILE="$2"
            shift 2
            ;;
        --ascend-home)
            require_arg "$@"
            ASCEND_HOME_OVERRIDE="$2"
            shift 2
            ;;
        --device)
            require_arg "$@"
            DEVICE_ID="$2"
            shift 2
            ;;
        --skip-velta)
            SKIP_VELTA=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

OUT_DIR="$(dirname "$OUT_FILE")"
if [[ -n "$OUT_DIR" && "$OUT_DIR" != "." ]]; then
    mkdir -p "$OUT_DIR"
fi

# Discover ASCEND_HOME_PATH if not explicitly set.
resolve_ascend_home() {
    if [[ -n "$ASCEND_HOME_OVERRIDE" && -d "$ASCEND_HOME_OVERRIDE" ]]; then
        printf '%s\n' "$ASCEND_HOME_OVERRIDE"
        return 0
    fi
    local candidates=(
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/cann-9.5.0"
        "/usr/local/Ascend/cann-9.3.0"
        "/usr/local/Ascend/cann-9.2.1"
        "/usr/local/Ascend/latest"
    )
    local d
    for d in "${candidates[@]}"; do
        if [[ -d "$d" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    # Wildcard fallback for newer CANN directory names (e.g. /usr/local/Ascend/cann-*)
    shopt -s nullglob
    local globbed=(/usr/local/Ascend/cann-* /usr/local/Ascend/ascend-toolkit/*)
    shopt -u nullglob
    for d in "${globbed[@]}"; do
        if [[ -d "$d" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    printf '%s\n' ""
}

ASCEND_HOME="$(resolve_ascend_home)"

# Locate a CANN shared library by name.
find_cann_lib() {
    local lib_name="$1"
    local search_dirs=()

    if [[ -n "$ASCEND_HOME" ]]; then
        search_dirs+=(
            "$ASCEND_HOME/aarch64-linux/lib64"
            "$ASCEND_HOME/x86_64-linux/lib64"
            "$ASCEND_HOME/lib64"
            "$ASCEND_HOME/runtime/lib64"
            "$ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64"
            "$ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/x86_64"
            "$ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib"
        )
    fi

    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        local -a ld_dirs=()
        local p
        IFS=':' read -r -a ld_dirs <<< "$LD_LIBRARY_PATH"
        for p in "${ld_dirs[@]}"; do
            [[ -n "$p" ]] && search_dirs+=("$p")
        done
    fi

    search_dirs+=(
        "/usr/local/Ascend/ascend-toolkit/latest/lib64"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64"
        "/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64"
        "/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/x86_64"
        "/usr/local/Ascend/driver/lib64"
    )

    local dir
    for dir in "${search_dirs[@]}"; do
        if [[ -f "$dir/$lib_name" ]]; then
            printf '%s\n' "$dir/$lib_name"
            return 0
        fi
    done

    if command -v ldconfig >/dev/null 2>&1; then
        local hit
        hit="$(ldconfig -p 2>/dev/null | awk -v name="$lib_name" '$1 == name { print $NF; exit }' || true)"
        if [[ -n "$hit" && -f "$hit" ]]; then
            printf '%s\n' "$hit"
            return 0
        fi
    fi

    printf '%s\n' ""
}

# Locate include/aclnnop directory.
find_aclnnop_inc_dir() {
    local candidates=()
    if [[ -n "$ASCEND_HOME" ]]; then
        candidates+=(
            "$ASCEND_HOME/include/aclnnop"
            "$ASCEND_HOME/aarch64-linux/include/aclnnop"
            "$ASCEND_HOME/x86_64-linux/include/aclnnop"
        )
    fi
    candidates+=(
        "/usr/local/Ascend/ascend-toolkit/latest/include/aclnnop"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/aclnnop"
    )
    shopt -s nullglob
    candidates+=(/usr/local/Ascend/cann-*/include/aclnnop /usr/local/Ascend/cann-*/aarch64-linux/include/aclnnop)
    shopt -u nullglob

    local d
    for d in "${candidates[@]}"; do
        if [[ -d "$d" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    printf '%s\n' ""
}

find_acl_base_header() {
    local candidates=()
    if [[ -n "$ASCEND_HOME" ]]; then
        candidates+=(
            "$ASCEND_HOME/include/acl/acl_base.h"
            "$ASCEND_HOME/aarch64-linux/include/acl/acl_base.h"
            "$ASCEND_HOME/x86_64-linux/include/acl/acl_base.h"
            "$ASCEND_HOME/runtime/include/acl/acl_base.h"
        )
    fi
    candidates+=(
        "/usr/local/Ascend/ascend-toolkit/latest/include/acl/acl_base.h"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/include/acl/acl_base.h"
    )
    local f
    for f in "${candidates[@]}"; do
        if [[ -f "$f" ]]; then
            printf '%s\n' "$f"
            return 0
        fi
    done
    printf '%s\n' ""
}

LIBASCENDCL="$(find_cann_lib libascendcl.so)"
LIBNNOPBASE="$(find_cann_lib libnnopbase.so)"
LIBOPAPI="$(find_cann_lib libopapi.so)"
ACLNNOP_INC="$(find_aclnnop_inc_dir)"
ACL_BASE_H="$(find_acl_base_header)"

# Extract exported (defined, non-U) aclnn* symbols once for fast grouped grep.
SYM_FILE="$TMP_DIR/libopapi_syms.txt"
NM_RAW="$TMP_DIR/libopapi_nm_raw.txt"
: > "$SYM_FILE"
NM_STATUS="SKIPPED"
if [[ -n "$LIBOPAPI" && -f "$LIBOPAPI" ]]; then
    if command -v nm >/dev/null 2>&1; then
        if nm -D --defined-only "$LIBOPAPI" > "$NM_RAW" 2>/dev/null \
            || nm -D "$LIBOPAPI" > "$NM_RAW" 2>/dev/null; then
            awk 'NF>=3 && $2 != "U" {print $NF}' "$NM_RAW" \
                | { grep -E '^aclnn[A-Za-z0-9_]*$' || true; } \
                | LC_ALL=C sort -u > "$SYM_FILE"
            NM_STATUS="OK"
        else
            NM_STATUS="NM_FAILED"
        fi
    else
        NM_STATUS="MISSING_NM"
    fi
else
    NM_STATUS="MISSING_LIBOPAPI"
fi

emit_sym_group() {
    local title="$1"
    local pattern="$2"
    local matches="$TMP_DIR/sym_matches.txt"

    grep -iE "$pattern" "$SYM_FILE" > "$matches" 2>/dev/null || true
    local count
    count="$(wc -l < "$matches" | tr -d ' ')"

    {
        echo "### ${title} (${count} matches)"
        echo ""
        if [[ "$count" -eq 0 ]]; then
            echo "_No matching \`aclnn*\` symbols found in \`libopapi.so\`._"
        else
            echo '```text'
            head -n "$MAX_SYM_LINES" "$matches"
            if [[ "$count" -gt "$MAX_SYM_LINES" ]]; then
                echo "... (truncated at ${MAX_SYM_LINES} of ${count} matches)"
            fi
            echo '```'
        fi
        echo ""
    } >> "$OUT_FILE"
}

# Extract exact multi-line C prototypes for a given aclnn op prefix from header files.
extract_op_prototypes() {
    local prefix="$1"
    local inc_dir="$2"
    local tmp_out="$TMP_DIR/proto_${prefix}.txt"
    : > "$tmp_out"

    if [[ -z "$inc_dir" || ! -d "$inc_dir" ]]; then
        printf '%s\n' "/* include/aclnnop directory not found */" > "$tmp_out"
        cat "$tmp_out"
        return 0
    fi

    local headers_list="$TMP_DIR/headers_${prefix}.txt"
    find "$inc_dir" -maxdepth 3 -type f -name '*.h' 2>/dev/null | LC_ALL=C sort > "$headers_list" || true

    local hdr
    while IFS= read -r hdr; do
        [[ -z "$hdr" ]] && continue
        if grep -qE "(^|[^A-Za-z0-9_])${prefix}[A-Za-z0-9_]*[[:space:]]*\(" "$hdr" 2>/dev/null; then
            awk -v pfx="$prefix" -v fname="$(basename "$hdr")" '
                BEGIN { in_decl = 0; printed_hdr = 0; }
                {
                    line = $0
                    sub(/\r$/, "", line)
                    if (!in_decl) {
                        if (line !~ /^[[:space:]]*(\/\/|\*)/ && line ~ ("(^|[^A-Za-z0-9_])" pfx "[A-Za-z0-9_]*[[:space:]]*\\(")) {
                            if (!printed_hdr) {
                                printf("/* header: %s */\n", fname)
                                printed_hdr = 1
                            }
                            in_decl = 1
                            print line
                            if (line ~ /\)[[:space:]]*;/) {
                                print ""
                                in_decl = 0
                            }
                        }
                    } else {
                        print line
                        if (line ~ /\)[[:space:]]*;/ || line ~ /;[[:space:]]*$/) {
                            print ""
                            in_decl = 0
                        }
                    }
                }
            ' "$hdr" >> "$tmp_out" || true
        fi
    done < "$headers_list"

    if [[ ! -s "$tmp_out" ]]; then
        printf '/* No C prototype matching %s* found under %s */\n' "$prefix" "$inc_dir" > "$tmp_out"
    fi
    cat "$tmp_out"
}

TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
UNAME_OUT="$(uname -a 2>&1 || true)"
OS_PRETTY="$(awk -F= '/^PRETTY_NAME=/{gsub(/"/,"",$2); print $2; exit}' /etc/os-release 2>/dev/null || true)"
OS_PRETTY="${OS_PRETTY:-unknown}"
GLIBC_VER="$(ldd --version 2>/dev/null | awk 'NR==1{print}' || true)"
GLIBC_VER="${GLIBC_VER:-unknown}"

# Start writing Markdown report
cat > "$OUT_FILE" <<EOF
# CANN Ascend 950PR Day-1 ABI & Hardware Probe

> Generated (UTC): \`${TIMESTAMP_UTC}\`
> Probe Script: \`tools/probe_950_abi.sh\`
> Device Index: \`${DEVICE_ID}\`

## 1. Host & OS Environment

\`\`\`text
uname -a : ${UNAME_OUT}
OS       : ${OS_PRETTY}
GLIBC    : ${GLIBC_VER}
ASCEND_HOME_PATH (resolved): ${ASCEND_HOME:-NOT_FOUND}
\`\`\`

## 2. NPU Hardware & Driver (\`npu-smi\`)

\`\`\`text
EOF

if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info >> "$OUT_FILE" 2>&1 || echo "[warn] npu-smi info exited non-zero" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo "--- npu-smi info -t memory -i ${DEVICE_ID} ---" >> "$OUT_FILE"
    npu-smi info -t memory -i "$DEVICE_ID" >> "$OUT_FILE" 2>&1 || echo "[info] -t memory unavailable" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo "--- npu-smi info -t board -i ${DEVICE_ID} ---" >> "$OUT_FILE"
    npu-smi info -t board -i "$DEVICE_ID" >> "$OUT_FILE" 2>&1 || echo "[info] -t board unavailable" >> "$OUT_FILE"
else
    echo "npu-smi not found in PATH" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<'EOF'
```

## 3. CANN Version Metadata

```text
EOF

VERSION_FOUND=0
VERSION_CANDIDATES=(
    "/usr/local/Ascend/version.txt"
    "/usr/local/Ascend/ascend-toolkit/latest/version.cfg"
    "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info"
    "/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info"
)
if [[ -n "$ASCEND_HOME" ]]; then
    VERSION_CANDIDATES=(
        "/usr/local/Ascend/version.txt"
        "$ASCEND_HOME/version.cfg"
        "$ASCEND_HOME/version.txt"
        "$ASCEND_HOME/aarch64-linux/ascend_toolkit_install.info"
        "$ASCEND_HOME/x86_64-linux/ascend_toolkit_install.info"
        "${VERSION_CANDIDATES[@]}"
    )
fi
shopt -s nullglob
VERSION_CANDIDATES+=(/usr/local/Ascend/cann-*/version.cfg /usr/local/Ascend/cann-*/version.txt)
shopt -u nullglob

SEEN_VER_FILE="$TMP_DIR/seen_ver.txt"
: > "$SEEN_VER_FILE"
for vf in "${VERSION_CANDIDATES[@]}"; do
    if [[ -f "$vf" ]] && ! grep -Fxq "$vf" "$SEEN_VER_FILE" 2>/dev/null; then
        printf '%s\n' "$vf" >> "$SEEN_VER_FILE"
        echo "=== ${vf} ===" >> "$OUT_FILE"
        cat "$vf" >> "$OUT_FILE" 2>&1 || true
        echo "" >> "$OUT_FILE"
        VERSION_FOUND=1
    fi
done
if [[ "$VERSION_FOUND" -eq 0 ]]; then
    echo "No CANN version.txt / version.cfg files found under /usr/local/Ascend or ASCEND_HOME_PATH." >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<EOF
\`\`\`

## 4. CANN Libraries & \`aclDataType\` / \`aclFormat\` Enums

| Artifact | Resolved Path |
| :--- | :--- |
| \`libascendcl.so\` | \`${LIBASCENDCL:-NOT_FOUND}\` |
| \`libnnopbase.so\` | \`${LIBNNOPBASE:-NOT_FOUND}\` |
| \`libopapi.so\` | \`${LIBOPAPI:-NOT_FOUND}\` |
| \`include/aclnnop\` | \`${ACLNNOP_INC:-NOT_FOUND}\` |
| \`acl_base.h\` | \`${ACL_BASE_H:-NOT_FOUND}\` |

\`\`\`c
EOF

if [[ -n "$ACL_BASE_H" && -f "$ACL_BASE_H" ]]; then
    grep -E 'ACL_(FLOAT8|FLOAT4|HIFLOAT8|BF16|INT4|FORMAT_FRACTAL|FORMAT_ND)' "$ACL_BASE_H" >> "$OUT_FILE" 2>&1 \
        || echo "/* No matching ACL enum entries found in acl_base.h */" >> "$OUT_FILE"
else
    echo "/* acl_base.h not found */" >> "$OUT_FILE"
fi

TOTAL_ACLNN_SYMS="$(wc -l < "$SYM_FILE" | tr -d ' ')"

cat >> "$OUT_FILE" <<EOF
\`\`\`

## 5. \`nm -D\` Symbol Probe on \`libopapi.so\`

- Status: \`${NM_STATUS}\`
- Total unique exported \`aclnn*\` symbols: \`${TOTAL_ACLNN_SYMS}\`

EOF

emit_sym_group "5.1 FP8 / DynamicQuant / QuantMatmul" "(Float8|Fp8|HiFloat8|E4M3|E5M2|DynamicQuant|QuantMatmul|QuantBatchMatmul)"
emit_sym_group "5.2 MXFP4 / Fused MxQuant" "(MxQuant|MxFP4|Mxfp4|F4E2M1|E8M0|AddRmsNormDynamicMxQuant|SwigluMxQuant)"
emit_sym_group "5.3 GroupedMatmul & MoE" "(GroupedMatmul|MoeGating|MoeInitRouting|MoeTokenUnpermute|MoeFinalizeRouting)"
emit_sym_group "5.4 Gated DeltaRule / Linear Attention" "(DeltaRule|GatedDeltaRule)"
emit_sym_group "5.5 CausalConv1d" "(CausalConv1d)"
emit_sym_group "5.6 QSA / Sparse & Flash Attention" "(Qsa|Sparse.*Attention|Attention.*Sparse|FlashAttention|PagedAttention)"
emit_sym_group "5.7 MTP / Speculative Decoding" "(Mtp|Specul|Eagle|Draft|VerifyToken)"

cat >> "$OUT_FILE" <<EOF
## 6. Exact C Header Prototypes (\`${ACLNNOP_INC:-NOT_FOUND}\`)

EOF

TARGET_OPS=(
    "aclnnDynamicQuant"
    "aclnnQuantMatmul"
    "aclnnQuantBatchMatmul"
    "aclnnAddRmsNormDynamicMxQuant"
    "aclnnSwigluMxQuant"
    "aclnnGroupedMatmul"
    "aclnnChunkGatedDeltaRule"
    "aclnnCausalConv1d"
)

for op in "${TARGET_OPS[@]}"; do
    {
        echo "### \`${op}*\`"
        echo ""
        echo '```c'
        extract_op_prototypes "$op" "$ACLNNOP_INC"
        echo '```'
        echo ""
    } >> "$OUT_FILE"
done

cat >> "$OUT_FILE" <<EOF
## 7. Velta Live Runtime Probes

EOF

DOCTOR_STATUS="SKIPPED"
MICROBENCH_STATUS="SKIPPED"

if [[ "$SKIP_VELTA" -eq 1 ]]; then
    echo "_Skipped via \`--skip-velta\`._" >> "$OUT_FILE"
elif [[ ! -x "$VELTA_BIN" ]]; then
    DOCTOR_STATUS="MISSING_BINARY"
    MICROBENCH_STATUS="MISSING_BINARY"
    echo "_Velta binary \`${VELTA_BIN}\` not found or not executable; skipped live probes._" >> "$OUT_FILE"
else
    export ASCEND_COREDUMP_SIGNAL=none

    echo "### 7.1 \`${VELTA_BIN} doctor --probe-950\`" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo '```text' >> "$OUT_FILE"
    DOCTOR_CMD=("$VELTA_BIN" doctor --probe-950)
    if [[ "$DEVICE_ID" != "0" ]]; then
        DOCTOR_CMD+=(--device "$DEVICE_ID")
    fi
    if "${DOCTOR_CMD[@]}" >> "$OUT_FILE" 2>&1; then
        DOCTOR_STATUS="PASS"
    else
        DOCTOR_RC=$?
        DOCTOR_STATUS="EXIT_${DOCTOR_RC}"
        echo "[warn] command exited with status ${DOCTOR_RC}" >> "$OUT_FILE"
    fi
    echo '```' >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"

    echo "### 7.2 \`${VELTA_BIN} microbench\`" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo '```text' >> "$OUT_FILE"
    MB_CMD=("$VELTA_BIN" microbench)
    if [[ "$DEVICE_ID" != "0" ]]; then
        MB_CMD+=(--device "$DEVICE_ID")
    fi
    if "${MB_CMD[@]}" >> "$OUT_FILE" 2>&1; then
        MICROBENCH_STATUS="PASS"
    else
        MB_RC=$?
        MICROBENCH_STATUS="EXIT_${MB_RC}"
        echo "[warn] command exited with status ${MB_RC}" >> "$OUT_FILE"
    fi
    echo '```' >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
fi

LIBOPAPI_STATUS="NOT_FOUND"
[[ -n "$LIBOPAPI" ]] && LIBOPAPI_STATUS="FOUND"
ACLNNOP_STATUS="NOT_FOUND"
[[ -n "$ACLNNOP_INC" ]] && ACLNNOP_STATUS="FOUND"

cat >> "$OUT_FILE" <<EOF
## 8. Probe Summary

| Check | Status |
| :--- | :---: |
| \`libopapi.so\` discovery | \`${LIBOPAPI_STATUS}\` |
| \`nm -D\` symbol harvest | \`${NM_STATUS}\` (\`${TOTAL_ACLNN_SYMS}\` ops) |
| \`include/aclnnop\` headers | \`${ACLNNOP_STATUS}\` |
| \`velta doctor --probe-950\` | \`${DOCTOR_STATUS}\` |
| \`velta microbench\` | \`${MICROBENCH_STATUS}\` |
EOF

echo "[probe_950_abi] Report written to ${OUT_FILE}"
