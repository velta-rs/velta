#!/usr/bin/env bash
# Velta Route C Phase 1 — Ascend 910B4 CANN 9.2.1 Tier-1 ABI & Zero-set_env.sh Probe
#
# Harvests OS/NPU/CANN metadata, zero-set_env.sh library discovery audit,
# `velta-doctor` live runs (clean env + standard env), acl_base.h / acl_rt.h
# definitions, libascendcl.so aclrtMemcpy2d check, and libopapi.so symbols +
# exact multi-line C prototypes for every P0/P1 Tier-1 candidate in
# docs/CANDLE_BACKEND_GAP.md Section 7.

set -euo pipefail

DOCTOR_BIN="${DOCTOR_BIN:-./velta-doctor}"
OUT_FILE="${OUT_FILE:-CANN_921_TIER1_ABI_PROBE.md}"
ASCEND_HOME_OVERRIDE="${ASCEND_HOME_PATH:-}"
DEVICE_ID="${VELTA_DEVICE:-0}"
SKIP_DOCTOR=0

usage() {
    cat <<'EOF'
Usage: tools/probe_910b4_tier1_abi.sh [options]

Options:
  --doctor-bin <path>   Path to velta-doctor binary (default: ./velta-doctor)
  --out <path>          Output markdown report path (default: CANN_921_TIER1_ABI_PROBE.md)
  --ascend-home <dir>   Override ASCEND_HOME_PATH for CANN libs/headers
  --device <id>         Ascend NPU device index (default: 0)
  --skip-doctor         Skip running `velta-doctor` live checks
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
        --doctor-bin)
            require_arg "$@"
            DOCTOR_BIN="$2"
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
        --skip-doctor)
            SKIP_DOCTOR=1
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

resolve_ascend_home() {
    if [[ -n "$ASCEND_HOME_OVERRIDE" && -d "$ASCEND_HOME_OVERRIDE" ]]; then
        printf '%s\n' "$ASCEND_HOME_OVERRIDE"
        return 0
    fi
    local candidates=(
        "/usr/local/Ascend/cann/latest"
        "/usr/local/Ascend/ascend-toolkit/latest"
        "/usr/local/Ascend/nnrt/latest"
        "/usr/local/Ascend/cann-9.2.1"
    )
    local d
    for d in "${candidates[@]}"; do
        if [[ -d "$d" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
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
        "/usr/local/Ascend/cann-9.2.1/aarch64-linux/lib64"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64"
        "/usr/local/Ascend/ascend-toolkit/latest/lib64"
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
        if [[ -n "$hit" && -f "$hit" && "$hit" != */stub/* ]]; then
            printf '%s\n' "$hit"
            return 0
        fi
    fi

    printf '%s\n' ""
}

find_header_dir() {
    local rel="$1"
    local candidates=()
    if [[ -n "$ASCEND_HOME" ]]; then
        candidates+=(
            "$ASCEND_HOME/$rel"
            "$ASCEND_HOME/aarch64-linux/$rel"
            "$ASCEND_HOME/x86_64-linux/$rel"
            "$ASCEND_HOME/runtime/$rel"
        )
    fi
    candidates+=(
        "/usr/local/Ascend/cann-9.2.1/aarch64-linux/$rel"
        "/usr/local/Ascend/ascend-toolkit/latest/$rel"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/$rel"
    )
    shopt -s nullglob
    candidates+=(/usr/local/Ascend/cann-*/"$rel" /usr/local/Ascend/cann-*/aarch64-linux/"$rel")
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

LIBASCENDCL="$(find_cann_lib libascendcl.so)"
LIBNNOPBASE="$(find_cann_lib libnnopbase.so)"
LIBOPAPI="$(find_cann_lib libopapi.so)"
ACLNNOP_INC="$(find_header_dir include/aclnnop)"
ACL_INC="$(find_header_dir include/acl)"

extract_exported_syms() {
    local so_path="$1"
    local out_path="$2"
    local pattern="$3"
    : > "$out_path"
    if [[ -z "$so_path" || ! -f "$so_path" ]]; then
        return 1
    fi
    if ! command -v nm >/dev/null 2>&1; then
        return 2
    fi
    local raw="$TMP_DIR/nm_$(basename "$so_path").txt"
    if nm -D --defined-only "$so_path" > "$raw" 2>/dev/null \
        || nm -D "$so_path" > "$raw" 2>/dev/null; then
        awk 'NF>=3 && $2 != "U" {print $NF}' "$raw" \
            | { grep -E "$pattern" || true; } \
            | LC_ALL=C sort -u > "$out_path"
        return 0
    fi
    return 3
}

OPAPI_SYMS="$TMP_DIR/libopapi_syms.txt"
ASCENDCL_SYMS="$TMP_DIR/libascendcl_memcpy2d_syms.txt"
OPAPI_NM_RC=0
extract_exported_syms "$LIBOPAPI" "$OPAPI_SYMS" '^aclnn[A-Za-z0-9_]*$' || OPAPI_NM_RC=$?
ASCENDCL_NM_RC=0
extract_exported_syms "$LIBASCENDCL" "$ASCENDCL_SYMS" 'aclrtMemcpy2d' || ASCENDCL_NM_RC=$?

HEADERS_LIST="$TMP_DIR/aclnnop_headers.txt"
: > "$HEADERS_LIST"
if [[ -n "$ACLNNOP_INC" && -d "$ACLNNOP_INC" ]]; then
    find "$ACLNNOP_INC" -maxdepth 3 -type f -name '*.h' 2>/dev/null | LC_ALL=C sort > "$HEADERS_LIST" || true
fi

extract_op_prototypes() {
    local prefix="$1"
    local tmp_out="$TMP_DIR/proto_${prefix}.txt"
    : > "$tmp_out"

    if [[ ! -s "$HEADERS_LIST" ]]; then
        printf '%s\n' "/* include/aclnnop headers not found */" > "$tmp_out"
        cat "$tmp_out"
        return 0
    fi

    local hdr
    while IFS= read -r hdr; do
        [[ -z "$hdr" ]] && continue
        if grep -qE "(^|[^A-Za-z0-9_])${prefix}(GetWorkspaceSize)?[[:space:]]*\(" "$hdr" 2>/dev/null; then
            awk -v pfx="$prefix" -v fname="$(basename "$hdr")" '
                BEGIN { in_decl = 0; printed_hdr = 0; }
                {
                    line = $0
                    sub(/\r$/, "", line)
                    if (!in_decl) {
                        if (line !~ /^[[:space:]]*(\/\/|\*)/ && line ~ ("(^|[^A-Za-z0-9_])" pfx "(GetWorkspaceSize)?[[:space:]]*\\(")) {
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
    done < "$HEADERS_LIST"

    if [[ ! -s "$tmp_out" ]]; then
        printf '/* No exact prototype matching %s / %sGetWorkspaceSize found */\n' "$prefix" "$prefix" > "$tmp_out"
    fi
    cat "$tmp_out"
}

check_sym_pair() {
    local op="$1"
    local ws_hit="NO"
    local exec_hit="NO"
    if [[ -s "$OPAPI_SYMS" ]]; then
        grep -Fxq "${op}GetWorkspaceSize" "$OPAPI_SYMS" && ws_hit="YES" || true
        grep -Fxq "${op}" "$OPAPI_SYMS" && exec_hit="YES" || true
    fi
    printf '%s|%s' "$ws_hit" "$exec_hit"
}

TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
UNAME_OUT="$(uname -a 2>&1 || true)"
OS_PRETTY="$(awk -F= '/^PRETTY_NAME=/{gsub(/"/,"",$2); print $2; exit}' /etc/os-release 2>/dev/null || true)"
OS_PRETTY="${OS_PRETTY:-unknown}"
GLIBC_VER="$(ldd --version 2>/dev/null | awk 'NR==1{print}' || true)"
GLIBC_VER="${GLIBC_VER:-unknown}"

cat > "$OUT_FILE" <<EOF
# CANN 9.2.1 Tier-1 ABI & Zero-set_env.sh Probe (Ascend 910B4)

> Generated (UTC): \`${TIMESTAMP_UTC}\`
> Probe Script: \`tools/probe_910b4_tier1_abi.sh\`
> Device Index: \`${DEVICE_ID}\`

## 1. Host, OS, NPU & CANN Version

\`\`\`text
uname -a : ${UNAME_OUT}
OS       : ${OS_PRETTY}
GLIBC    : ${GLIBC_VER}
ASCEND_HOME (resolved): ${ASCEND_HOME:-NOT_FOUND}
\`\`\`

### 1.1 \`npu-smi info\`

\`\`\`text
EOF

if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info >> "$OUT_FILE" 2>&1 || echo "[warn] npu-smi info exited non-zero" >> "$OUT_FILE"
else
    echo "npu-smi not found" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<'EOF'
```

### 1.2 CANN Version Files

```text
EOF

VER_FOUND=0
for vf in \
    /usr/local/Ascend/version.txt \
    /usr/local/Ascend/cann-9.2.1/version.cfg \
    /usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_toolkit_install.info \
    /usr/local/Ascend/ascend-toolkit/latest/version.cfg \
    /usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info; do
    if [[ -f "$vf" ]]; then
        echo "=== ${vf} ===" >> "$OUT_FILE"
        cat "$vf" >> "$OUT_FILE" 2>&1 || true
        echo "" >> "$OUT_FILE"
        VER_FOUND=1
    fi
done
if [[ "$VER_FOUND" -eq 0 ]]; then
    echo "No CANN version files found." >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<EOF
\`\`\`

## 2. Zero-\`set_env.sh\` Environment Audit

### 2.1 \`/usr/local/Ascend\` Directory Layout (depth <= 2)

\`\`\`text
EOF

if [[ -d /usr/local/Ascend ]]; then
    find /usr/local/Ascend -maxdepth 2 \( -type d -o -type l \) 2>/dev/null | LC_ALL=C sort >> "$OUT_FILE" || true
else
    echo "/usr/local/Ascend not found" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<'EOF'
```

### 2.2 `ldconfig -p` Ascend Entries & `/etc/ld.so.conf.d/*`

```text
EOF

if command -v ldconfig >/dev/null 2>&1; then
    ldconfig -p 2>/dev/null | grep -iE 'ascend|nnopbase|opapi|hal|hccl' >> "$OUT_FILE" || echo "(no Ascend entries in ldconfig -p)" >> "$OUT_FILE"
else
    echo "ldconfig not found" >> "$OUT_FILE"
fi
echo "--- /etc/ld.so.conf.d/* ---" >> "$OUT_FILE"
grep -riE 'ascend' /etc/ld.so.conf.d/ >> "$OUT_FILE" 2>/dev/null || echo "(no Ascend entries in /etc/ld.so.conf.d/)" >> "$OUT_FILE"

cat >> "$OUT_FILE" <<'EOF'
```

### 2.3 `set_env.sh` Export Summary (Variable Names & Paths Only)

```text
EOF

SETENV_FOUND=0
for se in \
    /usr/local/Ascend/cann-9.2.1/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh; do
    if [[ -f "$se" ]]; then
        echo "=== ${se} ===" >> "$OUT_FILE"
        grep -E '^[[:space:]]*export[[:space:]]+(ASCEND_|LD_LIBRARY_PATH|PYTHONPATH|PATH|TOOLCHAIN_HOME)' "$se" >> "$OUT_FILE" 2>/dev/null || true
        SETENV_FOUND=1
    fi
done
if [[ "$SETENV_FOUND" -eq 0 ]]; then
    echo "No set_env.sh found in standard locations." >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<EOF
\`\`\`

## 3. Standalone \`velta-doctor\` Live Runs

EOF

CLEAN_DOCTOR_STATUS="SKIPPED"
STD_DOCTOR_STATUS="SKIPPED"

if [[ "$SKIP_DOCTOR" -eq 1 ]]; then
    echo "_Skipped via \`--skip-doctor\`._" >> "$OUT_FILE"
elif [[ ! -x "$DOCTOR_BIN" ]]; then
    CLEAN_DOCTOR_STATUS="MISSING_BINARY"
    STD_DOCTOR_STATUS="MISSING_BINARY"
    echo "_Binary \`${DOCTOR_BIN}\` not found or not executable._" >> "$OUT_FILE"
else
    echo "### 3.1 Clean Environment (\`env -i\`, No \`set_env.sh\`)" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo '```text' >> "$OUT_FILE"
    if env -i PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" HOME="${HOME:-/root}" \
        "$DOCTOR_BIN" --device "$DEVICE_ID" --probe-950 >> "$OUT_FILE" 2>&1; then
        CLEAN_DOCTOR_STATUS="PASS"
    else
        RC=$?
        CLEAN_DOCTOR_STATUS="EXIT_${RC}"
        echo "[warn] clean-env velta-doctor exited with status ${RC}" >> "$OUT_FILE"
    fi
    echo '```' >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"

    echo "### 3.2 Standard Environment" >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
    echo '```text' >> "$OUT_FILE"
    if "$DOCTOR_BIN" --device "$DEVICE_ID" --probe-950 >> "$OUT_FILE" 2>&1; then
        STD_DOCTOR_STATUS="PASS"
    else
        RC=$?
        STD_DOCTOR_STATUS="EXIT_${RC}"
        echo "[warn] standard-env velta-doctor exited with status ${RC}" >> "$OUT_FILE"
    fi
    echo '```' >> "$OUT_FILE"
    echo "" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<EOF
## 4. Resolved Libraries, \`acl_base.h\` \`aclDataType\`, & \`aclrtMemcpy2d\`

| Artifact | Path |
| :--- | :--- |
| \`libascendcl.so\` | \`${LIBASCENDCL:-NOT_FOUND}\` |
| \`libnnopbase.so\` | \`${LIBNNOPBASE:-NOT_FOUND}\` |
| \`libopapi.so\` | \`${LIBOPAPI:-NOT_FOUND}\` |
| \`include/acl\` | \`${ACL_INC:-NOT_FOUND}\` |
| \`include/aclnnop\` | \`${ACLNNOP_INC:-NOT_FOUND}\` |

### 4.1 \`aclDataType\` Enum (\`acl_base.h\`)

\`\`\`c
EOF

if [[ -n "$ACL_INC" && -f "$ACL_INC/acl_base.h" ]]; then
    awk '
        /typedef enum/ { buf = $0 "\n"; in_enum = 1; next }
        in_enum {
            buf = buf $0 "\n"
            if (/\} *aclDataType *;/) { printf "%s", buf; in_enum = 0; buf = "" }
            else if (/\}/) { in_enum = 0; buf = "" }
        }
    ' "$ACL_INC/acl_base.h" >> "$OUT_FILE" || true
else
    echo "/* acl_base.h not found */" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<'EOF'
```

### 4.2 `aclrtMemcpy2d*` (`acl_rt.h` & `libascendcl.so`)

```c
EOF

if [[ -n "$ACL_INC" && -f "$ACL_INC/acl_rt.h" ]]; then
    awk '
        BEGIN { in_decl = 0 }
        {
            line = $0
            sub(/\r$/, "", line)
            if (!in_decl && line !~ /^[[:space:]]*(\/\/|\*)/ && line ~ /aclrtMemcpy2d[A-Za-z0-9_]*[[:space:]]*\(/) {
                in_decl = 1
                print line
                if (line ~ /\)[[:space:]]*;/) { print ""; in_decl = 0 }
            } else if (in_decl) {
                print line
                if (line ~ /\)[[:space:]]*;/ || line ~ /;[[:space:]]*$/) { print ""; in_decl = 0 }
            }
        }
    ' "$ACL_INC/acl_rt.h" >> "$OUT_FILE" || true
else
    echo "/* acl_rt.h not found */" >> "$OUT_FILE"
fi

cat >> "$OUT_FILE" <<'EOF'
```

```text
EOF

if [[ "$ASCENDCL_NM_RC" -eq 0 && -s "$ASCENDCL_SYMS" ]]; then
    cat "$ASCENDCL_SYMS" >> "$OUT_FILE"
else
    echo "(no aclrtMemcpy2d symbols found; nm_rc=${ASCENDCL_NM_RC})" >> "$OUT_FILE"
fi

TOTAL_OPAPI_SYMS=0
[[ -f "$OPAPI_SYMS" ]] && TOTAL_OPAPI_SYMS="$(wc -l < "$OPAPI_SYMS" | tr -d ' ')"

cat >> "$OUT_FILE" <<EOF
\`\`\`

## 5. Tier-1 P0/P1 Candidate Symbol Matrix (\`libopapi.so\`, total=\`${TOTAL_OPAPI_SYMS}\`, nm_rc=\`${OPAPI_NM_RC}\`)

| Operator | \`GetWorkspaceSize\` | Exec |
| :--- | :---: | :---: |
EOF

TIER1_OPS=(
    aclnnLog
    aclnnSin
    aclnnCos
    aclnnAbs
    aclnnNeg
    aclnnReciprocal
    aclnnSqrt
    aclnnGelu
    aclnnErf
    aclnnRelu
    aclnnTanh
    aclnnFloor
    aclnnCeil
    aclnnRound
    aclnnSign
    aclnnMaximum
    aclnnMinimum
    aclnnEqTensor
    aclnnNeTensor
    aclnnLeTensor
    aclnnGeTensor
    aclnnLtTensor
    aclnnGtTensor
    aclnnReduceSum
    aclnnMin
    aclnnMinDim
    aclnnAmin
    aclnnMax
    aclnnMaxDim
    aclnnAmax
    aclnnArgMin
    aclnnArgMax
    aclnnSWhere
    aclnnAdds
    aclnnPowTensorScalar
    aclnnElu
    aclnnInplaceFillScalar
    aclnnIndexSelect
    aclnnGather
    aclnnInplaceScatter
    aclnnScatter
    aclnnInplaceScatterAdd
    aclnnScatterAdd
    aclnnIndexAdd
    aclnnInplaceIndexAdd
    aclnnConvolution
    aclnnAvgPool2d
    aclnnMaxPool2d
    aclnnUpsampleNearest1d
    aclnnUpsampleNearest2d
    aclnnUpsampleBilinear2d
    aclnnInplaceUniform
    aclnnInplaceNormal
)

for op in "${TIER1_OPS[@]}"; do
    pair="$(check_sym_pair "$op")"
    ws_ok="${pair%%|*}"
    exec_ok="${pair##*|}"
    echo "| \`${op}\` | ${ws_ok} | ${exec_ok} |" >> "$OUT_FILE"
done

cat >> "$OUT_FILE" <<EOF

## 6. Exact C Header Prototypes (\`${ACLNNOP_INC:-NOT_FOUND}\`)

EOF

for op in "${TIER1_OPS[@]}"; do
    {
        echo "### \`${op}\`"
        echo ""
        echo '```c'
        extract_op_prototypes "$op"
        echo '```'
        echo ""
    } >> "$OUT_FILE"
done

cat >> "$OUT_FILE" <<EOF
## 7. Summary

| Check | Status |
| :--- | :---: |
| \`libopapi.so\` symbol scan | \`${TOTAL_OPAPI_SYMS}\` exported \`aclnn*\` symbols (rc=\`${OPAPI_NM_RC}\`) |
| \`velta-doctor\` (clean \`env -i\`) | \`${CLEAN_DOCTOR_STATUS}\` |
| \`velta-doctor\` (standard env) | \`${STD_DOCTOR_STATUS}\` |
EOF

echo "[probe_910b4_tier1_abi] Report written to ${OUT_FILE}"
