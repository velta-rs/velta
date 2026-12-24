#!/usr/bin/env bash
# Velta V0 — Ascend 910B4 CANN 9.2.1 VMM, Version & Repeatable aclOpExecutor ABI + Live Smoke Probe
#
# Harvests:
#   1. Exact C header prototypes & structs/enums for aclrtGetVersion and CANN VMM APIs (acl_rt.h)
#   2. Exact C header prototypes for aclOpExecutor reuse APIs (aclnn/acl_meta.h, etc.)
#   3. Exact `nm -D` symbol ownership across libascendcl.so, libnnopbase.so, libopapi.so
#   4. Live gcc C smoke tests on device 0 (VMM reserve/alloc/map/H2D/D2H/unmap + Repeatable executor reuse)

set -euo pipefail

OUT_FILE="${OUT_FILE:-CANN_921_V0_VMM_L2_PROBE.md}"
ASCEND_HOME_OVERRIDE="${ASCEND_HOME_PATH:-}"
DEVICE_ID="${VELTA_DEVICE:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_FILE="$2"; shift 2 ;;
        --ascend-home) ASCEND_HOME_OVERRIDE="$2"; shift 2 ;;
        --device) DEVICE_ID="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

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

find_lib() {
    local name="$1"
    local dirs=(
        "${ASCEND_HOME}/aarch64-linux/lib64"
        "${ASCEND_HOME}/x86_64-linux/lib64"
        "${ASCEND_HOME}/lib64"
        "${ASCEND_HOME}/runtime/lib64"
        "${ASCEND_HOME}/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/aarch64"
        "${ASCEND_HOME}/opp/built-in/op_impl/ai_core/tbe/op_api/lib/linux/x86_64"
    )
    local d
    for d in "${dirs[@]}"; do
        if [[ -f "${d}/${name}" ]]; then
            printf '%s\n' "${d}/${name}"
            return 0
        fi
    done
    printf '%s\n' ""
}

find_inc_dir() {
    local dirs=(
        "${ASCEND_HOME}/aarch64-linux/include"
        "${ASCEND_HOME}/x86_64-linux/include"
        "${ASCEND_HOME}/include"
    )
    local d
    for d in "${dirs[@]}"; do
        if [[ -d "$d" ]]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    printf '%s\n' ""
}

LIB_ACL="$(find_lib libascendcl.so)"
LIB_NNOP="$(find_lib libnnopbase.so)"
LIB_OPAPI="$(find_lib libopapi.so)"
INC_DIR="$(find_inc_dir)"

TIMESTAMP_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"

cat > "$OUT_FILE" <<EOF
# CANN 9.2.1 V0 ABI Probe — Version, VMM & Repeatable \`aclOpExecutor\`

> Generated (UTC): \`${TIMESTAMP_UTC}\`
> Device: \`${DEVICE_ID}\` | \`ASCEND_HOME\`: \`${ASCEND_HOME:-NOT_FOUND}\`
> \`INC_DIR\`: \`${INC_DIR:-NOT_FOUND}\`
> \`libascendcl.so\`: \`${LIB_ACL:-NOT_FOUND}\`
> \`libnnopbase.so\`: \`${LIB_NNOP:-NOT_FOUND}\`
> \`libopapi.so\`: \`${LIB_OPAPI:-NOT_FOUND}\`

## 1. \`nm -D\` Symbol Ownership Across Core Libraries

EOF

dump_syms() {
    local title="$1"
    local lib="$2"
    local pat="$3"
    {
        echo "### ${title}"
        echo '```text'
        if [[ -n "$lib" && -f "$lib" ]]; then
            nm -D --defined-only "$lib" 2>/dev/null \
                | awk 'NF>=3 && $2 != "U" {print $NF}' \
                | grep -E "$pat" | LC_ALL=C sort -u || echo "(no matches)"
        else
            echo "(library not found)"
        fi
        echo '```'
        echo ""
    } >> "$OUT_FILE"
}

dump_syms "1.1 libascendcl.so (Version + VMM + Context)" "$LIB_ACL" \
    '^(aclrtGetVersion|aclrtGetSocName|aclrtReserveMemAddress|aclrtReleaseMemAddress|aclrtMallocPhysical|aclrtFreePhysical|aclrtMapMem|aclrtUnmapMem|aclrtMemGetAllocationGranularity|aclrtMemSetAccess|aclrtMemGetAccess|aclrtMemExportToShareableHandle|aclrtMemImportFromShareableHandle|aclrtCreateContext|aclrtDestroyContext|aclrtSetCurrentContext|aclrtGetCurrentContext|aclrtGetDevice)$'

dump_syms "1.2 libnnopbase.so (aclOpExecutor Reuse & TensorAddr)" "$LIB_NNOP" \
    '(Repeatable|TensorAddr|AclOpExecutor|DestroyAclOpExecutor|SetInputTensor|SetOutputTensor|SetDynamic|aclCreateTensor|aclDestroyTensor)'

dump_syms "1.3 libopapi.so (aclOpExecutor Reuse & TensorAddr)" "$LIB_OPAPI" \
    '(Repeatable|TensorAddr|AclOpExecutor|DestroyAclOpExecutor|SetInputTensor|SetOutputTensor|SetDynamic)'

cat >> "$OUT_FILE" <<'EOF'
## 2. Exact Header Prototypes & Struct/Enum Definitions

EOF

extract_header_matches() {
    local title="$1"
    local subdirs="$2"
    local pat="$3"
    {
        echo "### ${title}"
        echo '```c'
        if [[ -n "$INC_DIR" && -d "$INC_DIR" ]]; then
            local found=0
            local rel
            for rel in $subdirs; do
                local target="${INC_DIR}/${rel}"
                [[ -e "$target" ]] || continue
                while IFS= read -r hdr; do
                    if grep -qE "$pat" "$hdr" 2>/dev/null; then
                        found=1
                        echo "/* === ${hdr} === */"
                        grep -n -C 8 -E "$pat" "$hdr" || true
                        echo ""
                    fi
                done < <(find "$target" -maxdepth 4 -type f -name '*.h' 2>/dev/null | LC_ALL=C sort)
            done
            if [[ "$found" -eq 0 ]]; then
                echo "/* no matches in ${INC_DIR} (${subdirs}) */"
            fi
        else
            echo "/* INC_DIR not found */"
        fi
        echo '```'
        echo ""
    } >> "$OUT_FILE"
}

extract_header_matches "2.1 aclrtGetVersion & VMM APIs (acl/acl_rt.h)" "acl" \
    '(aclrtGetVersion|aclrtReserveMemAddress|aclrtReleaseMemAddress|aclrtMallocPhysical|aclrtFreePhysical|aclrtMapMem|aclrtUnmapMem|aclrtMemGetAllocationGranularity|aclrtPhysicalMemProp|aclrtMemLocationType|aclrtMemHandleType|aclrtMemAllocationType|aclrtMemAllocationGranularityMode|aclrtMemMapFlags|aclrtDrvMemHandle)'

extract_header_matches "2.2 aclOpExecutor Repeatable & TensorAddr APIs (aclnn/ & aclnnop/)" "aclnn aclnnop" \
    '(aclSetAclOpExecutorRepeatable|aclSetInputTensorAddr|aclSetOutputTensorAddr|aclSetTensorAddr|aclSetDynamic|aclDestroyAclOpExecutor|aclGetTensorAddr)'

cat >> "$OUT_FILE" <<'EOF'
## 3. Live C Smoke Test (Version + VMM + Repeatable `aclOpExecutor` Benchmark)

EOF

cat > "$TMP_DIR/smoke.c" <<'CEOF'
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_add.h"

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

int main(void) {
    setenv("ASCEND_COREDUMP_SIGNAL", "none", 1);

    int32_t maj = -1, min = -1, patch = -1;
    aclError ret = aclInit(NULL);
    printf("aclInit: %d\n", ret);
    if (ret != 0 && ret != 100002) return 1;

    ret = aclrtSetDevice(0);
    printf("aclrtSetDevice(0): %d\n", ret);
    if (ret != 0) return 1;

    ret = aclrtGetVersion(&maj, &min, &patch);
    printf("aclrtGetVersion: ret=%d version=%d.%d.%d\n", ret, maj, min, patch);
    const char *soc = aclrtGetSocName();
    printf("aclrtGetSocName: %s\n", soc ? soc : "NULL");

    /* --- 1. VMM Live Smoke Test --- */
    printf("\n=== VMM SMOKE ===\n");
    aclrtPhysicalMemProp prop;
    memset(&prop, 0, sizeof(prop));
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop.reserve = 0;

    size_t gran = 0;
    ret = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &gran);
    printf("aclrtMemGetAllocationGranularity(HUGE): ret=%d gran=%zu\n", ret, gran);
    if (ret != 0 || gran == 0) {
        prop.memAttr = ACL_HBM_MEM_NORMAL;
        ret = aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_RECOMMENDED, &gran);
        printf("aclrtMemGetAllocationGranularity(NORMAL): ret=%d gran=%zu\n", ret, gran);
    }

    if (ret == 0 && gran > 0) {
        size_t va_size = gran * 2;
        void *va = NULL;
        ret = aclrtReserveMemAddress(&va, va_size, 0, NULL, 0);
        printf("aclrtReserveMemAddress(%zu): ret=%d va=%p\n", va_size, ret, va);
        if (ret == 0 && va != NULL) {
            aclrtDrvMemHandle h0 = NULL;
            ret = aclrtMallocPhysical(&h0, gran, &prop, 0);
            printf("aclrtMallocPhysical(%zu): ret=%d handle=%p\n", gran, ret, (void*)h0);
            if (ret == 0 && h0 != NULL) {
                ret = aclrtMapMem(va, gran, 0, h0, 0);
                printf("aclrtMapMem: ret=%d\n", ret);
                if (ret == 0) {
                    float h_in[4] = {1.25f, -2.5f, 3.75f, 4.0f};
                    float h_out[4] = {0};
                    ret = aclrtMemcpy(va, gran, h_in, sizeof(h_in), ACL_MEMCPY_HOST_TO_DEVICE);
                    aclError ret2 = aclrtMemcpy(h_out, sizeof(h_out), va, sizeof(h_out), ACL_MEMCPY_DEVICE_TO_HOST);
                    int ok = (ret == 0 && ret2 == 0 && memcmp(h_in, h_out, sizeof(h_in)) == 0);
                    printf("VMM H2D/D2H roundtrip: h2d=%d d2h=%d match=%d\n", ret, ret2, ok);
                    printf("aclrtUnmapMem: %d\n", aclrtUnmapMem(va));
                }
                printf("aclrtFreePhysical: %d\n", aclrtFreePhysical(h0));
            }
            printf("aclrtReleaseMemAddress: %d\n", aclrtReleaseMemAddress(va));
        }
    }

    /* --- 2. Repeatable aclOpExecutor Smoke + Benchmark --- */
    printf("\n=== REPEATABLE EXECUTOR SMOKE ===\n");
    typedef aclnnStatus (*SetRepeatableFn)(aclOpExecutor*);
    typedef aclnnStatus (*SetTensorAddrFn)(aclOpExecutor*, const size_t, aclTensor*, void*);
    SetRepeatableFn fn_rep = (SetRepeatableFn)dlsym(RTLD_DEFAULT, "aclSetAclOpExecutorRepeatable");
    SetTensorAddrFn fn_set_in = (SetTensorAddrFn)dlsym(RTLD_DEFAULT, "aclSetInputTensorAddr");
    SetTensorAddrFn fn_set_out = (SetTensorAddrFn)dlsym(RTLD_DEFAULT, "aclSetOutputTensorAddr");
    SetTensorAddrFn fn_set_any = (SetTensorAddrFn)dlsym(RTLD_DEFAULT, "aclSetTensorAddr");
    printf("dlsym repeatable=%p set_in=%p set_out=%p set_any=%p\n",
           (void*)fn_rep, (void*)fn_set_in, (void*)fn_set_out, (void*)fn_set_any);

    aclrtStream stream = NULL;
    aclrtCreateStream(&stream);
    const int N = 1024;
    const size_t bytes = N * sizeof(float);
    void *da1=NULL, *db1=NULL, *do1=NULL, *da2=NULL, *db2=NULL, *do2=NULL;
    aclrtMalloc(&da1, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&db1, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&do1, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&da2, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&db2, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&do2, bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    float *ha1 = malloc(bytes), *hb1 = malloc(bytes), *ho1 = calloc(N, sizeof(float));
    float *ha2 = malloc(bytes), *hb2 = malloc(bytes), *ho2 = calloc(N, sizeof(float));
    for (int i = 0; i < N; i++) {
        ha1[i] = 1.0f; hb1[i] = 2.0f;
        ha2[i] = 10.0f; hb2[i] = 20.0f;
    }
    aclrtMemcpy(da1, bytes, ha1, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(db1, bytes, hb1, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(da2, bytes, ha2, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(db2, bytes, hb2, bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    int64_t dims[1] = {N};
    int64_t strides[1] = {1};
    float alpha_v = 1.0f;
    aclScalar *alpha = aclCreateScalar(&alpha_v, ACL_FLOAT);
    aclTensor *ta = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, da1);
    aclTensor *tb = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, db1);
    aclTensor *to = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, do1);

    uint64_t ws_sz = 0;
    aclOpExecutor *exec = NULL;
    aclnnStatus st = aclnnAddGetWorkspaceSize(ta, tb, alpha, to, &ws_sz, &exec);
    printf("AddGetWorkspaceSize: st=%d ws_sz=%lu exec=%p\n", st, (unsigned long)ws_sz, (void*)exec);
    void *ws = NULL;
    if (ws_sz > 0) aclrtMalloc(&ws, ws_sz, ACL_MEM_MALLOC_HUGE_FIRST);

    if (st == 0 && exec && fn_rep && fn_set_in && fn_set_out) {
        aclnnStatus rs = fn_rep(exec);
        printf("aclSetAclOpExecutorRepeatable: %d\n", rs);
        aclnnStatus e1 = aclnnAdd(ws, ws_sz, exec, stream);
        aclrtSynchronizeStream(stream);
        aclrtMemcpy(ho1, bytes, do1, bytes, ACL_MEMCPY_DEVICE_TO_HOST);

        aclnnStatus si0 = fn_set_in(exec, 0, ta, da2);
        aclnnStatus si1 = fn_set_in(exec, 1, tb, db2);
        aclnnStatus so0 = fn_set_out(exec, 0, to, do2);
        aclnnStatus e2 = aclnnAdd(ws, ws_sz, exec, stream);
        aclrtSynchronizeStream(stream);
        aclrtMemcpy(ho2, bytes, do2, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
        printf("Run1: e1=%d out1[0]=%.2f (exp 3.00) | SetAddr: %d,%d,%d | Run2: e2=%d out2[0]=%.2f (exp 30.00)\n",
               e1, ho1[0], si0, si1, so0, e2, ho2[0]);

        const int ITERS = 1000;
        double t0 = now_us();
        for (int i = 0; i < ITERS; i++) {
            fn_set_in(exec, 0, ta, (i & 1) ? da1 : da2);
            fn_set_in(exec, 1, tb, (i & 1) ? db1 : db2);
            fn_set_out(exec, 0, to, (i & 1) ? do1 : do2);
            aclnnAdd(ws, ws_sz, exec, stream);
        }
        double t1 = now_us();
        aclrtSynchronizeStream(stream);
        double t2 = now_us();
        printf("Repeatable L2 (1000 iters): host_submit=%.2f us/op, total_with_sync=%.2f us/op\n",
               (t1 - t0) / ITERS, (t2 - t0) / ITERS);

        aclDestroyAclOpExecutor(exec);

        /* Baseline standard two-stage */
        double b0 = now_us();
        for (int i = 0; i < ITERS; i++) {
            aclTensor *xa = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, (i & 1) ? da1 : da2);
            aclTensor *xb = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, (i & 1) ? db1 : db2);
            aclTensor *xo = aclCreateTensor(dims, 1, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 1, (i & 1) ? do1 : do2);
            uint64_t lws = 0;
            aclOpExecutor *lex = NULL;
            aclnnAddGetWorkspaceSize(xa, xb, alpha, xo, &lws, &lex);
            aclnnAdd(ws, lws, lex, stream);
            aclDestroyTensor(xa);
            aclDestroyTensor(xb);
            aclDestroyTensor(xo);
        }
        double b1 = now_us();
        aclrtSynchronizeStream(stream);
        double b2 = now_us();
        printf("Standard 2-stage (1000 iters): host_submit=%.2f us/op, total_with_sync=%.2f us/op\n",
               (b1 - b0) / ITERS, (b2 - b0) / ITERS);
    }

    aclDestroyTensor(ta); aclDestroyTensor(tb); aclDestroyTensor(to);
    aclDestroyScalar(alpha);
    if (ws) aclrtFree(ws);
    aclrtFree(da1); aclrtFree(db1); aclrtFree(do1);
    aclrtFree(da2); aclrtFree(db2); aclrtFree(do2);
    free(ha1); free(hb1); free(ho1); free(ha2); free(hb2); free(ho2);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    return 0;
}
CEOF

{
    echo '```text'
    if command -v gcc >/dev/null 2>&1 && [[ -n "$INC_DIR" && -n "$LIB_ACL" ]]; then
        LIB_DIR_ACL="$(dirname "$LIB_ACL")"
        LIB_DIR_NNOP="$(dirname "$LIB_NNOP")"
        LIB_DIR_OPAPI="$(dirname "$LIB_OPAPI")"
        if gcc -O2 "$TMP_DIR/smoke.c" -o "$TMP_DIR/smoke" \
            -I"$INC_DIR" \
            -L"$LIB_DIR_ACL" -L"$LIB_DIR_NNOP" -L"$LIB_DIR_OPAPI" \
            -Wl,-rpath,"$LIB_DIR_ACL:$LIB_DIR_NNOP:$LIB_DIR_OPAPI" \
            -lascendcl -lnnopbase -lopapi -ldl 2>&1; then
            "$TMP_DIR/smoke" 2>&1 || echo "[warn] smoke exited non-zero ($?)"
        else
            echo "[warn] gcc compile failed (see header mismatches above)"
        fi
    else
        echo "[skip] gcc or CANN headers/libs missing"
    fi
    echo '```'
} >> "$OUT_FILE"

echo "[probe_910b4_v0_vmm_l2] Written to ${OUT_FILE}"
