/*
 * Velta Embedded C-ABI Specification Header (C99 / C++)
 *
 * Pure-Rust zero-Python multi-architecture LLM inference engine for Huawei Ascend NPU.
 * Designed for downstream C, C++, Go (cgo), and Python (ctypes/cffi) integrators.
 *
 * Ownership & Thread-Safety Contract:
 *   - `VeltaEngine*` is an opaque handle backed by a dedicated OS NPU worker thread.
 *   - Multiple host threads may safely call `velta_generate` / `velta_generate_stream`
 *     concurrently on the same `VeltaEngine*` handle (scheduled via interleaved continuous batching).
 *   - Every non-NULL heap string returned by `velta_generate` or `velta_last_error` MUST be
 *     released via `velta_free_string`.
 *   - Destroy the engine cleanly via `velta_engine_free` only after all in-flight calls return.
 */

#ifndef VELTA_H
#define VELTA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VELTA_ABI_VERSION_MAJOR 0
#define VELTA_ABI_VERSION_MINOR 1
#define VELTA_ABI_VERSION_PATCH 0

/** Opaque handle to a loaded Velta inference engine instance. */
typedef struct VeltaEngine VeltaEngine;

/** Status codes returned by Velta C-ABI functions. */
typedef enum VeltaStatus {
    VELTA_OK = 0,
    VELTA_ERR_INVALID_ARG = 1,
    VELTA_ERR_IO = 2,
    VELTA_ERR_CONFIG = 3,
    VELTA_ERR_WEIGHT = 4,
    VELTA_ERR_CRYPTO_AUTH = 5,
    VELTA_ERR_DEVICE = 6,
    VELTA_ERR_OOM = 7,
    VELTA_ERR_RUNTIME = 8,
    VELTA_ERR_CANCELLED = 9
} VeltaStatus;

/** Quantization mode for weight loading (0 = None / auto-detect pre-quantized AWQ/GPTQ). */
typedef enum VeltaQuantMode {
    VELTA_QUANT_NONE = 0,
    VELTA_QUANT_W4A16_SYM = 1,
    VELTA_QUANT_W4A16_ASYM = 2,
    VELTA_QUANT_W8A16_SYM = 3
} VeltaQuantMode;

/** Configuration for `velta_engine_load`. Zero-initialize or call `velta_load_config_default`. */
typedef struct VeltaLoadConfig {
    /** Ascend NPU device ID (0, 1, ...); ignored when `force_cpu == true`. */
    int32_t device_id;
    /** Maximum sequence length supported per active request (default: 4096). */
    size_t max_seq_len;
    /** Maximum concurrent interleaved requests (1..=8, default: 4). */
    size_t max_concurrency;
    /** On-the-fly quantization scheme (0 = auto-detect pre-quantized AWQ/GPTQ or BF16). */
    VeltaQuantMode quant_mode;
    /** Group size for on-the-fly quantization (0 = per-channel, or multiple of 32; default: 128). */
    size_t group_size;
    /** Enable static decode AclGraph capture. */
    bool enable_acl_graph;
    /** Enable Ascend FractalNZ weight pre-packing for dense BF16/F16/I8 projections. */
    bool enable_fractal_nz;
    /** Enable lazy block-allocated PagedAttention KV cache (`block_size = 64`). */
    bool enable_paged_kv;
    /** Optional HBM budget ceiling in GiB for MoE expert offloading (`<= 0.0` disables limit). */
    double max_hbm_gib;
    /** Force CPU mock backend (for testing on hosts without NPU hardware). */
    bool force_cpu;
    /**
     * Optional environment variable name holding the 64-hex-char (32-byte) ChaCha20-Poly1305 key
     * for `.velta-enc.json` encrypted checkpoints (NULL for plaintext checkpoints).
     * NOTE: Raw keys are never passed directly across CLI/config structs.
     */
    const char *key_env_var;
} VeltaLoadConfig;

/** Per-request sampling & generation parameters. */
typedef struct VeltaGenConfig {
    /** Maximum new tokens to generate (clamped to `max_seq_len - prompt_len`). */
    size_t max_tokens;
    /** Sampling temperature (`<= 0.0` selects deterministic greedy argmax). */
    float temperature;
    /** Top-K sampling cutoff (`0` disables top-k). */
    size_t top_k;
    /** Nucleus Top-P probability threshold in `(0.0, 1.0]`. */
    float top_p;
    /** Repetition penalty (`1.0` disables penalty). */
    float repetition_penalty;
    /** Deterministic PRNG seed. */
    uint64_t seed;
    /** Wrap prompt in Qwen ChatML user turn when true. */
    bool apply_chat_template;
} VeltaGenConfig;

/**
 * Streaming token callback invoked on each UTF-8 text delta.
 *
 * IMPORTANT: `utf8_delta` is NOT NUL-terminated; callbacks MUST read strictly `byte_len` bytes
 * and must not retain the pointer after returning.
 *
 * Return `true` to continue generation, or `false` to cancel immediately.
 */
typedef bool (*VeltaStreamCallback)(const char *utf8_delta, size_t byte_len, void *user_data);

/** Populate `out_cfg` with safe default load options. */
void velta_load_config_default(VeltaLoadConfig *out_cfg);

/** Populate `out_cfg` with safe default generation options (greedy, 128 tokens). */
void velta_gen_config_default(VeltaGenConfig *out_cfg);

/**
 * Load a model directory (Qwen3 / Qwen3.5 / Qwen3-MoE, BF16 / AWQ / GPTQ / W4A16 / AEAD-encrypted)
 * and spawn the dedicated NPU worker thread.
 *
 * On success, writes a non-NULL handle into `*out_engine` and returns `VELTA_OK`.
 */
VeltaStatus velta_engine_load(
    const char *model_dir_utf8,
    const VeltaLoadConfig *config,
    VeltaEngine **out_engine
);

/**
 * Run synchronous completion generation for `prompt_utf8`.
 *
 * On success, writes a NUL-terminated heap-allocated UTF-8 response into `*out_text_utf8`
 * (caller MUST free with `velta_free_string`) and returns `VELTA_OK`.
 */
VeltaStatus velta_generate(
    VeltaEngine *engine,
    const char *prompt_utf8,
    const VeltaGenConfig *config,
    char **out_text_utf8
);

/**
 * Run streaming completion generation, invoking `callback` for every UTF-8 token piece.
 * Returning `false` from `callback` cancels generation cleanly and returns `VELTA_ERR_CANCELLED`.
 */
VeltaStatus velta_generate_stream(
    VeltaEngine *engine,
    const char *prompt_utf8,
    const VeltaGenConfig *config,
    VeltaStreamCallback callback,
    void *user_data
);

/**
 * Return a newly allocated UTF-8 copy of the calling thread's last error message, or NULL if none.
 * Caller MUST release non-NULL return values via `velta_free_string`.
 */
char *velta_last_error(void);

/** Free a NUL-terminated string returned by `velta_generate` or `velta_last_error`. NULL is a no-op. */
void velta_free_string(char *s);

/** Synchronize NPU streams, shut down the worker thread, and free `engine`. NULL is a no-op. */
void velta_engine_free(VeltaEngine *engine);

#ifdef __cplusplus
}
#endif

#endif /* VELTA_H */
