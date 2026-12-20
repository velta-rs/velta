#!/usr/bin/env python3
"""Zero-dependency Python ctypes integration test for Velta C-ABI (`libvelta.so` / `velta.dll`)."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import threading

# Exact `enum VeltaStatus` values from `include/velta.h`
VELTA_OK = 0
VELTA_ERR_INVALID_ARG = 1
VELTA_ERR_IO = 2
VELTA_ERR_CONFIG = 3
VELTA_ERR_WEIGHT = 4
VELTA_ERR_CRYPTO_AUTH = 5
VELTA_ERR_DEVICE = 6
VELTA_ERR_OOM = 7
VELTA_ERR_RUNTIME = 8
VELTA_ERR_CANCELLED = 9

# Exact `enum VeltaQuantMode` values from `include/velta.h`
VELTA_QUANT_NONE = 0
VELTA_QUANT_W4A16_SYM = 1
VELTA_QUANT_W4A16_ASYM = 2
VELTA_QUANT_W8A16_SYM = 3


class VeltaLoadConfig(ctypes.Structure):
    _fields_ = [
        ("device_id", ctypes.c_int32),
        ("max_seq_len", ctypes.c_size_t),
        ("max_concurrency", ctypes.c_size_t),
        ("quant_mode", ctypes.c_int),
        ("group_size", ctypes.c_size_t),
        ("enable_acl_graph", ctypes.c_bool),
        ("enable_fractal_nz", ctypes.c_bool),
        ("enable_paged_kv", ctypes.c_bool),
        ("max_hbm_gib", ctypes.c_double),
        ("force_cpu", ctypes.c_bool),
        ("key_env_var", ctypes.c_char_p),
    ]


class VeltaGenConfig(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_size_t),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_size_t),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("apply_chat_template", ctypes.c_bool),
    ]


VeltaStreamCallback = ctypes.CFUNCTYPE(
    ctypes.c_bool,
    ctypes.POINTER(ctypes.c_char),
    ctypes.c_size_t,
    ctypes.c_void_p,
)


def default_lib_candidates(repo_root: Path) -> list[Path]:
    if sys.platform.startswith("win"):
        names = ["velta_capi.dll", "velta.dll"]
    elif sys.platform == "darwin":
        names = ["libvelta_capi.dylib", "libvelta.dylib"]
    else:
        names = ["libvelta_capi.so", "libvelta.so"]

    candidates: list[Path] = []
    for base in [
        repo_root / "target" / "debug",
        repo_root / "target" / "release",
        repo_root / "crates" / "velta-capi" / "target" / "debug",
        repo_root / "crates" / "velta-capi" / "target" / "release",
    ]:
        for name in names:
            candidates.append(base / name)
    return candidates


def resolve_lib_path(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"C-ABI shared library not found: {p}")
        return p
    repo_root = Path(__file__).resolve().parent.parent
    for cand in default_lib_candidates(repo_root):
        if cand.is_file():
            return cand
    searched = "\n  ".join(str(c) for c in default_lib_candidates(repo_root))
    raise FileNotFoundError(
        f"Could not locate compiled velta shared library. Build velta-capi first.\nSearched:\n  {searched}"
    )


def bind_library(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.velta_load_config_default.argtypes = [ctypes.POINTER(VeltaLoadConfig)]
    lib.velta_load_config_default.restype = None

    lib.velta_gen_config_default.argtypes = [ctypes.POINTER(VeltaGenConfig)]
    lib.velta_gen_config_default.restype = None

    lib.velta_engine_load.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(VeltaLoadConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.velta_engine_load.restype = ctypes.c_int

    lib.velta_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(VeltaGenConfig),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.velta_generate.restype = ctypes.c_int

    lib.velta_generate_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(VeltaGenConfig),
        VeltaStreamCallback,
        ctypes.c_void_p,
    ]
    lib.velta_generate_stream.restype = ctypes.c_int

    lib.velta_last_error.argtypes = []
    lib.velta_last_error.restype = ctypes.c_void_p

    lib.velta_free_string.argtypes = [ctypes.c_void_p]
    lib.velta_free_string.restype = None

    lib.velta_engine_free.argtypes = [ctypes.c_void_p]
    lib.velta_engine_free.restype = None

    return lib


def take_c_string(lib: ctypes.CDLL, raw_ptr: int | None) -> str | None:
    if not raw_ptr:
        return None
    try:
        return ctypes.string_at(raw_ptr).decode("utf-8")
    finally:
        lib.velta_free_string(raw_ptr)


def det_f32_bytes(shape: list[int], seed: int, scale: float) -> bytes:
    n = 1
    for d in shape:
        n *= d
    s = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    vals: list[float] = []
    for _ in range(n):
        s ^= (s >> 12) & 0xFFFFFFFFFFFFFFFF
        s ^= (s << 25) & 0xFFFFFFFFFFFFFFFF
        s ^= (s >> 27) & 0xFFFFFFFFFFFFFFFF
        u = (((s * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) >> 11) / float(1 << 53)
        vals.append((u * 2.0 - 1.0) * scale)
    return struct.pack(f"<{n}f", *vals)


def ones_f32_bytes(shape: list[int]) -> bytes:
    n = 1
    for d in shape:
        n *= d
    return struct.pack(f"<{n}f", *([1.0] * n))


def write_safetensors(path: Path, tensors: list[tuple[str, list[int], bytes]]) -> None:
    header: dict[str, dict[str, object]] = {}
    offset = 0
    payload = bytearray()
    for name, shape, data in tensors:
        end = offset + len(data)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, end],
        }
        payload.extend(data)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


def create_synthetic_qwen3_dir(dst: Path) -> None:
    vocab = 64
    hidden = 16
    inter = 32
    layers = 2
    heads = 4
    kv_heads = 2
    head_dim = 4

    cfg = {
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": True,
        "eos_token_id": 63,
    }
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    base_chars = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
        "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "\u0120", "\u010a",
    ]
    tok = {
        "model": {
            "type": "BPE",
            "vocab": {ch: i for i, ch in enumerate(base_chars)},
            "merges": [],
        },
        "added_tokens": [
            {"id": 60, "content": "<|im_start|>", "special": True},
            {"id": 61, "content": "<|im_end|>", "special": True},
            {"id": 63, "content": "<|endoftext|>", "special": True},
        ],
    }
    (dst / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")

    tensors: list[tuple[str, list[int], bytes]] = [
        ("model.embed_tokens.weight", [vocab, hidden], det_f32_bytes([vocab, hidden], 11, 0.3))
    ]
    for i in range(layers):
        b = (i + 1) * 100
        tensors.extend([
            (f"model.layers.{i}.input_layernorm.weight", [hidden], ones_f32_bytes([hidden])),
            (f"model.layers.{i}.self_attn.q_proj.weight", [heads * head_dim, hidden], det_f32_bytes([heads * head_dim, hidden], b + 1, 0.2)),
            (f"model.layers.{i}.self_attn.k_proj.weight", [kv_heads * head_dim, hidden], det_f32_bytes([kv_heads * head_dim, hidden], b + 2, 0.2)),
            (f"model.layers.{i}.self_attn.v_proj.weight", [kv_heads * head_dim, hidden], det_f32_bytes([kv_heads * head_dim, hidden], b + 3, 0.2)),
            (f"model.layers.{i}.self_attn.o_proj.weight", [hidden, heads * head_dim], det_f32_bytes([hidden, heads * head_dim], b + 4, 0.2)),
            (f"model.layers.{i}.self_attn.q_norm.weight", [head_dim], ones_f32_bytes([head_dim])),
            (f"model.layers.{i}.self_attn.k_norm.weight", [head_dim], ones_f32_bytes([head_dim])),
            (f"model.layers.{i}.post_attention_layernorm.weight", [hidden], ones_f32_bytes([hidden])),
            (f"model.layers.{i}.mlp.gate_proj.weight", [inter, hidden], det_f32_bytes([inter, hidden], b + 5, 0.2)),
            (f"model.layers.{i}.mlp.up_proj.weight", [inter, hidden], det_f32_bytes([inter, hidden], b + 6, 0.2)),
            (f"model.layers.{i}.mlp.down_proj.weight", [hidden, inter], det_f32_bytes([hidden, inter], b + 7, 0.2)),
        ])
    tensors.append(("model.norm.weight", [hidden], ones_f32_bytes([hidden])))
    write_safetensors(dst / "model.safetensors", tensors)


def run_tests(lib: ctypes.CDLL) -> None:
    # 1. Default config structs & NULL no-ops
    lib.velta_load_config_default(None)
    lib.velta_gen_config_default(None)
    lib.velta_free_string(None)
    lib.velta_engine_free(None)

    lcfg = VeltaLoadConfig()
    lib.velta_load_config_default(ctypes.byref(lcfg))
    assert lcfg.device_id == 0
    assert lcfg.max_seq_len == 4096
    assert lcfg.max_concurrency == 4
    assert lcfg.quant_mode == VELTA_QUANT_NONE
    assert lcfg.group_size == 128
    assert lcfg.force_cpu is False

    gcfg = VeltaGenConfig()
    lib.velta_gen_config_default(ctypes.byref(gcfg))
    assert gcfg.max_tokens == 128
    assert gcfg.temperature == 0.0
    assert gcfg.top_k == 40
    assert abs(gcfg.top_p - 0.95) < 1e-5
    assert gcfg.repetition_penalty == 1.0
    assert gcfg.seed == 42

    # 2. Error reporting & velta_last_error + velta_free_string
    engine = ctypes.c_void_p()
    st = lib.velta_engine_load(None, None, ctypes.byref(engine))
    assert st == VELTA_ERR_INVALID_ARG, f"expected INVALID_ARG, got {st}"
    err_text = take_c_string(lib, lib.velta_last_error())
    assert err_text and "model_dir_utf8" in err_text, f"unexpected error: {err_text!r}"

    # 3. Synthetic Qwen3 E2E load -> generate -> stream -> early cancel -> concurrent -> free
    tmp_dir = Path(tempfile.mkdtemp(prefix="velta_capi_py_"))
    try:
        create_synthetic_qwen3_dir(tmp_dir)
        lcfg.force_cpu = True
        lcfg.max_seq_len = 64
        lcfg.max_concurrency = 4

        st = lib.velta_engine_load(
            str(tmp_dir).encode("utf-8"),
            ctypes.byref(lcfg),
            ctypes.byref(engine),
        )
        assert st == VELTA_OK, f"load failed ({st}): {take_c_string(lib, lib.velta_last_error())}"
        assert engine.value, "expected non-null VeltaEngine handle"
        assert lib.velta_last_error() is None

        try:
            gcfg.max_tokens = 8
            gcfg.temperature = 0.0
            gcfg.seed = 42

            # Synchronous completion
            out_ptr = ctypes.c_void_p()
            st = lib.velta_generate(
                engine,
                b"hello world",
                ctypes.byref(gcfg),
                ctypes.byref(out_ptr),
            )
            assert st == VELTA_OK, f"generate failed ({st}): {take_c_string(lib, lib.velta_last_error())}"
            sync_text = take_c_string(lib, out_ptr.value)
            assert sync_text is not None and len(sync_text) > 0

            # Full streaming completion (matches greedy sync output identically)
            chunks: list[str] = []

            @VeltaStreamCallback
            def full_cb(delta_ptr: ctypes.POINTER(ctypes.c_char), byte_len: int, _ud: ctypes.c_void_p) -> bool:
                chunks.append(ctypes.string_at(delta_ptr, byte_len).decode("utf-8"))
                return True

            st = lib.velta_generate_stream(engine, b"hello world", ctypes.byref(gcfg), full_cb, None)
            assert st == VELTA_OK, f"stream failed ({st}): {take_c_string(lib, lib.velta_last_error())}"
            assert "".join(chunks) == sync_text

            # Early cancellation returns VELTA_ERR_CANCELLED immediately
            cancel_chunks: list[str] = []

            @VeltaStreamCallback
            def cancel_cb(delta_ptr: ctypes.POINTER(ctypes.c_char), byte_len: int, _ud: ctypes.c_void_p) -> bool:
                cancel_chunks.append(ctypes.string_at(delta_ptr, byte_len).decode("utf-8"))
                return False

            st = lib.velta_generate_stream(engine, b"hello world", ctypes.byref(gcfg), cancel_cb, None)
            assert st == VELTA_ERR_CANCELLED, f"expected CANCELLED ({VELTA_ERR_CANCELLED}), got {st}"
            assert len(cancel_chunks) == 1
            cancel_err = take_c_string(lib, lib.velta_last_error())
            assert cancel_err and "cancelled" in cancel_err.lower()

            # Concurrent Python threads sharing one VeltaEngine* handle
            thread_results: list[str | None] = [None] * 4
            thread_errors: list[BaseException] = []

            def worker(idx: int) -> None:
                try:
                    t_out = ctypes.c_void_p()
                    t_cfg = VeltaGenConfig()
                    lib.velta_gen_config_default(ctypes.byref(t_cfg))
                    t_cfg.max_tokens = 8
                    t_cfg.temperature = 0.0
                    t_st = lib.velta_generate(engine, b"hello world", ctypes.byref(t_cfg), ctypes.byref(t_out))
                    assert t_st == VELTA_OK, f"thread {idx} failed with {t_st}"
                    thread_results[idx] = take_c_string(lib, t_out.value)
                except BaseException as exc:  # noqa: BLE001
                    thread_errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not thread_errors, f"concurrent thread failures: {thread_errors}"
            assert all(r == sync_text for r in thread_results)
        finally:
            lib.velta_engine_free(engine)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Velta C-ABI ctypes integration test")
    parser.add_argument("--lib", help="Path to libvelta.so / velta.dll / libvelta.dylib")
    args = parser.parse_args()

    lib_path = resolve_lib_path(args.lib)
    lib = bind_library(lib_path)
    run_tests(lib)
    print(f"PASS: all Velta C-ABI ctypes tests passed against {lib_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
