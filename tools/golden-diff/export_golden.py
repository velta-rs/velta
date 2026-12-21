#!/usr/bin/env python3
"""
Export per-layer golden hidden states and logits from a HuggingFace PyTorch model
into Velta's binary `.vgold` format (`VGOLD01\\0`) for `velta verify`.

Usage:
    python tools/golden-diff/export_golden.py \\
        --model /path/to/Qwen3-0.6B \\
        --out qwen3_0.6b.vgold \\
        --prompt "The capital of France is" \\
        --dtype bf16 \\
        --device cpu
"""

import argparse
import os
import struct
import sys

# Prevent torch_npu from auto-claiming the Ascend NPU when running reference CPU exports.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

VGOLD_MAGIC = b"VGOLD01\x00"


def resolve_backbone(model):
    """Locate (embed_tokens, layers, final_norm) across Qwen2/Qwen3, Qwen3.5, and Qwen4 VLM layouts."""
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for cand in candidates:
        if cand is None:
            continue
        if (
            hasattr(cand, "embed_tokens")
            and hasattr(cand, "layers")
            and (hasattr(cand, "norm") or hasattr(cand, "hyper_connection_mixer"))
        ):
            final_norm = getattr(cand, "norm", None) or cand.hyper_connection_mixer
            return cand.embed_tokens, cand.layers, final_norm
    raise RuntimeError(
        "Unable to locate (embed_tokens, layers, norm|hyper_connection_mixer) on loaded HuggingFace model."
    )


def load_hf_model(model_path: str, torch_dtype: torch.dtype, device: str):
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    def _load(cls):
        try:
            return cls.from_pretrained(
                model_path,
                dtype=torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            return cls.from_pretrained(
                model_path,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
    try:
        model = _load(AutoModelForCausalLM)
    except Exception:
        # Fallback for VLM wrapper checkpoints (e.g. Qwen3.5-0.8B / Qwen3.5-9B)
        from transformers import AutoModelForImageTextToText

        model = _load(AutoModelForImageTextToText)
    model.eval()
    if device != "cpu":
        model.to(device)
    return cfg, model


def tensor_to_f32_2d_or_nd(t: torch.Tensor) -> torch.Tensor:
    out = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    # Squeeze leading batch dimension (batch=1) so shapes match Velta's [seq_len, dim]
    if out.ndim >= 2 and out.shape[0] == 1:
        out = out.squeeze(0).contiguous()
    return out


def write_vgold(out_path: str, prompt_ids: list[int], tensors: list[tuple[str, torch.Tensor]]):
    with open(out_path, "wb") as f:
        f.write(VGOLD_MAGIC)
        f.write(struct.pack("<I", len(prompt_ids)))
        for tid in prompt_ids:
            f.write(struct.pack("<I", int(tid)))
        f.write(struct.pack("<I", len(tensors)))
        for name, arr in tensors:
            name_bytes = name.encode("utf-8")
            arr_cpu = arr.detach().to(device="cpu", dtype=torch.float32).contiguous()
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            f.write(struct.pack("<I", arr_cpu.ndim))
            for dim in arr_cpu.shape:
                f.write(struct.pack("<Q", int(dim)))
            raw = arr_cpu.numpy().astype("<f4", copy=False).tobytes()
            f.write(raw)


def main():
    parser = argparse.ArgumentParser(description="Export Velta .vgold golden reference tensors")
    parser.add_argument("--model", required=True, help="Local HF model directory or repo ID")
    parser.add_argument("--out", required=True, help="Output .vgold file path")
    parser.add_argument(
        "--prompt",
        default="The capital of France is",
        help="Input prompt text (ignored if --token-ids is specified)",
    )
    parser.add_argument(
        "--token-ids",
        default=None,
        help="Explicit comma-separated token IDs (e.g. '9707,11,1265')",
    )
    parser.add_argument(
        "--dtype",
        choices=["bf16", "f16", "f32"],
        default="bf16",
        help="Model execution dtype (default: bf16)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Execution device: cpu (default), npu, or cuda",
    )
    parser.add_argument(
        "--chat",
        action="store_true",
        help="Wrap --prompt with tokenizer chat template",
    )
    args = parser.parse_args()

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

    dtype_map = {
        "bf16": torch.bfloat16,
        "f16": torch.float16,
        "f32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.token_ids:
        prompt_ids = [int(x.strip()) for x in args.token_ids.split(",") if x.strip()]
    else:
        prompt_text = args.prompt
        if args.chat and hasattr(tokenizer, "apply_chat_template"):
            prompt_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False,
                add_generation_prompt=True,
            )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    if not prompt_ids:
        print("Error: empty prompt token sequence", file=sys.stderr)
        sys.exit(1)

    print(f"[export_golden] loading {args.model} ({args.dtype} on {args.device})...")
    _, model = load_hf_model(args.model, torch_dtype, args.device)
    embed_tokens, layers, final_norm = resolve_backbone(model)

    captured: list[tuple[str, torch.Tensor]] = []
    hooks = []

    def make_hook(name: str):
        def _hook(_module, _inp, output):
            t = output[0] if isinstance(output, (tuple, list)) else output
            captured.append((name, tensor_to_f32_2d_or_nd(t)))

        return _hook

    hooks.append(embed_tokens.register_forward_hook(make_hook("embed")))
    for idx, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(f"layer.{idx}")))
    hooks.append(final_norm.register_forward_hook(make_hook("final_norm")))

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    logits = tensor_to_f32_2d_or_nd(outputs.logits)
    captured.append(("logits", logits))

    write_vgold(args.out, prompt_ids, captured)

    last_logits = logits[-1]
    top_vals, top_idx = torch.topk(last_logits, k=min(5, last_logits.numel()))
    file_kb = os.path.getsize(args.out) / 1024.0
    print(f"[export_golden] prompt_ids ({len(prompt_ids)}): {prompt_ids}")
    print(f"[export_golden] captured {len(captured)} tensors -> {args.out} ({file_kb:.1f} KiB)")
    print("[export_golden] top-5 next-token predictions:")
    for rank, (tid, val) in enumerate(zip(top_idx.tolist(), top_vals.tolist()), start=1):
        piece = tokenizer.decode([tid], skip_special_tokens=False)
        print(f"  #{rank}: id={tid:<7d} logit={val:8.4f} token={piece!r}")


if __name__ == "__main__":
    main()
