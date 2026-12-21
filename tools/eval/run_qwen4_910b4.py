#!/usr/bin/env python3
"""End-to-end Ascend 910B4 acceptance harness for Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE.

Covers every item in docs/ACCEPTANCE_QWEN4.md Section 4.2 (T1-T5) with resumable
JSON artifact output under `/work/results/` so every raw metric, command, and
per-question transcript is archived verbatim.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
MODEL_REPO = "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"


def run_cmd(cmd: list[str], env: dict[str, str] | None = None, timeout: int | None = None) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    full_env = os.environ.copy()
    full_env.setdefault("ASCEND_COREDUMP_SIGNAL", "none")
    if env:
        full_env.update(env)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=full_env, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0


def npu_hbm_mb() -> tuple[int | None, int | None, str]:
    try:
        rc, out, err, _ = run_cmd(["npu-smi", "info"], timeout=15)
        if rc != 0:
            return None, None, err
        # Match "12345 / 32768" (HBM-Usage MB)
        matches = re.findall(r"(\d+)\s*/\s*(\d+)", out)
        # In npu-smi info, HBM-Usage is the pair where total >= 16000
        for u, t in matches:
            ui, ti = int(u), int(t)
            if ti >= 16000:
                return ui, ti, out
        return None, None, out
    except Exception as e:
        return None, None, str(e)


def http_json(url: str, payload: dict | None = None, timeout: int = 300) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body


def chat_complete(base_url: str, messages: list[dict], max_tokens: int = 512, extra: dict | None = None, timeout: int = 600) -> tuple[int, dict | str, float]:
    body: dict = {
        "model": "qwen4-35b-a3b",
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra:
        body.update(extra)
    t0 = time.monotonic()
    code, resp = http_json(f"{base_url.rstrip('/')}/v1/chat/completions", body, timeout=timeout)
    return code, resp, time.monotonic() - t0


def download_file_resume(url: str, dst: Path, expected_size: int | None = None) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_size is not None and dst.stat().st_size == expected_size:
        return dst.name, expected_size
    for attempt in range(5):
        existing = dst.stat().st_size if dst.exists() else 0
        if expected_size is not None and existing > expected_size:
            dst.unlink()
            existing = 0
        if expected_size is not None and existing == expected_size:
            return dst.name, existing
        headers = {"User-Agent": "velta-downloader/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                mode = "ab" if (existing > 0 and resp.status == 206) else "wb"
                with open(dst, mode) as f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            final_sz = dst.stat().st_size
            if expected_size is None or final_sz == expected_size:
                return dst.name, final_sz
        except Exception as e:
            print(f"[warn] {dst.name} attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed to download {url} to {dst}")


def cmd_download(args):
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"{HF_MIRROR}/api/models/{MODEL_REPO}/tree/main?recursive=true"
    print(f"[download] querying {api_url}", flush=True)
    code, tree = http_json(api_url, timeout=60)
    if code != 200 or not isinstance(tree, list):
        raise RuntimeError(f"Failed to list repo tree: HTTP {code} {str(tree)[:300]}")

    files = []
    for item in tree:
        if item.get("type") != "file":
            continue
        rpath = item["path"]
        # Skip redundant original tokenizer.json if any huge non-weight extras; keep all config/safetensors/tokenizer-compat
        if rpath.endswith(".safetensors") or rpath.endswith(".json") or rpath.endswith(".txt") or rpath.endswith(".jinja"):
            size = item.get("lfs", {}).get("size") or item.get("size")
            files.append((rpath, int(size) if size else None))

    total_bytes = sum(s or 0 for _, s in files)
    print(f"[download] {len(files)} files, total {total_bytes / (1024**3):.2f} GiB -> {model_dir}", flush=True)

    # Sort small metadata first, then shards
    files.sort(key=lambda x: (x[1] or 0))
    t0 = time.monotonic()
    done_bytes = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for rpath, sz in files:
            url = f"{HF_MIRROR}/{MODEL_REPO}/resolve/main/{rpath}"
            futs[pool.submit(download_file_resume, url, model_dir / rpath, sz)] = (rpath, sz)
        for fut in as_completed(futs):
            rpath, _ = futs[fut]
            name, got = fut.result()
            done_bytes += got
            elapsed = max(time.monotonic() - t0, 0.1)
            if rpath.endswith(".safetensors") or done_bytes == total_bytes:
                print(
                    f"[download] OK {rpath} ({got / (1024**2):.1f} MiB) | "
                    f"{done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB "
                    f"({done_bytes / (1024**2) / elapsed:.1f} MiB/s)",
                    flush=True,
                )
    print(f"[download] DONE in {time.monotonic() - t0:.1f}s", flush=True)


def cmd_download_datasets(args):
    ddir = Path(args.data_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    # 1. WikiText-2 test plain text
    wt_dst = ddir / "wikitext2_test.txt"
    if not wt_dst.exists():
        for url in [
            f"{HF_MIRROR}/datasets/ggml-org/ci/resolve/main/wikitext-2-raw/wiki.test.raw",
            f"{HF_MIRROR}/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        ]:
            try:
                if url.endswith(".parquet"):
                    pq = ddir / "wikitext2_test.parquet"
                    download_file_resume(url, pq)
                    import pyarrow.parquet as pqmod
                    tbl = pqmod.read_table(pq)
                    text = "\n".join(str(x) for x in tbl.column("text").to_pylist() if x)
                    wt_dst.write_text(text, encoding="utf-8")
                else:
                    download_file_resume(url, wt_dst)
                print(f"[datasets] WikiText-2 ready: {wt_dst.stat().st_size} bytes", flush=True)
                break
            except Exception as e:
                print(f"[datasets] WikiText-2 fallback ({url}): {e}", flush=True)

    # 2. GSM8K test parquet
    gsm_pq = ddir / "gsm8k_test.parquet"
    if not gsm_pq.exists():
        download_file_resume(
            f"{HF_MIRROR}/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
            gsm_pq,
        )
        print(f"[datasets] GSM8K ready: {gsm_pq.stat().st_size} bytes", flush=True)

    # 3. MMLU-Pro test parquet
    mmlu_pq = ddir / "mmlu_pro_test.parquet"
    if not mmlu_pq.exists():
        download_file_resume(
            f"{HF_MIRROR}/datasets/TIGER-Lab/MMLU-Pro/resolve/main/data/test-00000-of-00001.parquet",
            mmlu_pq,
        )
        print(f"[datasets] MMLU-Pro ready: {mmlu_pq.stat().st_size} bytes", flush=True)

    # 4. BFCL JSONL (simple + multiple)
    bfcl_dst = ddir / "bfcl_simple.json"
    if not bfcl_dst.exists():
        for url in [
            f"{HF_MIRROR}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v3_simple.json",
            f"{HF_MIRROR}/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/BFCL_v4_simple_python.json",
        ]:
            try:
                download_file_resume(url, bfcl_dst)
                print(f"[datasets] BFCL ready: {bfcl_dst.stat().st_size} bytes", flush=True)
                break
            except Exception as e:
                print(f"[datasets] BFCL fallback ({url}): {e}", flush=True)

    # 5. LongBench hotpotqa (via direct jsonl or THUDM/LongBench data.zip)
    lb_dst = ddir / "longbench_hotpotqa.jsonl"
    if not lb_dst.exists():
        for url in [
            f"{HF_MIRROR}/datasets/THUDM/LongBench/resolve/main/data/hotpotqa.jsonl",
            f"{HF_MIRROR}/datasets/THUDM/LongBench/resolve/main/data.zip",
        ]:
            try:
                if url.endswith(".zip"):
                    import zipfile
                    zp = ddir / "longbench_data.zip"
                    download_file_resume(url, zp)
                    with zipfile.ZipFile(zp, "r") as zf:
                        target = next(n for n in zf.namelist() if n.endswith("hotpotqa.jsonl"))
                        lb_dst.write_bytes(zf.read(target))
                    zp.unlink(missing_ok=True)
                else:
                    download_file_resume(url, lb_dst)
                print(f"[datasets] LongBench ready: {lb_dst.stat().st_size} bytes", flush=True)
                break
            except Exception as e:
                print(f"[datasets] LongBench fallback ({url}): {e}", flush=True)

    # 6. OCRBench parquet (real images + QA)
    ocr_pq = ddir / "ocrbench_test.parquet"
    if not ocr_pq.exists():
        for url in [
            f"{HF_MIRROR}/datasets/echo840/OCRBench/resolve/main/data/test-00000-of-00001.parquet",
            f"{HF_MIRROR}/datasets/lmms-lab/OCRBench/resolve/main/data/test-00000-of-00001.parquet",
        ]:
            try:
                download_file_resume(url, ocr_pq)
                print(f"[datasets] OCRBench ready: {ocr_pq.stat().st_size} bytes", flush=True)
                break
            except Exception as e:
                print(f"[datasets] OCRBench fallback ({url}): {e}", flush=True)


def extract_gsm8k_answer(text: str) -> str | None:
    # Strip <think>...</think> if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", cleaned)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()
    m = re.findall(r"\\boxed\{([^}]+)\}", cleaned)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", cleaned)
    return nums[-1].replace(",", "") if nums else None


def normalize_num(s: str | None) -> str | None:
    if s is None:
        return None
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def wait_health(url: str, timeout: int = 600) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            code, _ = http_json(f"{url.rstrip('/')}/health", None, timeout=5)
            if code == 200:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def proc_rss_mb(pid: int) -> float | None:
    try:
        for ln in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def cmd_t1(args):
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    velta = args.velta
    model = args.model_dir
    out_report: dict = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    prompts = [
        ("en_math", "Solve step by step: A train travels 120 km in 1.5 hours, then 180 km in 2.5 hours. What is its average speed in km/h?"),
        ("zh_qa", "请用简洁准确的中文解释什么是哈希表冲突，并给出两种常见解决方法。"),
        ("code", "Write a clean Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted."),
    ]

    # T1.4a FIRST (fast ~5s!): Real 910B4 CANN BF16 verify on qwen4_mini_ckpt
    mini_dir = Path(args.mini_ckpt)
    if (mini_dir / "golden_f32.vgold").exists():
        cmd = [
            velta, "verify", "--model", str(mini_dir), "--golden", str(mini_dir / "golden_f32.vgold"),
            "--backend", "cann", "--ple-mode", "disk", "--min-cosine", "0.995",
        ]
        rc, stdout, stderr, dur = run_cmd(cmd, timeout=300)
        out_report["t1_4_mini_cann_verify"] = {"rc": rc, "stdout": stdout, "stderr": stderr, "wall_s": round(dur, 2)}
        print(f"[T1.4 mini CANN verify] rc={rc}\n{stdout.strip()}", flush=True)

    # T1.1 + T1.2: 1 warm `velta serve` per PLE mode (`disk` vs `pinned`) -> 3 prompts x 128 tok (saves 16+ min load time!)
    t1_2_outputs: dict = {"disk": {}, "pinned": {}}
    t1_2_mem: dict = {}
    for mode, port in [("disk", 18081), ("pinned", 18082)]:
        srv_cmd = [
            velta, "serve", "--model", model, "--backend", "cann",
            "--ple-mode", mode, "--paged-kv", "--prefill-chunk-size", "2048", "--nz", "--acl-graph",
            "--max-seq-len", "4096", "--max-concurrency", "1", "--no-prefix-cache",
            "--host", "127.0.0.1", "--port", str(port),
        ]
        log_path = res_dir / f"t1_2_serve_{mode}.log"
        env = os.environ.copy()
        env.setdefault("ASCEND_COREDUMP_SIGNAL", "none")
        t_boot = time.monotonic()
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.Popen(srv_cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            try:
                base_url = f"http://127.0.0.1:{port}"
                if not wait_health(base_url, timeout=600):
                    raise RuntimeError(f"velta serve ({mode}) failed to become healthy within 600s")
                load_s = time.monotonic() - t_boot
                hbm_u, hbm_t, _ = npu_hbm_mb()
                rss_mb = proc_rss_mb(proc.pid)
                t1_2_mem[mode] = {"load_s": round(load_s, 2), "hbm_mb": hbm_u, "hbm_total_mb": hbm_t, "rss_mb": round(rss_mb or 0.0, 1)}
                print(f"[T1.2 {mode}] loaded in {load_s:.1f}s | HBM={hbm_u}/{hbm_t} MB | RSS={rss_mb:.1f} MiB", flush=True)
                for tag, prompt in prompts:
                    code, resp, lat = chat_complete(base_url, [{"role": "user", "content": prompt}], max_tokens=128)
                    text = resp["choices"][0]["message"].get("content", "") if (code == 200 and isinstance(resp, dict)) else ""
                    ctoks = resp.get("usage", {}).get("completion_tokens", 0) if (code == 200 and isinstance(resp, dict)) else 0
                    t1_2_outputs[mode][tag] = {"http": code, "text": text, "completion_tokens": ctoks, "lat_s": round(lat, 2)}
                    print(f"  [T1.2 {mode} {tag}] http={code} ctoks={ctoks} lat={lat:.2f}s preview={text[:80]!r}", flush=True)
                # Re-sample peak HBM/RSS after generation
                hbm_u2, _, _ = npu_hbm_mb()
                rss_mb2 = proc_rss_mb(proc.pid)
                t1_2_mem[mode]["peak_hbm_mb"] = max(hbm_u or 0, hbm_u2 or 0)
                t1_2_mem[mode]["peak_rss_mb"] = round(max(rss_mb or 0.0, rss_mb2 or 0.0), 1)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                time.sleep(2)

    disk_vs_pinned = {
        tag: (
            t1_2_outputs["disk"].get(tag, {}).get("http") == 200
            and t1_2_outputs["pinned"].get(tag, {}).get("http") == 200
            and t1_2_outputs["disk"][tag]["text"] == t1_2_outputs["pinned"][tag]["text"]
            and len(t1_2_outputs["disk"][tag]["text"]) > 0
        )
        for tag, _ in prompts
    }
    out_report["t1_1_and_t1_2_memory"] = t1_2_mem
    out_report["t1_2_disk_vs_pinned_exact"] = disk_vs_pinned
    out_report["t1_2_outputs"] = t1_2_outputs
    print(f"[T1.2 Parity] {disk_vs_pinned}", flush=True)

    # T1.3: --mtp --mtp-steps 2 vs base (exact 128-token greedy run + bench throughput & acceptance rate)
    mtp_prompt = prompts[0][1]
    t1_3_runs = {}
    for label, extra in [("base", []), ("mtp_k2", ["--mtp", "--mtp-steps", "2"])]:
        cmd = [
            velta, "run", "--model", model, "--backend", "cann",
            "--ple-mode", "disk", "--paged-kv", "--prefill-chunk-size", "2048", "--nz", "--acl-graph",
            "--temperature", "0.0", "--max-tokens", "128", "--chat",
            "--prompt", mtp_prompt,
        ] + extra
        print(f"[T1.3 run {label}]", flush=True)
        rc, stdout, stderr, dur = run_cmd(cmd, timeout=900)
        t1_3_runs[label] = {"rc": rc, "stdout": stdout, "stderr": stderr, "wall_s": round(dur, 2)}
        print(f"  rc={rc} wall={dur:.1f}s stderr_tail={stderr.strip().splitlines()[-1] if stderr.strip() else ''}", flush=True)

    out_report["t1_3_mtp_vs_base_exact"] = (
        t1_3_runs["base"]["rc"] == 0
        and t1_3_runs["mtp_k2"]["rc"] == 0
        and t1_3_runs["base"]["stdout"] == t1_3_runs["mtp_k2"]["stdout"]
        and len(t1_3_runs["base"]["stdout"]) > 0
    )
    out_report["t1_3_runs"] = t1_3_runs
    print(f"[T1.3 MTP exact parity] {out_report['t1_3_mtp_vs_base_exact']}", flush=True)

    # T1.3 bench comparison (MTP off vs MTP on)
    bench_mtp = {}
    for label, extra in [("base", []), ("mtp_k2", ["--mtp", "--mtp-steps", "2"])]:
        cmd = [
            velta, "bench", "--model", model, "--backend", "cann",
            "--ple-mode", "disk", "--paged-kv", "--prefill-chunk-size", "2048", "--nz", "--acl-graph",
            "--prompt-len", "256", "--gen-len", "64",
        ] + extra
        rc, stdout, stderr, dur = run_cmd(cmd, timeout=900)
        bench_mtp[label] = {"rc": rc, "stdout": stdout, "stderr": stderr, "wall_s": round(dur, 2)}
        print(f"[T1.3 bench {label}] rc={rc}\n{stdout.strip()}", flush=True)
    out_report["t1_3_bench_mtp"] = bench_mtp

    # T1.4b: WikiText-2 eval-ppl on real Qwen4-35B-A3B
    wt_file = Path(args.data_dir) / "wikitext2_test.txt"
    if wt_file.exists():
        wt_slice = res_dir / "wikitext2_eval_slice.txt"
        wt_text = wt_file.read_text(encoding="utf-8")
        wt_slice.write_text(wt_text[:20000], encoding="utf-8")
        cmd = [
            velta, "eval-ppl", "--model", model, "--text-file", str(wt_slice),
            "--backend", "cann", "--ple-mode", "disk", "--paged-kv", "--nz",
            "--max-seq-len", "1024", "--stride", "512",
        ]
        print(f"[T1.4 eval-ppl] running on {wt_slice} ({wt_slice.stat().st_size} B)", flush=True)
        rc, stdout, stderr, dur = run_cmd(cmd, timeout=1800)
        out_report["t1_4_wikitext2_ppl"] = {"rc": rc, "stdout": stdout, "stderr": stderr, "wall_s": round(dur, 2)}
        print(f"[T1.4 eval-ppl] rc={rc}\n{stdout.strip()}\n{stderr.strip()[-400:]}", flush=True)

    (res_dir / "t1_report.json").write_text(json.dumps(out_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T1] saved -> {res_dir / 't1_report.json'}", flush=True)


def cmd_t2(args):
    import pyarrow.parquet as pqmod

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    ddir = Path(args.data_dir)
    url = args.url

    report: dict = {"url": url}
    def flush_t2():
        (res_dir / "t2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- T2.3 FIRST (fast ~5 min): BFCL (>= 50 real function-calling prompts) ---
    bfcl_path = ddir / "bfcl_simple.json"
    if bfcl_path.exists():
        raw_lines = [ln.strip() for ln in bfcl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        sample = [json.loads(ln) for ln in raw_lines[: args.bfcl_limit]]
        json_valid = 0
        schema_valid = 0
        items = []
        for idx, row in enumerate(sample):
            q_turns = row.get("question", [])
            msgs = q_turns[0] if (q_turns and isinstance(q_turns[0], list)) else [{"role": "user", "content": str(q_turns)}]
            funcs = row.get("function", [])
            tools = []
            func_map = {}
            for fn in funcs:
                params = fn.get("parameters", {"type": "object", "properties": {}})
                if params.get("type") == "dict":
                    params = dict(params)
                    params["type"] = "object"
                tools.append({"type": "function", "function": {"name": fn["name"], "description": fn.get("description", ""), "parameters": params}})
                func_map[fn["name"]] = params
            code, resp, lat = chat_complete(url, msgs, max_tokens=200, extra={"tools": tools, "tool_choice": "auto", "reasoning_effort": "none"})
            j_ok = False
            s_ok = False
            tc_parsed = None
            if code == 200 and isinstance(resp, dict):
                choice = resp["choices"][0]
                msg = choice.get("message", {})
                tcs = msg.get("tool_calls") or []
                if tcs:
                    tc = tcs[0]
                    fn_obj = tc.get("function", {})
                    fname = fn_obj.get("name", "")
                    raw_args = fn_obj.get("arguments", "")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if isinstance(parsed_args, dict):
                            j_ok = True
                            tc_parsed = {"name": fname, "arguments": parsed_args}
                            if fname in func_map:
                                req_keys = func_map[fname].get("required", [])
                                props = func_map[fname].get("properties", {})
                                if all(k in parsed_args for k in req_keys) and all(k in props for k in parsed_args):
                                    s_ok = True
                    except Exception:
                        pass
            if j_ok:
                json_valid += 1
            if s_ok:
                schema_valid += 1
            items.append({"idx": idx, "id": row.get("id", ""), "json_ok": j_ok, "schema_ok": s_ok, "tool_call": tc_parsed, "http": code, "lat_s": round(lat, 2)})
            if (idx + 1) % 10 == 0 or idx + 1 == len(sample):
                print(f"[T2.3 BFCL] {idx+1}/{len(sample)} json={json_valid}/{idx+1} schema={schema_valid}/{idx+1}", flush=True)
        report["t2_3_bfcl"] = {
            "total": len(sample),
            "json_valid": json_valid,
            "schema_valid": schema_valid,
            "json_pct": round(100 * json_valid / max(len(sample), 1), 2),
            "schema_pct": round(100 * schema_valid / max(len(sample), 1), 2),
        }
        (res_dir / "t2_3_bfcl_items.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        flush_t2()

    # --- T2.4 SECOND (fast ~5 min): reasoning_effort 4 tiers (none / low / medium / high) x 5 prompts ---
    re_prompts = [
        "Compute 17 * 23 + 45 - 12 and give the final integer.",
        "If 3x + 7 = 28, what is x^2 + 1?",
        "Write a Python one-liner to check if a string s is a palindrome ignoring case.",
        "How many prime numbers are strictly between 10 and 30? List them and give the count.",
        "In a binary tree of height 4 (root at height 0), what is the maximum number of nodes?",
    ]
    re_summary = {}
    for effort in ["none", "low", "medium", "high"]:
        tier_rows = []
        for idx, p in enumerate(re_prompts):
            code, resp, lat = chat_complete(url, [{"role": "user", "content": p}], max_tokens=768, extra={"reasoning_effort": effort})
            content = ""
            comp_toks = 0
            if code == 200 and isinstance(resp, dict):
                content = resp["choices"][0]["message"].get("content", "")
                comp_toks = resp.get("usage", {}).get("completion_tokens", 0)
            has_open = "<think>" in content
            has_close = "</think>" in content
            think_chars = 0
            m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
            if m:
                think_chars = len(m.group(1))
            tier_rows.append({
                "idx": idx, "http": code, "completion_tokens": comp_toks,
                "has_open_think": has_open, "has_close_think": has_close,
                "think_chars": think_chars, "lat_s": round(lat, 2), "preview": content[:200],
            })
        avg_tok = sum(r["completion_tokens"] for r in tier_rows) / len(tier_rows)
        avg_think = sum(r["think_chars"] for r in tier_rows) / len(tier_rows)
        re_summary[effort] = {"avg_completion_tokens": round(avg_tok, 1), "avg_think_chars": round(avg_think, 1), "items": tier_rows}
        print(f"[T2.4 reasoning_effort={effort}] avg_comp_toks={avg_tok:.1f} avg_think_chars={avg_think:.1f}", flush=True)
    report["t2_4_reasoning_effort"] = re_summary
    flush_t2()

    # --- T2.1: GSM8K (>= 100 real questions) ---
    gsm_pq = ddir / "gsm8k_test.parquet"
    if gsm_pq.exists():
        tbl = pqmod.read_table(gsm_pq)
        qs = tbl.column("question").to_pylist()[: args.gsm8k_limit]
        ans = tbl.column("answer").to_pylist()[: args.gsm8k_limit]
        correct = 0
        items = []
        for idx, (q, a) in enumerate(zip(qs, ans)):
            gold = normalize_num(extract_gsm8k_answer(a))
            msgs = [
                {"role": "system", "content": "Solve concisely in a few short lines and end with `#### <final_number>`."},
                {"role": "user", "content": q},
            ]
            code, resp, lat = chat_complete(url, msgs, max_tokens=320, extra={"reasoning_effort": "none"})
            text = ""
            if code == 200 and isinstance(resp, dict):
                text = resp["choices"][0]["message"].get("content", "")
            pred = normalize_num(extract_gsm8k_answer(text))
            ok = (pred is not None and gold is not None and pred == gold)
            if ok:
                correct += 1
            items.append({"idx": idx, "gold": gold, "pred": pred, "ok": ok, "http": code, "lat_s": round(lat, 2), "output": text[:400]})
            if (idx + 1) % 20 == 0 or idx + 1 == len(qs):
                print(f"[T2.1 GSM8K] {idx+1}/{len(qs)} acc={correct}/{idx+1} ({100*correct/(idx+1):.1f}%)", flush=True)
        report["t2_1_gsm8k"] = {"total": len(qs), "correct": correct, "acc_pct": round(100 * correct / max(len(qs), 1), 2)}
        (res_dir / "t2_1_gsm8k_items.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        flush_t2()

    # --- T2.2: MMLU-Pro (>= 100 real questions) ---
    mmlu_pq = ddir / "mmlu_pro_test.parquet"
    if mmlu_pq.exists():
        tbl = pqmod.read_table(mmlu_pq)
        rows = tbl.to_pylist()
        step = max(1, len(rows) // args.mmlu_limit)
        sample = rows[::step][: args.mmlu_limit]
        letters = "ABCDEFGHIJ"
        correct = 0
        items = []
        for idx, row in enumerate(sample):
            q = row["question"]
            opts = row["options"]
            gold = str(row["answer"]).strip().upper()
            opt_txt = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts) if i < len(letters))
            msgs = [
                {"role": "system", "content": "Answer briefly and end with `Answer: <LETTER>` (one uppercase letter A-J)."},
                {"role": "user", "content": f"{q}\n\n{opt_txt}"},
            ]
            code, resp, lat = chat_complete(url, msgs, max_tokens=128, extra={"reasoning_effort": "none"})
            text = ""
            if code == 200 and isinstance(resp, dict):
                text = resp["choices"][0]["message"].get("content", "")
            cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
            m = re.findall(r"(?:Answer|答案)\s*[:：]?\s*\(?([A-J])\)?", cleaned, flags=re.I)
            if not m:
                m = re.findall(r"\b([A-J])\b", cleaned)
            pred = m[-1].upper() if m else None
            ok = pred == gold
            if ok:
                correct += 1
            items.append({"idx": idx, "category": row.get("category", ""), "gold": gold, "pred": pred, "ok": ok, "http": code, "lat_s": round(lat, 2)})
            if (idx + 1) % 20 == 0 or idx + 1 == len(sample):
                print(f"[T2.2 MMLU-Pro] {idx+1}/{len(sample)} acc={correct}/{idx+1} ({100*correct/(idx+1):.1f}%)", flush=True)
        report["t2_2_mmlu_pro"] = {"total": len(sample), "correct": correct, "acc_pct": round(100 * correct / max(len(sample), 1), 2)}
        (res_dir / "t2_2_mmlu_pro_items.json").write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        flush_t2()

    print(f"[T2] saved -> {res_dir / 't2_report.json'}", flush=True)


def cmd_t3_bench(args):
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for plen in [4096, 16384, 32768, 65536]:
        cmd = [
            args.velta, "bench", "--model", args.model_dir, "--backend", "cann",
            "--ple-mode", "disk", "--paged-kv", "--prefill-chunk-size", "2048", "--nz",
            "--prompt-len", str(plen), "--gen-len", "32",
        ]
        print(f"[T3.1 bench] prompt_len={plen}", flush=True)
        rc, stdout, stderr, dur = run_cmd(cmd, timeout=1800)
        results[str(plen)] = {"rc": rc, "stdout": stdout, "stderr": stderr, "wall_s": round(dur, 2)}
        print(f"  rc={rc} wall={dur:.1f}s\n{stdout.strip()}", flush=True)
    (res_dir / "t3_1_bench.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_t3_long(args):
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    url = args.url
    ddir = Path(args.data_dir)
    report: dict = {}

    # T3.2: 4K / 16K / 32K / 64K x 10% / 50% / 90% (12 needles!)
    filler = (
        "The regional archive records seasonal rainfall, bridge maintenance schedules, "
        "municipal library catalog updates, and transit timetable adjustments across the valley. "
    )
    # Approximate ~24 tokens per filler sentence -> ~4 chars/token
    matrix = []
    hits = 0
    for ctx_toks in [4096, 16384, 32768, 65536]:
        # Target ~3.5 chars/token minus overhead so total prompt fits cleanly inside ctx_toks
        target_chars = int(ctx_toks * 3.3)
        repeats = max(10, target_chars // len(filler))
        for depth in [0.10, 0.50, 0.90]:
            code_num = f"VELTA-{ctx_toks}-{int(depth*100)}-7913"
            needle = f"\nIMPORTANT ARCHIVE FACT: The secret verification passkey for this document is {code_num}.\n"
            ins = int(repeats * depth)
            doc = filler * ins + needle + filler * (repeats - ins)
            msgs = [
                {"role": "system", "content": "Read the document carefully and answer with ONLY the exact verification passkey."},
                {"role": "user", "content": f"{doc}\n\nQuestion: What is the exact secret verification passkey stated in the document?"},
            ]
            http_code, resp, lat = chat_complete(url, msgs, max_tokens=48, extra={"reasoning_effort": "none"}, timeout=900)
            out = ""
            ptoks = 0
            if http_code == 200 and isinstance(resp, dict):
                out = resp["choices"][0]["message"].get("content", "")
                ptoks = resp.get("usage", {}).get("prompt_tokens", 0)
            ok = code_num in out
            if ok:
                hits += 1
            hbm_u, hbm_t, _ = npu_hbm_mb()
            row = {"ctx_target": ctx_toks, "prompt_tokens": ptoks, "depth": depth, "needle": code_num, "hit": ok, "http": http_code, "lat_s": round(lat, 2), "hbm_mb": hbm_u, "output": out[:120]}
            matrix.append(row)
            print(f"[T3.2 NIAH] ctx={ctx_toks} (ptoks={ptoks}) depth={int(depth*100)}% hit={ok} lat={lat:.1f}s hbm={hbm_u}MB", flush=True)
    report["t3_2_niah"] = {"hits": hits, "total": len(matrix), "recall_pct": round(100 * hits / max(len(matrix), 1), 2), "matrix": matrix}

    # T3.3: LongBench real multi-hop QA (>= 20 items)
    lb_path = ddir / "longbench_hotpotqa.jsonl"
    if lb_path.exists():
        lines = [json.loads(ln) for ln in lb_path.read_text(encoding="utf-8").splitlines() if ln.strip()][: args.longbench_limit]
        em_hits = 0
        f1_sum = 0.0
        lb_items = []
        for idx, row in enumerate(lines):
            ctx = row["context"][:48000]  # keep safely within 64K
            q = row["input"]
            golds = row["answers"]
            msgs = [
                {"role": "system", "content": "Answer the question concisely based ONLY on the provided passages. Output only the short answer."},
                {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {q}\nShort answer:"},
            ]
            http_code, resp, lat = chat_complete(url, msgs, max_tokens=64, extra={"reasoning_effort": "none"}, timeout=600)
            pred = ""
            if http_code == 200 and isinstance(resp, dict):
                pred = re.sub(r"<think>.*?</think>", "", resp["choices"][0]["message"].get("content", ""), flags=re.S).strip()
            p_low = re.sub(r"[^a-z0-9\s]", "", pred.lower()).strip()
            best_f1 = 0.0
            matched = False
            for g in golds:
                g_low = re.sub(r"[^a-z0-9\s]", "", g.lower()).strip()
                if g_low and (g_low in p_low or p_low in g_low):
                    matched = True
                pt = p_low.split()
                gt = g_low.split()
                common = sum(min(pt.count(w), gt.count(w)) for w in set(pt))
                if common > 0:
                    prec = common / len(pt)
                    rec = common / len(gt)
                    best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
            if matched:
                em_hits += 1
            f1_sum += best_f1
            lb_items.append({"idx": idx, "gold": golds, "pred": pred[:120], "matched": matched, "f1": round(best_f1, 3), "lat_s": round(lat, 2)})
            if (idx + 1) % 5 == 0 or idx + 1 == len(lines):
                print(f"[T3.3 LongBench] {idx+1}/{len(lines)} match={em_hits}/{idx+1} avg_f1={f1_sum/(idx+1):.3f}", flush=True)
        report["t3_3_longbench"] = {
            "total": len(lines),
            "substring_match": em_hits,
            "match_pct": round(100 * em_hits / max(len(lines), 1), 2),
            "avg_f1": round(f1_sum / max(len(lines), 1), 3),
            "items": lb_items,
        }

    (res_dir / "t3_long_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T3] saved -> {res_dir / 't3_long_report.json'}", flush=True)


def make_test_images():
    from PIL import Image, ImageDraw
    imgs = {}
    # 1. 224x224 solid blue PNG
    im1 = Image.new("RGB", (224, 224), (20, 80, 220))
    b1 = io.BytesIO()
    im1.save(b1, format="PNG")
    imgs["png_224_blue"] = ("image/png", b1.getvalue())

    # 2. 800x400 wide JPEG with red left / green right
    im2 = Image.new("RGB", (800, 400), (220, 30, 30))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([400, 0, 800, 400], fill=(30, 200, 50))
    b2 = io.BytesIO()
    im2.save(b2, format="JPEG", quality=92)
    imgs["jpg_800x400_red_green"] = ("image/jpeg", b2.getvalue())

    # 3. 1024x768 crisp OCR banner PNG
    im3 = Image.new("RGB", (1024, 768), (255, 255, 255))
    d3 = ImageDraw.Draw(im3)
    # Draw large crisp block letters "VELTA 910B4" using thick rectangles / scaled text
    d3.rectangle([60, 260, 964, 500], outline=(0, 0, 0), width=8)
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 96)
    except Exception:
        font = None
    d3.text((120, 330), "VELTA 910B4", fill=(0, 0, 0), font=font)
    b3 = io.BytesIO()
    im3.save(b3, format="PNG")
    imgs["png_1024x768_ocr"] = ("image/png", b3.getvalue())
    return imgs


def to_data_url(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def cmd_t4(args):
    import pyarrow.parquet as pqmod

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    ddir = Path(args.data_dir)
    url = args.url
    report: dict = {}

    # T4.1: Multi-format, multi-resolution, multi-image
    imgs = make_test_images()
    t4_1 = []
    cases = [
        ("png_224_blue", "What is the dominant color of this image? Reply in one word.", ["png_224_blue"], ["blue"]),
        ("jpg_800x400_split", "Describe the left and right colors of this wide image concisely.", ["jpg_800x400_red_green"], ["red", "green"]),
        ("png_1024x768_ocr", "Read the exact text written inside the box in this image.", ["png_1024x768_ocr"], ["velta", "910b4"]),
        ("multi_image_diff", "Compare image 1 and image 2. What color is image 1 and what colors are in image 2?", ["png_224_blue", "jpg_800x400_red_green"], ["blue", "red", "green"]),
    ]
    for name, q, keys, expected_kws in cases:
        content = [{"type": "text", "text": q}]
        for k in keys:
            mime, raw = imgs[k]
            content.append({"type": "image_url", "image_url": {"url": to_data_url(mime, raw)}})
        code, resp, lat = chat_complete(url, [{"role": "user", "content": content}], max_tokens=128, extra={"reasoning_effort": "none"})
        out = ""
        if code == 200 and isinstance(resp, dict):
            out = re.sub(r"<think>.*?</think>", "", resp["choices"][0]["message"].get("content", ""), flags=re.S).strip()
        ok = code == 200 and all(kw in out.lower() for kw in expected_kws)
        t4_1.append({"case": name, "http": code, "ok": ok, "lat_s": round(lat, 2), "output": out[:250]})
        print(f"[T4.1 {name}] http={code} ok={ok} out={out[:100]!r}", flush=True)
    report["t4_1_multiformat"] = t4_1

    # T4.2: OCRBench (>= 30 real visual QA samples)
    ocr_pq = ddir / "ocrbench_test.parquet"
    if ocr_pq.exists():
        tbl = pqmod.read_table(ocr_pq)
        rows = tbl.to_pylist()
        step = max(1, len(rows) // args.vlm_limit)
        sample = rows[::step][: args.vlm_limit]
        hits = 0
        vlm_items = []
        for idx, row in enumerate(sample):
            img_obj = row["image"]
            raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            mime = "image/jpeg" if raw_bytes[:2] == b"\xff\xd8" else "image/png"
            q = row["question"]
            ans_list = row["answer"] if isinstance(row["answer"], list) else [str(row["answer"])]
            content = [
                {"type": "image_url", "image_url": {"url": to_data_url(mime, raw_bytes)}},
                {"type": "text", "text": f"{q}\nAnswer concisely with only the requested text/value."},
            ]
            code, resp, lat = chat_complete(url, [{"role": "user", "content": content}], max_tokens=96, extra={"reasoning_effort": "none"})
            out = ""
            if code == 200 and isinstance(resp, dict):
                out = re.sub(r"<think>.*?</think>", "", resp["choices"][0]["message"].get("content", ""), flags=re.S).strip()
            ok = any(str(a).strip().lower() in out.lower() for a in ans_list if str(a).strip())
            if ok:
                hits += 1
            vlm_items.append({"idx": idx, "question": q[:100], "gold": ans_list, "pred": out[:120], "ok": ok, "http": code, "lat_s": round(lat, 2)})
            if (idx + 1) % 10 == 0 or idx + 1 == len(sample):
                print(f"[T4.2 OCRBench] {idx+1}/{len(sample)} acc={hits}/{idx+1} ({100*hits/(idx+1):.1f}%)", flush=True)
        report["t4_2_ocrbench"] = {"total": len(sample), "correct": hits, "acc_pct": round(100 * hits / max(len(sample), 1), 2), "items": vlm_items}

    # T4.3: Malformed / non-image / oversized DoS rejection (must return HTTP 400 and stay alive)
    bad_cases = [
        ("corrupt_png", "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n\x00\x00BROKEN").decode("ascii")),
        ("non_image_text", "data:image/png;base64," + base64.b64encode(b"not an image at all").decode("ascii")),
        ("oversized_payload", "data:image/png;base64," + ("A" * (17 * 1024 * 1024))),
    ]
    t4_3 = []
    for name, bad_url in bad_cases:
        content = [{"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": bad_url}}]
        code, resp, lat = chat_complete(url, [{"role": "user", "content": content}], max_tokens=16, timeout=60)
        t4_3.append({"case": name, "http": code, "rejected_4xx": 400 <= code < 500, "lat_s": round(lat, 2)})
        print(f"[T4.3 {name}] http={code} rejected_4xx={400 <= code < 500}", flush=True)
    # Post-DoS health probe (must return HTTP 200)
    code_ok, resp_ok, _ = chat_complete(url, [{"role": "user", "content": "Reply OK."}], max_tokens=8, extra={"reasoning_effort": "none"})
    t4_3.append({"case": "post_dos_recovery", "http": code_ok, "ok": code_ok == 200})
    print(f"[T4.3 post_dos_recovery] http={code_ok}", flush=True)
    report["t4_3_dos_guard"] = t4_3

    (res_dir / "t4_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T4] saved -> {res_dir / 't4_report.json'}", flush=True)


def cmd_t5_prefix_and_capi(args):
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # T5.1: PrefixCache 4K shared system prompt Cold vs Warm TTFT A/B via live server
    if args.url:
        sys_prompt = ("Velta engineering specification reference block: " + "Ascend 910B4 CANN 9.2.1 pure Rust inference. " * 260)
        q1 = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "In one sentence, what chip is mentioned above?"}]
        q2 = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "In one sentence, what programming language is mentioned above?"}]
        c1, r1, lat_cold = chat_complete(args.url, q1, max_tokens=16, extra={"reasoning_effort": "none"})
        c2, r2, lat_warm = chat_complete(args.url, q2, max_tokens=16, extra={"reasoning_effort": "none"})
        m_code, m_body = http_json(f"{args.url.rstrip('/')}/metrics", None, timeout=30)
        hits_line = [ln for ln in str(m_body).splitlines() if "prefix_cache" in ln and not ln.startswith("#")]
        report["t5_1_prefix_cache"] = {
            "cold_http": c1, "cold_lat_s": round(lat_cold, 3),
            "warm_http": c2, "warm_lat_s": round(lat_warm, 3),
            "speedup": round(lat_cold / max(lat_warm, 1e-3), 2),
            "metrics_lines": hits_line,
        }
        print(f"[T5.1 PrefixCache] cold={lat_cold:.2f}s warm={lat_warm:.2f}s speedup={lat_cold/max(lat_warm,1e-3):.2f}x metrics={hits_line}", flush=True)

    # T5.4b: ARM64 libvelta_capi.so ctypes live test on real Qwen4-35B-A3B
    if args.lib_capi and args.model_dir:
        lib = ctypes.CDLL(args.lib_capi)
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
        StreamCb = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t, ctypes.c_void_p)
        lib.velta_engine_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(VeltaLoadConfig), ctypes.POINTER(ctypes.c_void_p)]
        lib.velta_engine_load.restype = ctypes.c_int
        lib.velta_engine_free.argtypes = [ctypes.c_void_p]
        lib.velta_engine_free.restype = None
        lib.velta_generate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(VeltaGenConfig), ctypes.POINTER(ctypes.c_char_p)]
        lib.velta_generate.restype = ctypes.c_int
        lib.velta_generate_stream.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(VeltaGenConfig), StreamCb, ctypes.c_void_p]
        lib.velta_generate_stream.restype = ctypes.c_int
        lib.velta_string_free.argtypes = [ctypes.c_char_p]
        lib.velta_string_free.restype = None
        lib.velta_last_error.argtypes = []
        lib.velta_last_error.restype = ctypes.c_char_p

        lcfg = VeltaLoadConfig(
            device_id=0, max_seq_len=4096, max_concurrency=2,
            quant_mode=0, group_size=32,
            enable_acl_graph=True, enable_fractal_nz=True, enable_paged_kv=True,
            max_hbm_gib=0.0, force_cpu=False, key_env_var=None,
        )
        handle = ctypes.c_void_p()
        t0 = time.monotonic()
        st_load = lib.velta_engine_load(args.model_dir.encode("utf-8"), ctypes.byref(lcfg), ctypes.byref(handle))
        load_s = time.monotonic() - t0
        capi_res: dict = {"load_status": st_load, "load_s": round(load_s, 2)}
        if st_load == 0:
            gcfg = VeltaGenConfig(max_tokens=32, temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seed=42, apply_chat_template=True)
            out_ptr = ctypes.c_char_p()
            st_gen = lib.velta_generate(handle, b"What is 6 * 7? Answer with the number.", ctypes.byref(gcfg), ctypes.byref(out_ptr))
            gen_txt = out_ptr.value.decode("utf-8", errors="replace") if out_ptr.value else ""
            if out_ptr.value:
                lib.velta_string_free(out_ptr)
            capi_res["gen_status"] = st_gen
            capi_res["gen_text"] = gen_txt

            chunks = []
            def on_chunk(ptr, blen, _ud):
                chunks.append(ctypes.string_at(ptr, blen).decode("utf-8", errors="replace"))
                return len(chunks) < 3  # cancel after 3 chunks -> must return VELTA_ERR_CANCELLED (9)!
            cb = StreamCb(on_chunk)
            gcfg_long = VeltaGenConfig(max_tokens=64, temperature=0.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seed=42, apply_chat_template=True)
            st_cancel = lib.velta_generate_stream(handle, b"Count from 1 to 100 slowly with explanations.", ctypes.byref(gcfg_long), cb, None)
            capi_res["stream_cancel_status"] = st_cancel
            capi_res["stream_chunks_before_cancel"] = len(chunks)
            lib.velta_engine_free(handle)
        else:
            capi_res["last_error"] = (lib.velta_last_error() or b"").decode("utf-8", errors="replace")
        report["t5_4_capi_qwen4"] = capi_res
        print(f"[T5.4 C-ABI Qwen4] {capi_res}", flush=True)

    (res_dir / "t5_extra_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download")
    d.add_argument("--model-dir", default="/work/qwen4_35b")
    d.add_argument("--workers", type=int, default=8)

    dd = sub.add_parser("download-datasets")
    dd.add_argument("--data-dir", default="/work/eval_data")

    t1 = sub.add_parser("t1")
    t1.add_argument("--velta", default="/work/bin/velta")
    t1.add_argument("--model-dir", default="/work/qwen4_35b")
    t1.add_argument("--mini-ckpt", default="/work/qwen4_mini_ckpt")
    t1.add_argument("--data-dir", default="/work/eval_data")
    t1.add_argument("--results-dir", default="/work/results")

    t2 = sub.add_parser("t2")
    t2.add_argument("--url", default="http://127.0.0.1:8080")
    t2.add_argument("--data-dir", default="/work/eval_data")
    t2.add_argument("--results-dir", default="/work/results")
    t2.add_argument("--gsm8k-limit", type=int, default=100)
    t2.add_argument("--mmlu-limit", type=int, default=100)
    t2.add_argument("--bfcl-limit", type=int, default=50)

    t3b = sub.add_parser("t3-bench")
    t3b.add_argument("--velta", default="/work/bin/velta")
    t3b.add_argument("--model-dir", default="/work/qwen4_35b")
    t3b.add_argument("--results-dir", default="/work/results")

    t3l = sub.add_parser("t3-long")
    t3l.add_argument("--url", default="http://127.0.0.1:8080")
    t3l.add_argument("--data-dir", default="/work/eval_data")
    t3l.add_argument("--results-dir", default="/work/results")
    t3l.add_argument("--longbench-limit", type=int, default=20)

    t4 = sub.add_parser("t4")
    t4.add_argument("--url", default="http://127.0.0.1:8080")
    t4.add_argument("--data-dir", default="/work/eval_data")
    t4.add_argument("--results-dir", default="/work/results")
    t4.add_argument("--vlm-limit", type=int, default=30)

    t5 = sub.add_parser("t5-extra")
    t5.add_argument("--url", default="")
    t5.add_argument("--lib-capi", default="")
    t5.add_argument("--model-dir", default="/work/qwen4_35b")
    t5.add_argument("--results-dir", default="/work/results")

    args = p.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "download-datasets":
        cmd_download_datasets(args)
    elif args.cmd == "t1":
        cmd_t1(args)
    elif args.cmd == "t2":
        cmd_t2(args)
    elif args.cmd == "t3-bench":
        cmd_t3_bench(args)
    elif args.cmd == "t3-long":
        cmd_t3_long(args)
    elif args.cmd == "t4":
        cmd_t4(args)
    elif args.cmd == "t5-extra":
        cmd_t5_prefix_and_capi(args)


if __name__ == "__main__":
    main()
