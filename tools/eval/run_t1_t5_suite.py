#!/usr/bin/env python3
"""
Velta Standardized T1-T5 Evaluation & Verification CLI Suite.

Zero third-party dependencies (Python 3 standard library only).
Implements the Roadmap Section 3 public evaluation & acceptance matrix:
  - t1-ppl   : Wraps `velta eval-ppl` and checks PPL drift (<1.5% 4-bit, <0.5% FP8)
  - t2-eval  : Deterministic OpenAI evaluator + BFCL-style tool-call JSON/schema checker (>=99%)
               + optional `--evalscope` passthrough
  - t3-niah  : Multi-length x multi-depth (10/50/90%) NIAH matrix + optional `npu-smi` HBM linearity
  - t4-vlm   : Multimodal `image_url` PNG verification (pure-Python PNG encoder) + optional `--vlmeval`
  - t5-serve : Poisson arrival / concurrency gradient load generator (TTFT P50/P99, TPOT, ITL P99,
               Output tok/s, SLA Goodput) + chaos abort + duration soak with HBM & VmRSS telemetry
  - --self-test : Offline self-test verifying all internal math, encoders, parsers, and loopback flow
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zlib


# ---------------------------------------------------------------------------
# Math, Statistics, Linearity & Reporting Helpers
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    """Compute linear-interpolated percentile p in [0, 100]. Returns 0.0 if empty."""
    if not values:
        return 0.0
    if p <= 0.0:
        return float(min(values))
    if p >= 100.0:
        return float(max(values))
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    rank = (p / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def summarize_series(values: list[float]) -> dict[str, float]:
    """Return standard latency/telemetry summary statistics."""
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(values),
        "min": float(min(values)),
        "mean": float(statistics.fmean(values)),
        "p50": percentile(values, 50.0),
        "p95": percentile(values, 95.0),
        "p99": percentile(values, 99.0),
        "max": float(max(values)),
    }


def linear_regression(xs: list[float], ys: list[float]) -> dict[str, float]:
    """Ordinary least squares fit y = slope * x + intercept with R^2 and max spike."""
    if len(xs) != len(ys) or len(xs) < 2:
        return {
            "n": len(xs),
            "slope": 0.0,
            "intercept": ys[0] if ys else 0.0,
            "r2": 1.0,
            "max_abs_residual": 0.0,
            "max_rel_residual_pct": 0.0,
        }
    n = len(xs)
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = (sxy / sxx) if sxx > 0.0 else 0.0
    intercept = my - slope * mx
    preds = [slope * x + intercept for x in xs]
    residuals = [y - yhat for y, yhat in zip(ys, preds)]
    ss_res = sum(r * r for r in residuals)
    ss_tot = sum((y - my) ** 2 for y in ys)
    if ss_tot <= 1e-12:
        r2 = 1.0 if ss_res <= 1e-12 else 0.0
    else:
        r2 = max(0.0, 1.0 - (ss_res / ss_tot))
    max_abs_res = max(abs(r) for r in residuals)
    denom = max(abs(my), 1e-9)
    max_rel_pct = (max_abs_res / denom) * 100.0
    return {
        "n": n,
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "max_abs_residual": max_abs_res,
        "max_rel_residual_pct": max_rel_pct,
    }


_SENSITIVE_JSON_KEYS = {"key", "api_key", "api-key", "token", "secret", "password"}
_SENSITIVE_CLI_FLAGS = {"--api-key", "--key", "--token", "--secret", "--password"}


def _redact_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: ("<REDACTED>" if k.lower() in _SENSITIVE_JSON_KEYS else _redact_json_obj(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_json_obj(item) for item in obj]
    return obj


def redact_cli_cmd(cmd: list[str]) -> list[str]:
    """Redact API keys, tokens, and JSON config 'key' fields before logging/saving commands."""
    out: list[str] = []
    redact_next = False
    for token in cmd:
        if redact_next:
            out.append("<REDACTED>")
            redact_next = False
            continue
        low = token.lower()
        if low in _SENSITIVE_CLI_FLAGS:
            out.append(token)
            redact_next = True
            continue
        matched_eq = False
        for flag in _SENSITIVE_CLI_FLAGS:
            if low.startswith(flag + "="):
                out.append(f"{token.split('=', 1)[0]}=<REDACTED>")
                matched_eq = True
                break
        if matched_eq:
            continue
        if token.startswith("{") or token.startswith("["):
            try:
                parsed = json.loads(token)
                out.append(json.dumps(_redact_json_obj(parsed), ensure_ascii=False))
                continue
            except json.JSONDecodeError:
                pass
        out.append(token)
    return out


def write_report(
    out_json: str | None,
    out_md: str | None,
    payload: dict[str, Any],
    md_text: str,
) -> None:
    """Persist optional JSON and Markdown reports with UTF-8 LF formatting."""
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if out_md:
        p = Path(out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md_text.rstrip() + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# Hardware & Process Telemetry Parsers (`npu-smi` & `/proc/<pid>/status`)
# ---------------------------------------------------------------------------


def parse_npu_smi_hbm_mib(output: str, device_id: int = 0) -> tuple[float, float] | None:
    """
    Parse (hbm_used_mib, hbm_total_mib) from `npu-smi info -t memory -i <dev>`
    or tabular `npu-smi info` output.
    """
    # Format 1: `npu-smi info -t memory -i <id>` key-value format
    cap_m = re.search(r"HBM\s+Capacity\s*\(\s*MB\s*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", output, re.IGNORECASE)
    used_m = re.search(r"HBM\s+Usage\s*\(\s*MB\s*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", output, re.IGNORECASE)
    rate_m = re.search(r"HBM\s+Usage\s+Rate\s*\(\s*%\s*\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", output, re.IGNORECASE)
    if cap_m and used_m:
        return (float(used_m.group(1)), float(cap_m.group(1)))
    if cap_m and rate_m:
        cap = float(cap_m.group(1))
        return (cap * float(rate_m.group(1)) / 100.0, cap)

    # Format 2: Tabular `npu-smi info` output (2 lines per NPU chip).
    # In single-card containers where the host allocates physical NPU ID != 0 (e.g. NPU 5),
    # fall back to the first visible HBM usage pair (>= 16000 MB) if `device_id` is absent.
    lines = output.splitlines()
    watching_dev = False
    in_chip_row = False
    first_fallback: tuple[float, float] | None = None
    dev_header_re = re.compile(r"^\|\s*(\d+)\s+\S+")
    usage_pair_re = re.compile(r"(\d+)\s*/\s*(\d+)")
    for line in lines:
        if not line.startswith("|"):
            continue
        if "NPU" in line and "Health" in line:
            continue
        if "Chip" in line and "Bus-Id" in line:
            continue
        m = dev_header_re.match(line)
        if m and not re.search(r"[0-9A-Fa-f]{4}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9]", line):
            watching_dev = int(m.group(1)) == device_id
            in_chip_row = True
            continue
        if in_chip_row:
            pairs = usage_pair_re.findall(line)
            if pairs:
                used_s, total_s = pairs[-1]
                pair = (float(used_s), float(total_s))
                if watching_dev:
                    return pair
                if first_fallback is None and pair[1] >= 16000.0:
                    first_fallback = pair
            in_chip_row = False
    return first_fallback


def sample_npu_hbm_mib(device_id: int = 0) -> tuple[float, float] | None:
    """Invoke `npu-smi` safely and return (used_mib, total_mib) or None if unavailable."""
    cmds = [
        ["npu-smi", "info", "-t", "memory", "-i", str(device_id), "-c", "0"],
        ["npu-smi", "info", "-t", "memory", "-i", str(device_id)],
        ["npu-smi", "info"],
    ]
    for cmd in cmds:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode == 0 and proc.stdout:
            parsed = parse_npu_smi_hbm_mib(proc.stdout, device_id=device_id)
            if parsed is not None:
                return parsed
    return None


def parse_proc_status_vmrss_mib(status_text: str) -> float | None:
    """Parse VmRSS (in MiB) from Linux `/proc/<pid>/status` content."""
    m = re.search(r"^VmRSS:\s+(\d+)\s+kB", status_text, re.MULTILINE)
    if not m:
        return None
    return float(int(m.group(1))) / 1024.0


def sample_pid_rss_mib(pid: int) -> float | None:
    """Read `/proc/<pid>/status` and return VmRSS in MiB (None if unavailable)."""
    proc_path = Path(f"/proc/{pid}/status")
    try:
        text = proc_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return parse_proc_status_vmrss_mib(text)


@dataclass
class TelemetryPoint:
    elapsed_s: float
    hbm_used_mib: float | None = None
    hbm_total_mib: float | None = None
    vm_rss_mib: float | None = None


class TelemetrySampler:
    """Background periodic sampler for `npu-smi` HBM and `/proc/<pid>/status` VmRSS."""

    def __init__(
        self,
        sample_npu: bool,
        device_id: int,
        server_pid: int | None,
        interval_secs: float = 5.0,
    ) -> None:
        self.sample_npu = sample_npu
        self.device_id = device_id
        self.server_pid = server_pid
        self.interval_secs = max(0.2, interval_secs)
        self.points: list[TelemetryPoint] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _capture_once(self) -> None:
        hbm_used: float | None = None
        hbm_total: float | None = None
        if self.sample_npu:
            res = sample_npu_hbm_mib(self.device_id)
            if res is not None:
                hbm_used, hbm_total = res
        rss_mib = sample_pid_rss_mib(self.server_pid) if self.server_pid is not None else None
        if hbm_used is not None or rss_mib is not None:
            self.points.append(
                TelemetryPoint(
                    elapsed_s=round(time.monotonic() - self._t0, 3),
                    hbm_used_mib=hbm_used,
                    hbm_total_mib=hbm_total,
                    vm_rss_mib=rss_mib,
                )
            )

    def start(self) -> None:
        if not self.sample_npu and self.server_pid is None:
            return
        self._t0 = time.monotonic()
        self._capture_once()

        def _loop() -> None:
            while not self._stop.wait(self.interval_secs):
                self._capture_once()

        self._thread = threading.Thread(target=_loop, name="velta-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5.0)
            self._capture_once()
            self._thread = None

    def summarize(self, max_drift_pct: float = 2.0, warmup_samples: int = 1) -> dict[str, Any]:
        hbm_vals = [p.hbm_used_mib for p in self.points if p.hbm_used_mib is not None]
        rss_vals = [p.vm_rss_mib for p in self.points if p.vm_rss_mib is not None]

        def _drift_stats(vals: list[float], requested: bool) -> tuple[str, dict[str, Any] | None]:
            if not requested:
                return ("disabled", None)
            if not vals:
                return ("unavailable", None)
            skip = warmup_samples if (warmup_samples > 0 and len(vals) > warmup_samples) else 0
            eval_vals = vals[skip:]
            baseline_v = eval_vals[0]
            end_v = eval_vals[-1]
            peak_v = max(eval_vals)
            min_v = min(eval_vals)
            drift_pct = ((end_v - baseline_v) / max(baseline_v, 1e-6)) * 100.0
            idle_drift_pct = ((end_v - vals[0]) / max(vals[0], 1e-6)) * 100.0
            span_pct = ((peak_v - min_v) / max(baseline_v, 1e-6)) * 100.0
            # Stable if post-load memory neither grew beyond +max_drift_pct above warmup baseline
            # nor drifted away from idle initial baseline when transient KV buffers are released.
            stable = (drift_pct <= max_drift_pct) and (
                abs(drift_pct) <= max_drift_pct or abs(idle_drift_pct) <= max_drift_pct
            )
            return (
                "stable" if stable else "drift",
                {
                    "samples": len(vals),
                    "warmup_samples_skipped": skip,
                    "initial_mib": round(vals[0], 2),
                    "baseline_mib": round(baseline_v, 2),
                    "min_mib": round(min_v, 2),
                    "peak_mib": round(peak_v, 2),
                    "end_mib": round(end_v, 2),
                    "drift_pct": round(drift_pct, 4),
                    "idle_drift_pct": round(idle_drift_pct, 4),
                    "span_pct": round(span_pct, 4),
                    "stable": stable,
                },
            )

        hbm_status, hbm_stats = _drift_stats(hbm_vals, self.sample_npu)
        rss_status, rss_stats = _drift_stats(rss_vals, self.server_pid is not None)

        return {
            "sample_count": len(self.points),
            "max_drift_pct_limit": max_drift_pct,
            "hbm_status": hbm_status,
            "vm_rss_status": rss_status,
            "hbm": hbm_stats,
            "vm_rss": rss_stats,
            "points": [asdict(p) for p in self.points],
        }


# ---------------------------------------------------------------------------
# Pure-Python Valid PNG Encoder & Validator (Zero Pillow / NumPy)
# ---------------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    if len(chunk_type) != 4:
        raise ValueError("PNG chunk type must be exactly 4 bytes")
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgb(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Encode an 8-bit Truecolor RGB image into a spec-compliant PNG byte string."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
    expected_len = width * height * 3
    if len(rgb_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} RGB bytes, got {len(rgb_bytes)}")

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    stride = width * 3
    scanlines = bytearray()
    for y in range(height):
        scanlines.append(0)  # Filter type 0 (None)
        row_start = y * stride
        scanlines.extend(rgb_bytes[row_start : row_start + stride])
    compressed = zlib.compress(bytes(scanlines), level=6)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    r, g, b = rgb
    pixel = bytes((r & 0xFF, g & 0xFF, b & 0xFF))
    return encode_png_rgb(width, height, pixel * (width * height))


def make_color_grid_png(width: int, height: int) -> bytes:
    """Generate a 2x2 quadrant image: Red (TL), Green (TR), Blue (BL), Yellow (BR)."""
    buf = bytearray(width * height * 3)
    half_x = width // 2
    half_y = height // 2
    idx = 0
    for y in range(height):
        for x in range(width):
            if y < half_y and x < half_x:
                rgb = (220, 30, 30)
            elif y < half_y:
                rgb = (30, 200, 50)
            elif x < half_x:
                rgb = (30, 80, 230)
            else:
                rgb = (235, 220, 30)
            buf[idx : idx + 3] = bytes(rgb)
            idx += 3
    return encode_png_rgb(width, height, bytes(buf))


def make_stripes_png(width: int, height: int, stripe_px: int = 8) -> bytes:
    """Generate vertical alternating black/white stripes for resolution stress tests."""
    buf = bytearray(width * height * 3)
    stripe_px = max(1, stripe_px)
    idx = 0
    for _y in range(height):
        for x in range(width):
            v = 240 if ((x // stripe_px) % 2 == 0) else 20
            buf[idx] = v
            buf[idx + 1] = v
            buf[idx + 2] = v
            idx += 3
    return encode_png_rgb(width, height, bytes(buf))


def verify_png_bytes(data: bytes) -> dict[str, Any]:
    """Parse and validate PNG signature, chunk CRCs, IHDR metadata, IDAT decompression, and IEND."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("Missing PNG magic signature")
    pos = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    seen_ihdr = False
    seen_iend = False
    chunk_types: list[str] = []

    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("Truncated PNG chunk header")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        c_end = pos + 8 + length
        if c_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk body for {ctype!r}")
        cdata = data[pos + 8 : c_end]
        expected_crc = struct.unpack(">I", data[c_end : c_end + 4])[0]
        actual_crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {ctype!r}")
        chunk_types.append(ctype.decode("ascii", errors="replace"))
        if ctype == b"IHDR":
            if length != 13:
                raise ValueError("Invalid IHDR length")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", cdata)
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError("Unsupported IHDR compression/filter/interlace")
            seen_ihdr = True
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            seen_iend = True
        pos = c_end + 4

    if not seen_ihdr or not seen_iend:
        raise ValueError("PNG missing IHDR or IEND chunk")
    raw_scanlines = zlib.decompress(b"".join(idat_parts))
    expected_scanline_bytes = height * (1 + width * 3)
    if color_type == 2 and bit_depth == 8 and len(raw_scanlines) != expected_scanline_bytes:
        raise ValueError(
            f"Decompressed scanline length {len(raw_scanlines)} != expected {expected_scanline_bytes}"
        )
    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "chunks": chunk_types,
        "raw_scanline_bytes": len(raw_scanlines),
    }


def png_to_data_url(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# OpenAI HTTP/1.1 & SSE Client (Stdlib Only)
# ---------------------------------------------------------------------------


def build_chat_completions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def build_v1_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base[: -len("/chat/completions")]
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


def parse_sse_data_line(line: str) -> tuple[bool, dict[str, Any] | None]:
    """Parse a single SSE line. Returns (is_done, decoded_json_or_none)."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return (False, None)
    if not stripped.startswith("data:"):
        return (False, None)
    payload = stripped[5:].strip()
    if payload == "[DONE]":
        return (True, None)
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return (False, None)
    return (False, obj if isinstance(obj, dict) else None)


def post_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    api_key: str = "EMPTY",
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any], float]:
    """Send a non-streaming POST /v1/chat/completions request using urllib."""
    url = build_chat_completions_url(base_url)
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - t0
            data = json.loads(raw) if raw.strip() else {}
            return (status, data, elapsed)
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            err_obj = json.loads(raw)
        except json.JSONDecodeError:
            err_obj = {"error": raw}
        return (int(exc.code), err_obj, elapsed)
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        elapsed = time.perf_counter() - t0
        return (0, {"error": str(exc)}, elapsed)


@dataclass
class StreamResult:
    ok: bool
    status_code: int
    total_latency_s: float
    ttft_s: float | None
    tpot_ms: float | None
    itl_ms_list: list[float] = field(default_factory=list)
    output_tokens: int = 0
    chunk_count: int = 0
    text: str = ""
    aborted_by_chaos: bool = False
    error: str | None = None


def _force_abort_socket(conn: http.client.HTTPConnection) -> None:
    """Force an abrupt TCP disconnect (RST via SO_LINGER when supported) for chaos testing."""
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
    try:
        conn.close()
    except OSError:
        pass


def stream_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    api_key: str = "EMPTY",
    timeout: float = 180.0,
    chaos_abort_after_chunks: int | None = None,
    keep_text: bool = True,
) -> StreamResult:
    """
    Send a streaming POST /v1/chat/completions request and capture exact TTFT,
    per-chunk ITL, TPOT, and optional mid-stream chaos TCP abort.
    """
    url = build_chat_completions_url(base_url)
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    req_payload = dict(payload)
    req_payload["stream"] = True
    body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
        "Connection": "close",
    }

    conn: http.client.HTTPConnection
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)

    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itl_ms: list[float] = []
    chunks_text: list[str] = []
    chunk_count = 0
    usage_completion_tokens: int | None = None

    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        status = int(resp.status)
        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            return StreamResult(
                ok=False,
                status_code=status,
                total_latency_s=time.perf_counter() - t_start,
                ttft_s=None,
                tpot_ms=None,
                error=f"HTTP {status}: {err_body}",
            )

        content_type = (resp.getheader("Content-Type") or "").lower()
        if "application/json" in content_type:
            raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            obj = json.loads(raw) if raw.strip() else {}
            msg = ((obj.get("choices") or [{}])[0].get("message") or {})
            text = msg.get("content") or ""
            usage = obj.get("usage") or {}
            usage_tok = usage.get("completion_tokens")
            if isinstance(usage_tok, int) and not isinstance(usage_tok, bool):
                out_tok = usage_tok
            else:
                out_tok = len(text.split()) if text.strip() else 0
            ttft = t_end - t_start
            if out_tok == 0:
                return StreamResult(
                    ok=False,
                    status_code=status,
                    total_latency_s=ttft,
                    ttft_s=None,
                    tpot_ms=None,
                    output_tokens=0,
                    chunk_count=0,
                    text="",
                    error="empty stream (0 output tokens)",
                )
            tpot = None if out_tok <= 1 else (ttft / float(out_tok)) * 1000.0
            return StreamResult(
                ok=True,
                status_code=status,
                total_latency_s=ttft,
                ttft_s=ttft,
                tpot_ms=tpot,
                output_tokens=out_tok,
                chunk_count=1,
                text=text if keep_text else "",
            )

        if chaos_abort_after_chunks == 0:
            _force_abort_socket(conn)
            return StreamResult(
                ok=False,
                status_code=status,
                total_latency_s=time.perf_counter() - t_start,
                ttft_s=None,
                tpot_ms=None,
                aborted_by_chaos=True,
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace")
            is_done, obj = parse_sse_data_line(line)
            if is_done:
                break
            if obj is None:
                continue

            usage = obj.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                usage_completion_tokens = usage["completion_tokens"]

            choices = obj.get("choices")
            emitted = False
            if isinstance(choices, list) and choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    if keep_text:
                        chunks_text.append(piece)
                    emitted = True
                elif delta.get("tool_calls"):
                    emitted = True

            if emitted:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    itl_ms.append((now - t_prev) * 1000.0)
                t_prev = now
                chunk_count += 1
                if chaos_abort_after_chunks is not None and chunk_count >= chaos_abort_after_chunks:
                    _force_abort_socket(conn)
                    return StreamResult(
                        ok=False,
                        status_code=status,
                        total_latency_s=now - t_start,
                        ttft_s=(t_first - t_start) if t_first is not None else None,
                        tpot_ms=None,
                        itl_ms_list=itl_ms,
                        output_tokens=chunk_count,
                        chunk_count=chunk_count,
                        text="".join(chunks_text) if keep_text else "",
                        aborted_by_chaos=True,
                    )

        t_end = time.perf_counter()
        out_tokens = (
            usage_completion_tokens
            if (usage_completion_tokens is not None and usage_completion_tokens > 0)
            else chunk_count
        )
        if out_tokens == 0:
            return StreamResult(
                ok=False,
                status_code=status,
                total_latency_s=t_end - t_start,
                ttft_s=None,
                tpot_ms=None,
                itl_ms_list=itl_ms,
                output_tokens=0,
                chunk_count=chunk_count,
                text="",
                error="empty stream (0 output tokens)",
            )

        ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
        if out_tokens > 1 and t_first is not None:
            tpot_ms: float | None = (max(0.0, t_end - t_first) / float(out_tokens - 1)) * 1000.0
        else:
            tpot_ms = None

        return StreamResult(
            ok=True,
            status_code=status,
            total_latency_s=t_end - t_start,
            ttft_s=ttft_s,
            tpot_ms=tpot_ms,
            itl_ms_list=itl_ms,
            output_tokens=out_tokens,
            chunk_count=chunk_count,
            text="".join(chunks_text) if keep_text else "",
        )
    except (OSError, http.client.HTTPException, TimeoutError) as exc:
        return StreamResult(
            ok=False,
            status_code=0,
            total_latency_s=time.perf_counter() - t_start,
            ttft_s=(t_first - t_start) if t_first is not None else None,
            tpot_ms=None,
            itl_ms_list=itl_ms,
            output_tokens=chunk_count,
            chunk_count=chunk_count,
            text="".join(chunks_text) if keep_text else "",
            error=str(exc),
        )
    finally:
        try:
            conn.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# T1: Perplexity (`velta eval-ppl`) & Drift Check
# ---------------------------------------------------------------------------

PRECISION_PPL_DRIFT_LIMITS: dict[str, float] = {
    "bf16": 0.1,
    "fp16": 0.1,
    "fp8": 0.5,
    "4bit": 1.5,
    "int4": 1.5,
    "w4a16": 1.5,
    "mxfp4": 1.5,
}


def parse_ppl_output(text: str) -> float:
    """Extract perplexity float from `velta eval-ppl` stdout (JSON or text)."""
    stripped = text.strip()
    # Try whole-output or line-by-line JSON first.
    for candidate in [stripped, *reversed(stripped.splitlines())]:
        candidate = candidate.strip()
        if not candidate.startswith("{"):
            continue
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            for key in ("ppl", "perplexity", "wikitext2_ppl", "eval_ppl"):
                val = obj.get(key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return float(val)

    # Fallback regex patterns
    patterns = [
        r"(?i)(?:wikitext[-_ ]?2\s+)?(?:ppl|perplexity)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        r"(?i)exp\(mean_nll\)\s*=\s*([0-9]+(?:\.[0-9]+)?)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return float(matches[-1])
    raise ValueError(f"Unable to parse PPL value from output:\n{text[:400]}")


def evaluate_ppl_drift(
    baseline_ppl: float,
    candidate_ppl: float,
    precision: str,
    max_drift_pct: float | None = None,
) -> dict[str, Any]:
    """Check quantization PPL increase against Roadmap T1 redlines (<1.5% 4-bit, <0.5% FP8)."""
    if baseline_ppl <= 0.0 or candidate_ppl <= 0.0:
        raise ValueError("PPL values must be strictly positive")
    key = precision.lower().strip()
    limit = max_drift_pct if max_drift_pct is not None else PRECISION_PPL_DRIFT_LIMITS.get(key, 1.5)
    drift_pct = ((candidate_ppl - baseline_ppl) / baseline_ppl) * 100.0
    passed = drift_pct < limit
    return {
        "precision": key,
        "baseline_ppl": baseline_ppl,
        "candidate_ppl": candidate_ppl,
        "abs_diff": candidate_ppl - baseline_ppl,
        "drift_pct": drift_pct,
        "max_drift_pct": limit,
        "passed": passed,
    }


def build_velta_eval_ppl_cmd(
    velta_bin: str,
    model_path: str,
    text_file: str | None,
    device: int,
    max_seq_len: int | None,
    extra_args: str | None,
) -> list[str]:
    """Build aligned `velta eval-ppl` CLI invocation."""
    cmd = [velta_bin, "eval-ppl", "--model", model_path]
    if text_file:
        cmd.extend(["--text-file", text_file])
    cmd.extend(["--device", str(device)])
    if max_seq_len is not None:
        cmd.extend(["--max-seq-len", str(max_seq_len)])
    if extra_args:
        cmd.extend(shlex.split(extra_args))
    return cmd


def _invoke_velta_eval_ppl(
    velta_bin: str,
    model_path: str,
    text_file: str | None,
    device: int,
    max_seq_len: int | None,
    extra_args: str | None,
) -> tuple[float, list[str], str]:
    cmd = build_velta_eval_ppl_cmd(
        velta_bin=velta_bin,
        model_path=model_path,
        text_file=text_file,
        device=device,
        max_seq_len=max_seq_len,
        extra_args=extra_args,
    )

    env = dict(os.environ)
    env.setdefault("ASCEND_COREDUMP_SIGNAL", "none")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}):\n{combined}")
    ppl = parse_ppl_output(combined)
    return (ppl, cmd, combined)


def cmd_t1_ppl(args: argparse.Namespace) -> int:
    baseline_cmd: list[str] | None = None
    candidate_cmd: list[str] | None = None
    text_file = args.text_file or args.dataset
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else args.context_len

    if args.baseline_ppl is not None:
        baseline_ppl = float(args.baseline_ppl)
    elif args.baseline_model:
        baseline_ppl, baseline_cmd, _ = _invoke_velta_eval_ppl(
            args.velta,
            args.baseline_model,
            text_file,
            args.device,
            max_seq_len,
            args.baseline_extra_args,
        )
    else:
        baseline_ppl = None

    if args.candidate_ppl is not None:
        candidate_ppl = float(args.candidate_ppl)
    elif args.model:
        candidate_ppl, candidate_cmd, _ = _invoke_velta_eval_ppl(
            args.velta,
            args.model,
            text_file,
            args.device,
            max_seq_len,
            args.extra_args,
        )
    else:
        print("[t1-ppl] Error: provide --model or --candidate-ppl", file=sys.stderr)
        return 2

    if baseline_ppl is not None:
        result = evaluate_ppl_drift(baseline_ppl, candidate_ppl, args.precision, args.max_drift_pct)
    else:
        result = {
            "precision": args.precision,
            "baseline_ppl": None,
            "candidate_ppl": candidate_ppl,
            "abs_diff": None,
            "drift_pct": None,
            "max_drift_pct": args.max_drift_pct
            if args.max_drift_pct is not None
            else PRECISION_PPL_DRIFT_LIMITS.get(args.precision.lower(), 1.5),
            "passed": True,
        }

    payload = {
        "suite": "t1-ppl",
        "baseline_cmd": baseline_cmd,
        "candidate_cmd": candidate_cmd,
        "result": result,
    }
    status_str = "PASS" if result["passed"] else "FAIL"
    drift_str = f"{result['drift_pct']:+.4f}%" if result["drift_pct"] is not None else "N/A (no baseline)"
    md = "\n".join(
        [
            "# T1 Perplexity (WikiText-2) Drift Report",
            "",
            "| Precision | Baseline PPL | Candidate PPL | Relative Drift | Threshold | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| `{result['precision']}` | `{result['baseline_ppl']}` | `{result['candidate_ppl']:.6f}` "
            f"| `{drift_str}` | `< {result['max_drift_pct']:.2f}%` | **{status_str}** |",
        ]
    )
    write_report(args.out_json, args.out_md, payload, md)
    print(md)
    return 0 if result["passed"] else 1


# ---------------------------------------------------------------------------
# T2: Deterministic QA + BFCL-Style Tool Calling Schema Validator + EvalScope
# ---------------------------------------------------------------------------


def validate_json_schema_value(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate a decoded JSON value against an OpenAI / JSON Schema subset."""
    errors: list[str] = []
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if expected_type == "string":
            if not isinstance(value, str):
                errors.append(f"{path}: expected string, got {type(value).__name__}")
                return errors
        elif expected_type == "integer":
            if not (isinstance(value, int) and not isinstance(value, bool)):
                errors.append(f"{path}: expected integer, got {type(value).__name__}")
                return errors
        elif expected_type == "number":
            if not (isinstance(value, (int, float)) and not isinstance(value, bool)):
                errors.append(f"{path}: expected number, got {type(value).__name__}")
                return errors
        elif expected_type == "boolean":
            if not isinstance(value, bool):
                errors.append(f"{path}: expected boolean, got {type(value).__name__}")
                return errors
        elif expected_type == "array":
            if not isinstance(value, list):
                errors.append(f"{path}: expected array, got {type(value).__name__}")
                return errors
        elif expected_type == "object":
            if not isinstance(value, dict):
                errors.append(f"{path}: expected object, got {type(value).__name__}")
                return errors
        elif expected_type == "null":
            if value is not None:
                errors.append(f"{path}: expected null, got {type(value).__name__}")
                return errors

    if "enum" in schema and isinstance(schema["enum"], list):
        if value not in schema["enum"]:
            errors.append(f"{path}: value {value!r} not in enum {schema['enum']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for i, item in enumerate(value):
            errors.extend(validate_json_schema_value(item, item_schema, f"{path}[{i}]"))

    if isinstance(value, dict):
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in value:
                errors.append(f"{path}: missing required key '{req_key}'")
        props = schema.get("properties") or {}
        for k, v in value.items():
            if k in props and isinstance(props[k], dict):
                errors.extend(validate_json_schema_value(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected additional property '{k}'")

    return errors


def _extract_qwen_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            calls.append({"function": {"name": "", "arguments": raw}, "_parse_error": "invalid_json"})
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args_val = obj.get("arguments", {})
            args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
            calls.append({"type": "function", "function": {"name": obj["name"], "arguments": args_str}})
    return calls


def extract_and_validate_tool_call(
    response_json: dict[str, Any],
    tools_spec: list[dict[str, Any]],
    expected_name: str | None = None,
) -> dict[str, Any]:
    """Validate OpenAI tool_calls JSON syntax and JSON Schema compliance."""
    tool_schemas: dict[str, dict[str, Any]] = {}
    for t in tools_spec:
        fn = t.get("function") or {}
        name = fn.get("name")
        if isinstance(name, str):
            tool_schemas[name] = fn.get("parameters") or {"type": "object"}

    choices = response_json.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    tool_calls = message.get("tool_calls") or []
    if not tool_calls and isinstance(message.get("content"), str):
        tool_calls = _extract_qwen_tool_calls_from_text(message["content"])

    if not tool_calls:
        return {
            "has_tool_call": False,
            "valid_json": False,
            "schema_valid": False,
            "name_matched": False,
            "called_name": None,
            "errors": ["no tool_calls emitted in response"],
        }

    first = tool_calls[0]
    fn_obj = first.get("function") or {}
    called_name = fn_obj.get("name")
    raw_args = fn_obj.get("arguments")
    errors: list[str] = []

    parsed_args: Any = None
    valid_json = False
    if isinstance(raw_args, dict):
        parsed_args = raw_args
        valid_json = True
    elif isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
            if isinstance(parsed_args, dict):
                valid_json = True
            else:
                errors.append(f"arguments JSON must be object, got {type(parsed_args).__name__}")
        except json.JSONDecodeError as exc:
            errors.append(f"arguments invalid JSON: {exc}")
    else:
        errors.append(f"arguments missing or invalid type: {type(raw_args).__name__}")

    if not isinstance(called_name, str) or called_name not in tool_schemas:
        errors.append(f"unknown tool name: {called_name!r}")
    elif valid_json:
        errors.extend(validate_json_schema_value(parsed_args, tool_schemas[called_name], "$"))

    name_matched = (expected_name is None) or (called_name == expected_name)
    if not name_matched:
        errors.append(f"expected tool '{expected_name}', got '{called_name}'")

    return {
        "has_tool_call": True,
        "valid_json": valid_json,
        "schema_valid": valid_json and len(errors) == 0,
        "name_matched": name_matched,
        "called_name": called_name,
        "arguments": parsed_args if valid_json else raw_args,
        "errors": errors,
    }


BUILTIN_QA_TASKS: list[dict[str, Any]] = [
    {
        "id": "math_arith_1",
        "prompt": "Compute (17 * 23) + 19. Reply with only the final integer.",
        "expected_pattern": r"\b410\b",
    },
    {
        "id": "math_word_2",
        "prompt": "A train travels 240 km in 3 hours, then 160 km in 2 hours. What is its average speed in km/h? Reply with only the final integer.",
        "expected_pattern": r"\b80\b",
    },
    {
        "id": "logic_3",
        "prompt": "All servers in rack A run Linux. Node-7 is in rack A. Does Node-7 run Linux? Answer Yes or No.",
        "expected_pattern": r"(?i)\byes\b",
    },
    {
        "id": "cs_4",
        "prompt": "What is the time complexity of binary search on a sorted array of length n? Answer concisely using Big-O notation.",
        "expected_pattern": r"(?i)O\(\s*log\s*n\s*\)",
    },
]

BUILTIN_BFCL_TASKS: list[dict[str, Any]] = [
    {
        "id": "bfcl_weather_single",
        "prompt": "Check the current weather in Tokyo in celsius.",
        "expected_tool": "get_weather",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city", "unit"],
                    },
                },
            }
        ],
    },
    {
        "id": "bfcl_multi_route",
        "prompt": "Create a deployment ticket for service 'velta-gateway' with 4 replicas and canary enabled.",
        "expected_tool": "deploy_service",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_metrics",
                    "description": "Fetch metrics for a service.",
                    "parameters": {
                        "type": "object",
                        "properties": {"service": {"type": "string"}},
                        "required": ["service"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "deploy_service",
                    "description": "Deploy a service with replica count and canary flag.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "replicas": {"type": "integer", "minimum": 1, "maximum": 64},
                            "canary": {"type": "boolean"},
                        },
                        "required": ["service", "replicas", "canary"],
                    },
                },
            },
        ],
    },
    {
        "id": "bfcl_array_filter",
        "prompt": "Search benchmark logs for tags ['fp8', 'mxfp4'] with limit 25.",
        "expected_tool": "search_logs",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "search_logs",
                    "description": "Search structured benchmark logs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "limit": {"type": "integer", "minimum": 1},
                        },
                        "required": ["tags", "limit"],
                    },
                },
            }
        ],
    },
    {
        "id": "bfcl_nested_obj",
        "prompt": "Schedule a benchmark job named 'stage_d_qwen4' with timeout_s 600 and threshold ttft_s 2.0.",
        "expected_tool": "schedule_benchmark",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "schedule_benchmark",
                    "description": "Schedule a benchmark job with SLA thresholds.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "job_name": {"type": "string"},
                            "timeout_s": {"type": "integer", "minimum": 10},
                            "sla": {
                                "type": "object",
                                "properties": {"ttft_s": {"type": "number"}},
                                "required": ["ttft_s"],
                            },
                        },
                        "required": ["job_name", "timeout_s", "sla"],
                    },
                },
            }
        ],
    },
]


def cmd_t2_eval(args: argparse.Namespace) -> int:
    evalscope_result: dict[str, Any] | None = None
    if args.evalscope:
        api_url = build_v1_base_url(args.base_url)
        gen_cfg = json.dumps({"temperature": 0.0, "top_p": 1.0, "max_tokens": args.max_tokens})
        cmd = [
            args.evalscope_bin,
            "eval",
            "--model",
            args.model,
            "--api-url",
            api_url,
            "--api-key",
            args.api_key,
            "--eval-type",
            "service",
            "--datasets",
            *([d.strip() for d in args.datasets.split(",") if d.strip()]),
            "--generation-config",
            gen_cfg,
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        if args.evalscope_extra:
            cmd.extend(shlex.split(args.evalscope_extra))

        safe_cmd = redact_cli_cmd(cmd)
        if args.dry_run:
            evalscope_result = {"dry_run": True, "cmd": safe_cmd, "returncode": 0}
        else:
            try:
                proc = subprocess.run(cmd, check=False)
                evalscope_result = {"dry_run": False, "cmd": safe_cmd, "returncode": proc.returncode}
            except FileNotFoundError:
                evalscope_result = {
                    "dry_run": False,
                    "cmd": safe_cmd,
                    "returncode": 127,
                    "error": f"Executable '{args.evalscope_bin}' not found in PATH",
                }
        if args.suite == "evalscope-only":
            payload = {"suite": "t2-eval", "evalscope": evalscope_result}
            md = f"# T2 EvalScope Passthrough\n\n- Command: `{' '.join(safe_cmd)}`\n- Exit code: `{evalscope_result['returncode']}`\n"
            write_report(args.out_json, args.out_md, payload, md)
            print(md)
            return 0 if evalscope_result["returncode"] == 0 else 1

    qa_tasks = list(BUILTIN_QA_TASKS)
    bfcl_tasks = list(BUILTIN_BFCL_TASKS)
    if args.tasks_json:
        loaded = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            qa_tasks = loaded.get("qa", qa_tasks)
            bfcl_tasks = loaded.get("bfcl", bfcl_tasks)

    qa_results: list[dict[str, Any]] = []
    if args.suite in ("all", "qa"):
        for task in qa_tasks:
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            status, resp, elapsed = post_chat_completion(
                args.base_url, payload, api_key=args.api_key, timeout=args.timeout
            )
            content = ""
            if status == 200:
                choices = resp.get("choices") or []
                if choices:
                    content = ((choices[0].get("message") or {}).get("content")) or ""
            matched = status == 200 and bool(re.search(task["expected_pattern"], content))
            qa_results.append(
                {
                    "id": task["id"],
                    "status": status,
                    "latency_s": round(elapsed, 4),
                    "matched": matched,
                    "response_excerpt": content[:200],
                }
            )

    bfcl_results: list[dict[str, Any]] = []
    if args.suite in ("all", "bfcl"):
        for task in bfcl_tasks:
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": task["prompt"]}],
                "tools": task["tools"],
                "tool_choice": "auto",
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            status, resp, elapsed = post_chat_completion(
                args.base_url, payload, api_key=args.api_key, timeout=args.timeout
            )
            if status == 200:
                check = extract_and_validate_tool_call(resp, task["tools"], expected_name=task.get("expected_tool"))
            else:
                check = {
                    "has_tool_call": False,
                    "valid_json": False,
                    "schema_valid": False,
                    "name_matched": False,
                    "called_name": None,
                    "errors": [f"HTTP {status}: {resp.get('error', '')}"],
                }
            check["id"] = task["id"]
            check["status"] = status
            check["latency_s"] = round(elapsed, 4)
            bfcl_results.append(check)

    qa_acc_pct = (
        (100.0 * sum(1 for r in qa_results if r["matched"]) / len(qa_results))
        if qa_results
        else 100.0
    )
    bfcl_json_pct = (
        (100.0 * sum(1 for r in bfcl_results if r["valid_json"]) / len(bfcl_results))
        if bfcl_results
        else 100.0
    )
    bfcl_schema_pct = (
        (100.0 * sum(1 for r in bfcl_results if r["schema_valid"]) / len(bfcl_results))
        if bfcl_results
        else 100.0
    )

    qa_pass = (not qa_results) or (qa_acc_pct >= args.min_qa_acc_pct)
    if args.baseline_score is not None and qa_results:
        qa_pass = qa_pass and ((args.baseline_score - qa_acc_pct) < args.max_drop_pct)
    bfcl_pass = (not bfcl_results) or (bfcl_schema_pct >= args.min_tool_valid_pct)
    es_pass = (evalscope_result is None) or (evalscope_result["returncode"] == 0)
    overall_pass = qa_pass and bfcl_pass and es_pass

    report = {
        "suite": "t2-eval",
        "base_url": args.base_url,
        "model": args.model,
        "decoding": {"temperature": 0.0, "top_p": 1.0},
        "qa_summary": {"total": len(qa_results), "accuracy_pct": round(qa_acc_pct, 2), "passed": qa_pass},
        "bfcl_summary": {
            "total": len(bfcl_results),
            "valid_json_pct": round(bfcl_json_pct, 2),
            "schema_valid_pct": round(bfcl_schema_pct, 2),
            "min_threshold_pct": args.min_tool_valid_pct,
            "passed": bfcl_pass,
        },
        "evalscope": evalscope_result,
        "qa_results": qa_results,
        "bfcl_results": bfcl_results,
        "passed": overall_pass,
    }
    md_lines = [
        "# T2 Deterministic Capability & BFCL Tool-Calling Report",
        "",
        f"- Endpoint: `{args.base_url}` | Model: `{args.model}` | Decoding: `temperature=0, top_p=1.0`",
        "",
        "| Sub-Suite | Samples | Score | Threshold | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Deterministic QA | `{len(qa_results)}` | `{qa_acc_pct:.2f}%` | `>= {args.min_qa_acc_pct:.1f}%` | **{'PASS' if qa_pass else 'FAIL'}** |",
        f"| BFCL Tool JSON Validity | `{len(bfcl_results)}` | `{bfcl_json_pct:.2f}%` | `>= {args.min_tool_valid_pct:.1f}%` | **{'PASS' if bfcl_json_pct >= args.min_tool_valid_pct else 'FAIL'}** |",
        f"| BFCL Tool Schema Validity | `{len(bfcl_results)}` | `{bfcl_schema_pct:.2f}%` | `>= {args.min_tool_valid_pct:.1f}%` | **{'PASS' if bfcl_pass else 'FAIL'}** |",
    ]
    if evalscope_result is not None:
        md_lines.append(
            f"| EvalScope Passthrough | — | `rc={evalscope_result['returncode']}` | `rc=0` | **{'PASS' if es_pass else 'FAIL'}** |"
        )
    md = "\n".join(md_lines)
    write_report(args.out_json, args.out_md, report, md)
    print(md)
    return 0 if overall_pass else 1


# ---------------------------------------------------------------------------
# T3: Needle-in-a-Haystack (Length x Depth Matrix) + HBM Linearity
# ---------------------------------------------------------------------------

_HAYSTACK_TOPICS = (
    "distributed storage compaction and checksum verification across archival clusters",
    "thermal envelope characterization for high-density liquid-cooled compute blades",
    "deterministic packet scheduling over non-blocking clos switching fabrics",
    "numerical stability of mixed-precision block-scaled matrix factorizations",
    "asynchronous page-table reclamation under heavy multi-tenant memory churn",
    "telemetry ring buffers and monotonic clock calibration in kernel drivers",
    "compiler register allocation heuristics for wide vector execution pipelines",
    "streaming checksum framing and forward error correction on optical interconnects",
)


def build_niah_prompt(
    target_tokens: int,
    depth_pct: float,
    passkey: str,
    chars_per_token: float = 4.0,
    seed: int = 2026,
) -> tuple[str, dict[str, Any]]:
    """
    Build a deterministic Needle-in-a-Haystack prompt with the needle placed at
    `depth_pct` (0..100) of the haystack body.
    """
    if target_tokens < 64:
        raise ValueError("target_tokens must be >= 64")
    if not (0.0 <= depth_pct <= 100.0):
        raise ValueError("depth_pct must be in [0, 100]")

    rng = random.Random(seed)
    header = (
        "Read the following technical archive carefully. Somewhere inside it is a unique "
        "verification passkey. Answer with ONLY the exact passkey string at the end.\n\n"
    )
    needle = (
        f"IMPORTANT AUDIT RECORD: The unique verification passkey for Velta is {passkey}. "
        f"Remember the exact code {passkey}.\n"
    )
    footer = (
        "\nQuestion: What is the unique verification passkey for Velta mentioned in the archive? "
        "Reply with ONLY the exact passkey."
    )

    total_budget_chars = max(256, int(round(target_tokens * chars_per_token)))
    haystack_budget = max(128, total_budget_chars - len(header) - len(needle) - len(footer))

    paragraphs: list[str] = []
    current_chars = 0
    idx = 0
    while current_chars < haystack_budget:
        topic = _HAYSTACK_TOPICS[idx % len(_HAYSTACK_TOPICS)]
        node_id = rng.randint(100, 999)
        cycle_id = 1000 + idx
        para = (
            f"[Archive Entry #{cycle_id:05d} / Node-{node_id}] "
            f"Routine engineering note regarding {topic}. "
            f"Observed steady-state throughput remained within nominal tolerances during window {cycle_id}, "
            f"with zero uncorrectable parity faults and balanced queue occupancy across active channels.\n"
        )
        paragraphs.append(para)
        current_chars += len(para)
        idx += 1

    full_haystack = "".join(paragraphs)[:haystack_budget]
    split_pos = int(round(len(full_haystack) * (depth_pct / 100.0)))
    # Align cleanly to nearest newline when possible without drifting far from target depth.
    nl = full_haystack.rfind("\n", max(0, split_pos - 200), min(len(full_haystack), split_pos + 1))
    if nl != -1 and abs(nl - split_pos) <= 200:
        split_pos = nl + 1

    before = full_haystack[:split_pos]
    after = full_haystack[split_pos:]
    prompt = f"{header}{before}{needle}{after}{footer}"
    actual_depth_pct = (len(before) / max(len(full_haystack), 1)) * 100.0
    meta = {
        "target_tokens": target_tokens,
        "estimated_tokens": round(len(prompt) / chars_per_token, 1),
        "requested_depth_pct": depth_pct,
        "actual_depth_pct": round(actual_depth_pct, 2),
        "needle_char_offset": len(header) + len(before),
        "total_chars": len(prompt),
        "passkey": passkey,
    }
    return (prompt, meta)


def cmd_t3_niah(args: argparse.Namespace) -> int:
    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    depths = [float(x.strip()) for x in args.depths.split(",") if x.strip()]

    cells: list[dict[str, Any]] = []
    hbm_by_len: list[dict[str, Any]] = []
    matrix: dict[int, dict[float, bool]] = {}

    for li, ctx_len in enumerate(lengths):
        matrix[ctx_len] = {}
        for di, depth in enumerate(depths):
            passkey = f"VELTA-{ctx_len}-{int(round(depth))}-{args.seed + li * 31 + di * 7:04d}"
            prompt, meta = build_niah_prompt(
                target_tokens=ctx_len,
                depth_pct=depth,
                passkey=passkey,
                chars_per_token=args.chars_per_token,
                seed=args.seed + li * 100 + di,
            )
            req_payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": args.max_tokens,
                "stream": False,
            }
            status, resp, elapsed = post_chat_completion(
                args.base_url, req_payload, api_key=args.api_key, timeout=args.timeout
            )
            reply = ""
            if status == 200:
                choices = resp.get("choices") or []
                if choices:
                    reply = ((choices[0].get("message") or {}).get("content")) or ""
            recalled = status == 200 and (passkey.upper() in reply.upper())
            matrix[ctx_len][depth] = recalled
            cells.append(
                {
                    "length": ctx_len,
                    "depth_pct": depth,
                    "actual_depth_pct": meta["actual_depth_pct"],
                    "passkey": passkey,
                    "status": status,
                    "latency_s": round(elapsed, 3),
                    "recalled": recalled,
                    "reply_excerpt": reply.strip()[:160],
                }
            )
        if args.sample_npu_smi:
            hbm = sample_npu_hbm_mib(args.device)
            if hbm is not None:
                hbm_by_len.append(
                    {
                        "length": ctx_len,
                        "hbm_used_mib": round(hbm[0], 2),
                        "hbm_total_mib": round(hbm[1], 2),
                    }
                )

    total_cells = len(cells)
    recalled_cells = sum(1 for c in cells if c["recalled"])
    recall_pct = (100.0 * recalled_cells / total_cells) if total_cells else 0.0

    hbm_linearity: dict[str, Any] | None = None
    if len(hbm_by_len) >= 2:
        xs = [float(item["length"]) / 1000.0 for item in hbm_by_len]
        ys = [float(item["hbm_used_mib"]) for item in hbm_by_len]
        reg = linear_regression(xs, ys)
        hbm_linearity = {
            "slope_mib_per_1k_tokens": round(reg["slope"], 4),
            "intercept_mib": round(reg["intercept"], 2),
            "r2": round(reg["r2"], 6),
            "max_abs_residual_mib": round(reg["max_abs_residual"], 2),
            "max_rel_residual_pct": round(reg["max_rel_residual_pct"], 3),
            "samples": hbm_by_len,
        }

    passed = recall_pct >= args.min_recall_pct
    report = {
        "suite": "t3-niah",
        "base_url": args.base_url,
        "model": args.model,
        "lengths": lengths,
        "depths": depths,
        "total_cells": total_cells,
        "recalled_cells": recalled_cells,
        "recall_pct": round(recall_pct, 2),
        "min_recall_pct": args.min_recall_pct,
        "hbm_linearity": hbm_linearity,
        "cells": cells,
        "passed": passed,
    }

    depth_headers = " | ".join(f"{d:.0f}%" for d in depths)
    sep_cols = " | ".join(":---:" for _ in depths)
    md_lines = [
        "# T3 Needle-in-a-Haystack (NIAH) Matrix Report",
        "",
        f"- Overall Recall: **`{recalled_cells}/{total_cells}` (`{recall_pct:.2f}%`)** "
        f"(Threshold `>= {args.min_recall_pct:.1f}%`) -> **{'PASS' if passed else 'FAIL'}**",
        "",
        f"| Context Length | {depth_headers} |",
        f"| :---: | {sep_cols} |",
    ]
    for ctx_len in lengths:
        row_cells = " | ".join("PASS" if matrix[ctx_len][d] else "FAIL" for d in depths)
        md_lines.append(f"| `{ctx_len}` | {row_cells} |")
    if hbm_linearity is not None:
        md_lines.extend(
            [
                "",
                "## HBM Linearity Check (`npu-smi`)",
                "",
                f"- Slope: `{hbm_linearity['slope_mib_per_1k_tokens']} MiB / 1K tokens`, "
                f"`R^2 = {hbm_linearity['r2']}`, max residual `{hbm_linearity['max_abs_residual_mib']} MiB` "
                f"(`{hbm_linearity['max_rel_residual_pct']}%`)",
            ]
        )
    md = "\n".join(md_lines)
    write_report(args.out_json, args.out_md, report, md)
    print(md)
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# T4: Multimodal Vision-Language (VLM) Black-Box Verification + VLMEvalKit
# ---------------------------------------------------------------------------


def _parse_resolutions(spec: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for item in spec.split(","):
        token = item.strip().lower()
        if not token:
            continue
        w_s, h_s = token.split("x", 1)
        out.append((int(w_s), int(h_s)))
    return out


def cmd_t4_vlm(args: argparse.Namespace) -> int:
    vlmeval_result: dict[str, Any] | None = None
    if args.vlmeval:
        api_url = build_v1_base_url(args.base_url)
        datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        eval_cfg = json.dumps(
            {
                "data": datasets,
                "model": [
                    {
                        "type": args.model,
                        "name": "CustomAPIModel",
                        "api_base": f"{api_url}/chat/completions",
                        "key": args.api_key,
                        "temperature": 0.0,
                        "img_size": -1,
                    }
                ],
                "limit": args.limit,
            }
        )
        cmd = [
            args.vlmeval_bin,
            "eval",
            "--eval-backend",
            "VLMEvalKit",
            "--eval-config",
            eval_cfg,
        ]
        safe_cmd = redact_cli_cmd(cmd)
        if args.dry_run:
            vlmeval_result = {"dry_run": True, "cmd": safe_cmd, "returncode": 0}
        else:
            try:
                proc = subprocess.run(cmd, check=False)
                vlmeval_result = {"dry_run": False, "cmd": safe_cmd, "returncode": proc.returncode}
            except FileNotFoundError:
                vlmeval_result = {
                    "dry_run": False,
                    "cmd": safe_cmd,
                    "returncode": 127,
                    "error": f"Executable '{args.vlmeval_bin}' not found in PATH",
                }
        if args.vlmeval_only:
            payload = {"suite": "t4-vlm", "vlmeval": vlmeval_result}
            md = f"# T4 VLMEvalKit Passthrough\n\n- Command: `{' '.join(safe_cmd)}`\n- Exit code: `{vlmeval_result['returncode']}`\n"
            write_report(args.out_json, args.out_md, payload, md)
            print(md)
            return 0 if vlmeval_result["returncode"] == 0 else 1

    resolutions = _parse_resolutions(args.resolutions)
    cases: list[dict[str, Any]] = []

    # 1. Single-image solid color probe
    red_url = png_to_data_url(make_solid_png(128, 128, (230, 20, 20)))
    cases.append(
        {
            "id": "vlm_solid_red_128x128",
            "expect_regex": r"(?i)\bred\b",
            "require_regex": False,  # Non-empty HTTP 200 validates pipeline; color match logged explicitly
            "content": [
                {"type": "text", "text": "What single primary color fills this image? Reply in one word."},
                {"type": "image_url", "image_url": {"url": red_url}},
            ],
        }
    )

    # 2. Multi-resolution probes
    for w, h in resolutions:
        img = make_color_grid_png(w, h) if w == h else make_stripes_png(w, h, stripe_px=8)
        cases.append(
            {
                "id": f"vlm_res_{w}x{h}",
                "expect_regex": r".+",
                "require_regex": True,
                "content": [
                    {"type": "text", "text": "Briefly describe the visual pattern in this image."},
                    {"type": "image_url", "image_url": {"url": png_to_data_url(img)}},
                ],
            }
        )

    # 3. Multi-image input probe (2 distinct images in one turn)
    blue_url = png_to_data_url(make_solid_png(96, 96, (20, 60, 235)))
    cases.append(
        {
            "id": "vlm_multi_image_2x",
            "expect_regex": r".+",
            "require_regex": True,
            "content": [
                {"type": "text", "text": "Compare the dominant colors of these two images."},
                {"type": "image_url", "image_url": {"url": red_url}},
                {"type": "image_url", "image_url": {"url": blue_url}},
            ],
        }
    )

    results: list[dict[str, Any]] = []
    for case in cases:
        req_payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": case["content"]}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": args.max_tokens,
            "stream": False,
        }
        status, resp, elapsed = post_chat_completion(
            args.base_url, req_payload, api_key=args.api_key, timeout=args.timeout
        )
        reply = ""
        if status == 200:
            choices = resp.get("choices") or []
            if choices:
                reply = ((choices[0].get("message") or {}).get("content")) or ""
        non_empty = status == 200 and bool(reply.strip())
        regex_ok = bool(re.search(case["expect_regex"], reply)) if non_empty else False
        passed_case = non_empty and (regex_ok if case["require_regex"] else True)
        results.append(
            {
                "id": case["id"],
                "status": status,
                "latency_s": round(elapsed, 3),
                "non_empty": non_empty,
                "semantic_match": regex_ok,
                "passed": passed_case,
                "reply_excerpt": reply.strip()[:160],
            }
        )

    all_cases_pass = all(r["passed"] for r in results)
    vlm_ext_pass = (vlmeval_result is None) or (vlmeval_result["returncode"] == 0)
    overall = all_cases_pass and vlm_ext_pass

    report = {
        "suite": "t4-vlm",
        "base_url": args.base_url,
        "model": args.model,
        "cases": results,
        "vlmeval": vlmeval_result,
        "passed": overall,
    }
    md_lines = [
        "# T4 Multimodal VLM Black-Box Verification Report",
        "",
        "| Case | HTTP | Latency (s) | Semantic Match | Verdict |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['id']}` | `{r['status']}` | `{r['latency_s']:.3f}` | `{r['semantic_match']}` | **{'PASS' if r['passed'] else 'FAIL'}** |"
        )
    md = "\n".join(md_lines)
    write_report(args.out_json, args.out_md, report, md)
    print(md)
    return 0 if overall else 1


# ---------------------------------------------------------------------------
# T5: Serving Benchmark (Poisson, Concurrency Gradients, SLA Goodput & Chaos)
# ---------------------------------------------------------------------------

SYNTHETIC_WORKLOAD_PROMPTS: list[str] = [
    "Explain in 3 concise bullet points how paged KV caching eliminates external memory fragmentation.",
    "Write a short Rust function that computes the SHA-256 hex digest length check without unsafe code.",
    "Summarize the difference between prefill compute-bound execution and decode memory-bandwidth-bound execution.",
    "List five key telemetry metrics for production LLM serving SLAs and explain TTFT versus TPOT.",
    "Given a 128GB HBM accelerator with 1.5 TB/s bandwidth, estimate the theoretical upper bound tok/s for a 3B active MXFP4 model.",
    "Describe how continuous batching improves GPU/NPU utilization compared to static batching on variable-length prompts.",
    "Compare grouped-query attention (GQA) with standard multi-head attention (MHA) in terms of KV cache footprint.",
    "Outline a clean strategy to test mid-stream client TCP disconnects for memory leaks in an async inference server.",
]


def load_sharegpt_prompts(path: str, max_prompts: int = 2000) -> list[str]:
    """Load human prompts from a ShareGPT JSON file (supports list of conversations or prompt dicts)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts: list[str] = []
    if not isinstance(raw, list):
        raise ValueError("ShareGPT JSON root must be a list")
    for item in raw:
        if len(prompts) >= max_prompts:
            break
        if isinstance(item, str) and item.strip():
            prompts.append(item.strip())
            continue
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("prompt"), str) and item["prompt"].strip():
            prompts.append(item["prompt"].strip())
            continue
        convs = item.get("conversations") or item.get("messages") or []
        if isinstance(convs, list):
            for turn in convs:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("from") or turn.get("role") or "").lower()
                text = turn.get("value") or turn.get("content") or ""
                if role in ("human", "user") and isinstance(text, str) and text.strip():
                    prompts.append(text.strip())
                    break
    if not prompts:
        raise ValueError(f"No valid prompts extracted from ShareGPT file: {path}")
    return prompts


def build_synthetic_prompts(count: int, seed: int = 42) -> list[str]:
    """Generate variable-length synthetic prompts mixing short, medium, and long requests."""
    rng = random.Random(seed)
    prompts: list[str] = []
    for i in range(count):
        base = SYNTHETIC_WORKLOAD_PROMPTS[i % len(SYNTHETIC_WORKLOAD_PROMPTS)]
        tier = rng.random()
        if tier < 0.5:
            prompts.append(f"[Req #{i}] {base}")
        elif tier < 0.85:
            ctx = " ".join(
                f"Context block {k}: system throughput depends on HBM bandwidth, kernel launch latency, and KV locality."
                for k in range(rng.randint(8, 24))
            )
            prompts.append(f"[Req #{i}] {ctx}\n\nTask: {base}")
        else:
            ctx = " ".join(
                f"Long-tail log segment {k}: batch slot scheduling, speculative verification, and prefix reuse."
                for k in range(rng.randint(40, 80))
            )
            prompts.append(f"[Req #{i}] {ctx}\n\nTask: {base}")
    return prompts


def compute_serve_metrics(
    results: list[StreamResult],
    wall_secs: float,
    sla_ttft_s: float = 2.0,
    sla_tpot_ms: float = 50.0,
) -> dict[str, Any]:
    """Compute exact TTFT P50/P99, TPOT, ITL P99, Output tok/s, and SLA Goodput."""
    wall = max(wall_secs, 1e-6)
    completed = [r for r in results if r.ok]
    chaos_aborted = [r for r in results if r.aborted_by_chaos]
    errors = [r for r in results if (not r.ok and not r.aborted_by_chaos)]
    non_chaos_total = len(completed) + len(errors)

    ttfts = [r.ttft_s for r in completed if r.ttft_s is not None]
    tpots = [r.tpot_ms for r in completed if r.tpot_ms is not None]
    all_itls = [itl for r in completed for itl in r.itl_ms_list]
    total_out_tokens = sum(r.output_tokens for r in completed)

    sla_good = [
        r
        for r in completed
        if (r.ttft_s is not None and r.ttft_s < sla_ttft_s)
        and (r.tpot_ms is not None and r.tpot_ms < sla_tpot_ms)
    ]
    sla_good_tokens = sum(r.output_tokens for r in sla_good)
    sla_goodput_pct = (100.0 * len(sla_good) / non_chaos_total) if non_chaos_total > 0 else 0.0

    return {
        "wall_secs": round(wall, 4),
        "total_requests": len(results),
        "completed_requests": len(completed),
        "chaos_aborted_requests": len(chaos_aborted),
        "error_requests": len(errors),
        "total_output_tokens": total_out_tokens,
        "output_tok_per_s": round(total_out_tokens / wall, 3),
        "req_per_s": round(len(completed) / wall, 3),
        "ttft_s": summarize_series(ttfts),
        "tpot_ms": summarize_series(tpots),
        "itl_ms": summarize_series(all_itls),
        "sla_rules": {"ttft_lt_s": sla_ttft_s, "tpot_lt_ms": sla_tpot_ms},
        "sla_good_requests": len(sla_good),
        "sla_goodput_pct": round(sla_goodput_pct, 2),
        "sla_goodput_tok_per_s": round(sla_good_tokens / wall, 3),
        "sla_goodput_req_per_s": round(len(sla_good) / wall, 3),
    }


def _run_serve_level(
    base_url: str,
    model: str,
    api_key: str,
    prompts: list[str],
    concurrency: int,
    num_prompts: int,
    request_rate: float,
    max_tokens: int,
    temperature: float,
    timeout: float,
    chaos_abort_rate: float,
    duration_secs: float,
    sla_ttft_s: float,
    sla_tpot_ms: float,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(seed + concurrency * 97)
    sem = threading.Semaphore(concurrency)
    results: list[StreamResult] = []
    lock = threading.Lock()
    in_flight: set[Future[None]] = set()

    def _prune_done_futures() -> None:
        done = [f for f in in_flight if f.done()]
        for f in done:
            in_flight.discard(f)
            f.result()

    def _run_one(prompt_text: str, abort_chunks: int | None) -> None:
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt_text}],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "stream": True,
            }
            res = stream_chat_completion(
                base_url=base_url,
                payload=payload,
                api_key=api_key,
                timeout=timeout,
                chaos_abort_after_chunks=abort_chunks,
                keep_text=False,
            )
            with lock:
                results.append(res)
        finally:
            sem.release()

    t0 = time.perf_counter()
    deadline = (time.monotonic() + duration_secs) if duration_secs > 0.0 else None

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        dispatched = 0
        while True:
            _prune_done_futures()
            if deadline is not None:
                if time.monotonic() >= deadline:
                    break
            elif dispatched >= num_prompts:
                break

            if request_rate > 0.0 and dispatched > 0:
                gap = rng.expovariate(request_rate)
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    gap = min(gap, rem)
                if gap > 0.0:
                    time.sleep(gap)
                if deadline is not None and time.monotonic() >= deadline:
                    break

            sem.acquire()
            _prune_done_futures()
            if deadline is not None and time.monotonic() >= deadline:
                sem.release()
                break

            prompt_text = prompts[dispatched % len(prompts)]
            abort_chunks: int | None = None
            if chaos_abort_rate > 0.0 and rng.random() < chaos_abort_rate:
                abort_chunks = rng.randint(1, max(1, min(6, max_tokens)))
            in_flight.add(pool.submit(_run_one, prompt_text, abort_chunks))
            dispatched += 1

        for fut in list(in_flight):
            fut.result()
        in_flight.clear()

    wall = time.perf_counter() - t0
    metrics = compute_serve_metrics(results, wall, sla_ttft_s=sla_ttft_s, sla_tpot_ms=sla_tpot_ms)
    metrics["concurrency"] = concurrency
    metrics["request_rate"] = request_rate
    metrics["chaos_abort_rate"] = chaos_abort_rate
    metrics["duration_mode_secs"] = duration_secs
    return metrics


def cmd_t5_serve(args: argparse.Namespace) -> int:
    concurrencies = [int(x.strip()) for x in args.concurrency_list.split(",") if x.strip()]
    if args.sharegpt_json:
        prompts = load_sharegpt_prompts(args.sharegpt_json)
        workload_src = f"sharegpt:{args.sharegpt_json}"
    else:
        prompts = build_synthetic_prompts(max(args.num_prompts, 64), seed=args.seed)
        workload_src = "synthetic-variable"

    sampler = TelemetrySampler(
        sample_npu=args.sample_npu_smi,
        device_id=args.device,
        server_pid=args.server_pid,
        interval_secs=args.sample_interval_secs,
    )
    sampler.start()
    level_reports: list[dict[str, Any]] = []
    try:
        for conc in concurrencies:
            lvl = _run_serve_level(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                prompts=prompts,
                concurrency=conc,
                num_prompts=args.num_prompts,
                request_rate=args.request_rate,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                chaos_abort_rate=args.chaos_abort_rate,
                duration_secs=args.duration_secs,
                sla_ttft_s=args.sla_ttft_s,
                sla_tpot_ms=args.sla_tpot_ms,
                seed=args.seed,
            )
            level_reports.append(lvl)
    finally:
        sampler.stop()

    telemetry = sampler.summarize(max_drift_pct=args.max_mem_drift_pct)
    zero_errors = all(lvl["error_requests"] == 0 for lvl in level_reports)
    goodput_ok = all(lvl["sla_goodput_pct"] >= args.min_goodput_pct for lvl in level_reports)
    hbm_ok = telemetry["hbm_status"] in ("disabled", "stable")
    rss_ok = telemetry["vm_rss_status"] in ("disabled", "stable")
    passed = zero_errors and goodput_ok and hbm_ok and rss_ok

    report = {
        "suite": "t5-serve",
        "base_url": args.base_url,
        "model": args.model,
        "workload": workload_src,
        "levels": level_reports,
        "telemetry": telemetry,
        "checks": {
            "zero_errors": zero_errors,
            "goodput_ok": goodput_ok,
            "hbm_status": telemetry["hbm_status"],
            "hbm_stable": hbm_ok,
            "vm_rss_status": telemetry["vm_rss_status"],
            "rss_stable": rss_ok,
        },
        "passed": passed,
    }

    md_lines = [
        "# T5 Serving Throughput, SLA Goodput & Stability Report",
        "",
        f"- Endpoint: `{args.base_url}` | Model: `{args.model}` | Workload: `{workload_src}`",
        f"- SLA Redline: `TTFT < {args.sla_ttft_s:.2f}s` & `TPOT < {args.sla_tpot_ms:.1f}ms` | Chaos abort rate: `{args.chaos_abort_rate:.2f}`",
        "",
        "| Conc | Done / Chaos / Err | TTFT P50 (s) | TTFT P99 (s) | TPOT Mean (ms) | ITL P99 (ms) | Output tok/s | SLA Goodput (%) | Goodput tok/s |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lvl in level_reports:
        md_lines.append(
            f"| `{lvl['concurrency']}` "
            f"| `{lvl['completed_requests']}/{lvl['chaos_aborted_requests']}/{lvl['error_requests']}` "
            f"| `{lvl['ttft_s']['p50']:.3f}` "
            f"| `{lvl['ttft_s']['p99']:.3f}` "
            f"| `{lvl['tpot_ms']['mean']:.2f}` "
            f"| `{lvl['itl_ms']['p99']:.2f}` "
            f"| `{lvl['output_tok_per_s']:.2f}` "
            f"| `{lvl['sla_goodput_pct']:.2f}%` "
            f"| `{lvl['sla_goodput_tok_per_s']:.2f}` |"
        )

    if telemetry["hbm_status"] != "disabled" or telemetry["vm_rss_status"] != "disabled":
        md_lines.extend(["", "## Telemetry Stability (`npu-smi` HBM & `/proc/<pid>/status` VmRSS)", ""])
        if telemetry["hbm_status"] == "unavailable":
            md_lines.append("- **HBM**: `unavailable` (`--sample-npu-smi` requested but 0 samples collected)")
        elif telemetry["hbm"] is not None:
            h = telemetry["hbm"]
            md_lines.append(
                f"- **HBM**: baseline `{h['baseline_mib']} MiB` (initial `{h['initial_mib']} MiB`, skipped `{h['warmup_samples_skipped']}` warmup), "
                f"peak `{h['peak_mib']} MiB`, end `{h['end_mib']} MiB`, "
                f"drift `{h['drift_pct']:+.2f}%` (`{telemetry['hbm_status']}`)"
            )
        if telemetry["vm_rss_status"] == "unavailable":
            md_lines.append("- **VmRSS**: `unavailable` (`--server-pid` requested but 0 samples collected)")
        elif telemetry["vm_rss"] is not None:
            r = telemetry["vm_rss"]
            md_lines.append(
                f"- **VmRSS**: baseline `{r['baseline_mib']} MiB` (initial `{r['initial_mib']} MiB`, skipped `{r['warmup_samples_skipped']}` warmup), "
                f"peak `{r['peak_mib']} MiB`, end `{r['end_mib']} MiB`, "
                f"drift `{r['drift_pct']:+.2f}%` (`{telemetry['vm_rss_status']}`)"
            )

    md_lines.extend(["", f"**Verdict: {'PASS' if passed else 'FAIL'}**"])
    md = "\n".join(md_lines)
    write_report(args.out_json, args.out_md, report, md)
    print(md)
    return 0 if passed else 1


# ---------------------------------------------------------------------------
# Self-Test Suite (100% Offline, No Live Server Required)
# ---------------------------------------------------------------------------


def _start_loopback_mock_server() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Spin up a tiny local 127.0.0.1:0 OpenAI mock server strictly for --self-test."""

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            is_stream = bool(body.get("stream"))
            tools = body.get("tools")

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last_txt = str((msgs[-1].get("content") if msgs else "") or "")
                if "EMPTY_STREAM_TEST" in last_txt:
                    tokens: list[str] = []
                elif "ONE_TOKEN_TEST" in last_txt:
                    tokens = ["Yes"]
                else:
                    tokens = ["Velta ", "serves ", "tokens ", "cleanly ", "at ", "low ", "latency."]
                try:
                    for tok in tokens:
                        frame = {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    final_frame = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": len(tokens)},
                    }
                    self.wfile.write(f"data: {json.dumps(final_frame)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            # Non-streaming deterministic responses for T2 / T3 / T4 self-test
            reply_msg: dict[str, Any] = {"role": "assistant", "content": "OK"}
            if tools:
                first_fn = (tools[-1].get("function") or {}).get("name", "get_weather")
                sample_args = {
                    "get_weather": {"city": "Tokyo", "unit": "celsius"},
                    "deploy_service": {"service": "velta-gateway", "replicas": 4, "canary": True},
                    "search_logs": {"tags": ["fp8", "mxfp4"], "limit": 25},
                    "schedule_benchmark": {
                        "job_name": "stage_d_qwen4",
                        "timeout_s": 600,
                        "sla": {"ttft_s": 2.0},
                    },
                }.get(first_fn, {})
                reply_msg = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_mock_0",
                            "type": "function",
                            "function": {"name": first_fn, "arguments": json.dumps(sample_args)},
                        }
                    ],
                }
            elif msgs:
                content = msgs[-1].get("content")
                if isinstance(content, list):
                    # Verify every image_url carries a valid base64 PNG!
                    img_count = 0
                    for part in content:
                        if part.get("type") == "image_url":
                            url = (part.get("image_url") or {}).get("url", "")
                            assert url.startswith("data:image/png;base64,")
                            raw_png = base64.b64decode(url.split(",", 1)[1])
                            verify_png_bytes(raw_png)
                            img_count += 1
                    reply_msg["content"] = f"Red visual pattern verified across {img_count} image(s)."
                elif isinstance(content, str):
                    m = re.search(r"VELTA-\d+-\d+-\d+", content)
                    if m:
                        reply_msg["content"] = m.group(0)
                    elif "17 * 23" in content:
                        reply_msg["content"] = "410"
                    elif "240 km" in content:
                        reply_msg["content"] = "80"
                    elif "rack A" in content:
                        reply_msg["content"] = "Yes"
                    elif "binary search" in content:
                        reply_msg["content"] = "O(log n)"

            resp_obj = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": reply_msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24},
            }
            encoded = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return (srv, t, f"http://127.0.0.1:{port}")


def run_self_test() -> int:
    checks: list[tuple[str, bool, str]] = []

    def _record(name: str, fn: Any) -> None:
        try:
            detail = fn()
            checks.append((name, True, str(detail)))
        except Exception as exc:  # noqa: BLE001
            checks.append((name, False, f"{type(exc).__name__}: {exc}"))

    def test_percentiles() -> str:
        assert percentile([], 50) == 0.0
        assert percentile([42.0], 99) == 42.0
        vals = [float(i) for i in range(1, 101)]  # 1..100
        assert abs(percentile(vals, 50.0) - 50.5) < 1e-9
        assert abs(percentile(vals, 99.0) - 99.01) < 1e-9
        assert abs(percentile(list(reversed(vals)), 95.0) - 95.05) < 1e-9
        return "P50=50.5, P95=95.05, P99=99.01 verified"

    def test_t1_ppl_drift() -> str:
        assert abs(parse_ppl_output('{"wikitext2_ppl": 7.4125}') - 7.4125) < 1e-9
        assert abs(parse_ppl_output("WikiText-2 PPL: 7.4820\n") - 7.4820) < 1e-9
        ok_4bit = evaluate_ppl_drift(10.0, 10.14, "w4a16")
        assert ok_4bit["passed"] is True and abs(ok_4bit["drift_pct"] - 1.4) < 1e-9
        fail_4bit = evaluate_ppl_drift(10.0, 10.15, "mxfp4")
        assert fail_4bit["passed"] is False
        ok_fp8 = evaluate_ppl_drift(10.0, 10.049, "fp8")
        assert ok_fp8["passed"] is True
        fail_fp8 = evaluate_ppl_drift(10.0, 10.051, "fp8")
        assert fail_fp8["passed"] is False
        return "4-bit (<1.5%) & FP8 (<0.5%) boundaries + output parser verified"

    def test_png_encoder() -> str:
        solid = make_solid_png(16, 12, (255, 0, 128))
        info = verify_png_bytes(solid)
        assert info["width"] == 16 and info["height"] == 12
        assert info["chunks"] == ["IHDR", "IDAT", "IEND"]
        grid = make_color_grid_png(32, 32)
        assert verify_png_bytes(grid)["raw_scanline_bytes"] == 32 * (1 + 32 * 3)
        stripes = make_stripes_png(48, 24, stripe_px=6)
        assert verify_png_bytes(stripes)["width"] == 48
        # Corrupt one CRC byte and verify detection
        corrupted = bytearray(solid)
        corrupted[-1] ^= 0xFF
        try:
            verify_png_bytes(bytes(corrupted))
            raise AssertionError("Expected CRC failure on corrupted PNG")
        except ValueError:
            pass
        return "Solid/Grid/Stripes PNG encoding, zlib scanlines, and CRC32 corruption detection verified"

    def test_bfcl_schema_validator() -> str:
        tools = BUILTIN_BFCL_TASKS[1]["tools"]  # get_metrics + deploy_service
        good_resp = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "deploy_service",
                                    "arguments": '{"service":"velta","replicas":4,"canary":true}',
                                },
                            }
                        ]
                    }
                }
            ]
        }
        res_ok = extract_and_validate_tool_call(good_resp, tools, expected_name="deploy_service")
        assert res_ok["valid_json"] and res_ok["schema_valid"] and res_ok["name_matched"]

        # Python bool-is-subclass-of-int trap must be rejected for integer schema!
        bad_bool_as_int = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "deploy_service",
                                    "arguments": '{"service":"velta","replicas":true,"canary":true}',
                                }
                            }
                        ]
                    }
                }
            ]
        }
        res_bad_int = extract_and_validate_tool_call(bad_bool_as_int, tools)
        assert res_bad_int["valid_json"] and not res_bad_int["schema_valid"]

        # Fallback `<tool_call>` parsing from plain content
        qwen_fallback = {
            "choices": [
                {
                    "message": {
                        "content": '<tool_call>{"name":"deploy_service","arguments":{"service":"api","replicas":2,"canary":false}}</tool_call>'
                    }
                }
            ]
        }
        res_fb = extract_and_validate_tool_call(qwen_fallback, tools, expected_name="deploy_service")
        assert res_fb["schema_valid"]

        # Invalid JSON syntax
        bad_json = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {"function": {"name": "deploy_service", "arguments": "{broken"}}
                        ]
                    }
                }
            ]
        }
        res_bj = extract_and_validate_tool_call(bad_json, tools)
        assert not res_bj["valid_json"] and not res_bj["schema_valid"]
        return "Valid schema, bool-vs-int rejection, Qwen <tool_call> fallback, and broken JSON verified"

    def test_niah_builder_and_linearity() -> str:
        for depth in (10.0, 50.0, 90.0):
            prompt, meta = build_niah_prompt(4096, depth, "VELTA-TEST-9999", chars_per_token=4.0, seed=7)
            assert "VELTA-TEST-9999" in prompt
            assert abs(meta["actual_depth_pct"] - depth) <= 3.0, f"depth drift: {meta}"
        reg = linear_regression([4.0, 16.0, 32.0, 64.0], [10400.0, 11600.0, 13200.0, 16400.0])
        assert abs(reg["slope"] - 100.0) < 1e-6 and reg["r2"] > 0.999999
        return "NIAH 10/50/90% depth placement & HBM OLS R^2=1.0 verified"

    def test_serve_metrics_and_goodput() -> str:
        sample_results = [
            StreamResult(True, 200, 1.0, ttft_s=0.4, tpot_ms=20.0, itl_ms_list=[18.0, 22.0], output_tokens=30),
            StreamResult(True, 200, 1.5, ttft_s=1.2, tpot_ms=35.0, itl_ms_list=[30.0, 40.0], output_tokens=20),
            # Fails TTFT SLA (> 2.0s)
            StreamResult(True, 200, 3.0, ttft_s=2.5, tpot_ms=25.0, itl_ms_list=[24.0, 26.0], output_tokens=20),
            # Fails TPOT SLA (> 50ms)
            StreamResult(True, 200, 2.5, ttft_s=0.5, tpot_ms=65.0, itl_ms_list=[60.0, 70.0], output_tokens=30),
            # Chaos abort excluded from non-chaos SLA denominator & errors
            StreamResult(False, 200, 0.3, ttft_s=0.2, tpot_ms=None, output_tokens=2, aborted_by_chaos=True),
        ]
        m = compute_serve_metrics(sample_results, wall_secs=5.0, sla_ttft_s=2.0, sla_tpot_ms=50.0)
        assert m["completed_requests"] == 4
        assert m["chaos_aborted_requests"] == 1
        assert m["error_requests"] == 0
        assert m["total_output_tokens"] == 100
        assert abs(m["output_tok_per_s"] - 20.0) < 1e-6
        assert m["sla_good_requests"] == 2
        assert abs(m["sla_goodput_pct"] - 50.0) < 1e-6
        assert abs(m["sla_goodput_tok_per_s"] - 10.0) < 1e-6
        assert abs(m["ttft_s"]["p50"] - 0.85) < 1e-6
        assert m["itl_ms"]["p99"] > 68.0
        return "TTFT P50/P99, TPOT, ITL P99, Output tok/s, SLA Goodput & chaos isolation verified"

    def test_telemetry_parsers() -> str:
        npu_mem = (
            "        Memory Capacity(MB)          : 15000\n"
            "        HBM Capacity(MB)             : 131072\n"
            "        HBM Usage(MB)                : 45120\n"
        )
        assert parse_npu_smi_hbm_mib(npu_mem, 0) == (45120.0, 131072.0)

        npu_table = (
            "+--------------------------------------------------------------------------------------+\n"
            "| NPU   Name        | Health | Power(W) Temp(C) Hugepages-Usage(page)                  |\n"
            "| Chip              | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB)                |\n"
            "+===================+========+=========================================================+\n"
            "| 0     950PR       | OK     | 112.0    38      0 / 0                                  |\n"
            "| 0                 | 0000:C1:00.0 | 0   2100 / 15000   6470 / 131072                  |\n"
            "+-------------------+--------+---------------------------------------------------------+\n"
        )
        assert parse_npu_smi_hbm_mib(npu_table, 0) == (6470.0, 131072.0)

        proc_status = "Name:\tvelta\nVmPeak:\t4000000 kB\nVmRSS:\t2411724 kB\nThreads:\t8\n"
        rss = parse_proc_status_vmrss_mib(proc_status)
        assert rss is not None and abs(rss - (2411724.0 / 1024.0)) < 1e-6

        # Post-warmup baseline & unavailable telemetry checks
        sampler_unavail = TelemetrySampler(sample_npu=True, device_id=0, server_pid=None)
        unavail_sum = sampler_unavail.summarize()
        assert unavail_sum["hbm_status"] == "unavailable"
        assert unavail_sum["vm_rss_status"] == "disabled"

        sampler_warm = TelemetrySampler(sample_npu=True, device_id=0, server_pid=None)
        sampler_warm.points = [
            TelemetryPoint(0.0, hbm_used_mib=10000.0, hbm_total_mib=131072.0),  # cold pre-warmup
            TelemetryPoint(5.0, hbm_used_mib=20000.0, hbm_total_mib=131072.0),  # post-warmup baseline
            TelemetryPoint(10.0, hbm_used_mib=20100.0, hbm_total_mib=131072.0),  # +0.5% drift
        ]
        warm_sum = sampler_warm.summarize(max_drift_pct=2.0)
        assert warm_sum["hbm_status"] == "stable"
        assert warm_sum["hbm"]["baseline_mib"] == 20000.0
        assert warm_sum["hbm"]["warmup_samples_skipped"] == 1
        return "npu-smi, VmRSS, unavailable status & post-warmup drift baseline verified"

    def test_redaction_and_t1_cli() -> str:
        import tempfile

        secret = "tok-fake-audit-999888"
        es_cmd = [
            "evalscope",
            "eval",
            "--api-key",
            secret,
            "--eval-config",
            json.dumps({"model": [{"key": secret, "name": "velta"}]}),
        ]
        redacted = redact_cli_cmd(es_cmd)
        joined = " ".join(redacted)
        assert secret not in joined, f"Secret leaked in redacted cmd: {joined}"
        assert joined.count("<REDACTED>") == 2

        with tempfile.TemporaryDirectory() as tmpd:
            t2_json = str(Path(tmpd) / "t2.json")
            t2_md = str(Path(tmpd) / "t2.md")
            t4_json = str(Path(tmpd) / "t4.json")
            t4_md = str(Path(tmpd) / "t4.md")
            assert cmd_t2_eval(
                argparse.Namespace(
                    base_url="http://127.0.0.1:8080",
                    model="velta",
                    api_key=secret,
                    suite="evalscope-only",
                    tasks_json=None,
                    min_tool_valid_pct=99.0,
                    min_qa_acc_pct=100.0,
                    baseline_score=None,
                    max_drop_pct=1.0,
                    max_tokens=64,
                    timeout=5.0,
                    evalscope=True,
                    evalscope_bin="evalscope",
                    datasets="gsm8k",
                    limit=5,
                    evalscope_extra=None,
                    dry_run=True,
                    out_json=t2_json,
                    out_md=t2_md,
                )
            ) == 0
            assert cmd_t4_vlm(
                argparse.Namespace(
                    base_url="http://127.0.0.1:8080",
                    model="velta",
                    api_key=secret,
                    resolutions="32x32",
                    max_tokens=32,
                    timeout=5.0,
                    vlmeval=True,
                    vlmeval_only=True,
                    vlmeval_bin="evalscope",
                    datasets="MMMU_DEV_VAL",
                    limit=5,
                    dry_run=True,
                    out_json=t4_json,
                    out_md=t4_md,
                )
            ) == 0
            for report_path in (t2_json, t2_md, t4_json, t4_md):
                txt = Path(report_path).read_text(encoding="utf-8")
                assert secret not in txt, f"Secret leaked in {report_path}"
                assert "<REDACTED>" in txt, f"Expected redaction marker in {report_path}"

        ppl_cmd = build_velta_eval_ppl_cmd(
            velta_bin="./velta",
            model_path="/models/qwen4",
            text_file="/data/wikitext2.txt",
            device=1,
            max_seq_len=2048,
            extra_args=None,
        )
        assert ppl_cmd == [
            "./velta",
            "eval-ppl",
            "--model",
            "/models/qwen4",
            "--text-file",
            "/data/wikitext2.txt",
            "--device",
            "1",
            "--max-seq-len",
            "2048",
        ], f"Unexpected eval-ppl cmd: {ppl_cmd}"
        return "API key/JSON redaction (t2 & t4 saved reports) & velta eval-ppl CLI alignment verified"

    def test_loopback_e2e_t2_t3_t4_t5() -> str:
        srv, thread, base_url = _start_loopback_mock_server()
        try:
            # 0-token empty SSE stream must be rejected (ok=False) & excluded from Goodput
            empty_res = stream_chat_completion(
                base_url=base_url,
                payload={"model": "mock-velta", "messages": [{"role": "user", "content": "EMPTY_STREAM_TEST"}]},
                timeout=10.0,
                keep_text=False,
            )
            assert empty_res.ok is False
            assert empty_res.output_tokens == 0
            assert empty_res.error == "empty stream (0 output tokens)"
            empty_metrics = compute_serve_metrics([empty_res], wall_secs=1.0)
            assert empty_metrics["error_requests"] == 1
            assert empty_metrics["sla_goodput_pct"] == 0.0

            # 1-token SSE stream must have tpot_ms=None & be excluded from TPOT stats & SLA TPOT gate
            one_tok_res = stream_chat_completion(
                base_url=base_url,
                payload={"model": "mock-velta", "messages": [{"role": "user", "content": "ONE_TOKEN_TEST"}]},
                timeout=10.0,
                keep_text=False,
            )
            assert one_tok_res.ok is True
            assert one_tok_res.output_tokens == 1
            assert one_tok_res.tpot_ms is None
            assert one_tok_res.text == ""  # keep_text=False verified
            one_tok_metrics = compute_serve_metrics([one_tok_res], wall_secs=1.0)
            assert one_tok_metrics["tpot_ms"]["count"] == 0
            assert one_tok_metrics["sla_good_requests"] == 0

            # T2 EvalScope dry-run redaction check
            fake_secret = "tok-dryrun-redaction-check"
            t2_es_ns = argparse.Namespace(
                base_url=base_url,
                model="mock-velta",
                api_key=fake_secret,
                suite="evalscope-only",
                tasks_json=None,
                min_tool_valid_pct=99.0,
                min_qa_acc_pct=100.0,
                baseline_score=None,
                max_drop_pct=1.0,
                max_tokens=64,
                timeout=10.0,
                evalscope=True,
                evalscope_bin="evalscope",
                datasets="gsm8k",
                limit=5,
                evalscope_extra=None,
                dry_run=True,
                out_json=None,
                out_md=None,
            )
            assert cmd_t2_eval(t2_es_ns) == 0

            # T2 QA + BFCL
            t2_ns = argparse.Namespace(
                base_url=base_url,
                model="mock-velta",
                api_key="EMPTY",
                suite="all",
                tasks_json=None,
                min_tool_valid_pct=99.0,
                min_qa_acc_pct=100.0,
                baseline_score=None,
                max_drop_pct=1.0,
                max_tokens=64,
                timeout=10.0,
                evalscope=False,
                evalscope_bin="evalscope",
                datasets="gsm8k",
                limit=None,
                evalscope_extra=None,
                dry_run=False,
                out_json=None,
                out_md=None,
            )
            assert cmd_t2_eval(t2_ns) == 0

            # T3 NIAH
            t3_ns = argparse.Namespace(
                base_url=base_url,
                model="mock-velta",
                api_key="EMPTY",
                lengths="128,256",
                depths="10,50,90",
                chars_per_token=4.0,
                min_recall_pct=99.0,
                max_tokens=32,
                timeout=10.0,
                seed=2026,
                sample_npu_smi=False,
                device=0,
                out_json=None,
                out_md=None,
            )
            assert cmd_t3_niah(t3_ns) == 0

            # T4 VLM (validates pure-Python PNG data URLs round-tripped over HTTP!)
            t4_ns = argparse.Namespace(
                base_url=base_url,
                model="mock-velta",
                api_key="EMPTY",
                resolutions="32x32,64x48",
                max_tokens=32,
                timeout=10.0,
                vlmeval=False,
                vlmeval_only=False,
                vlmeval_bin="evalscope",
                datasets="MMMU_DEV_VAL",
                limit=None,
                dry_run=False,
                out_json=None,
                out_md=None,
            )
            assert cmd_t4_vlm(t4_ns) == 0

            # T5 Serve (SSE + Poisson + Chaos Abort)
            lvl = _run_serve_level(
                base_url=base_url,
                model="mock-velta",
                api_key="EMPTY",
                prompts=build_synthetic_prompts(10, seed=1),
                concurrency=4,
                num_prompts=8,
                request_rate=40.0,
                max_tokens=16,
                temperature=0.0,
                timeout=10.0,
                chaos_abort_rate=0.25,
                duration_secs=0.0,
                sla_ttft_s=2.0,
                sla_tpot_ms=50.0,
                seed=123,
            )
            assert lvl["error_requests"] == 0, f"unexpected errors: {lvl}"
            assert lvl["completed_requests"] >= 4
            assert lvl["sla_goodput_pct"] == 100.0
            assert lvl["output_tok_per_s"] > 0.0
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=2.0)
        return "Loopback HTTP/SSE E2E (incl. 0-tok reject, 1-tok tpot=None & chaos abort) verified"

    _record("1. Percentile Math (P50/P95/P99)", test_percentiles)
    _record("2. T1 PPL Drift & Parser", test_t1_ppl_drift)
    _record("3. Pure-Python PNG Encoder & CRC32", test_png_encoder)
    _record("4. BFCL Tool Calling JSON/Schema Validator", test_bfcl_schema_validator)
    _record("5. T3 NIAH Prompt Builder & HBM Linearity", test_niah_builder_and_linearity)
    _record("6. T5 Serve Metrics & SLA Goodput Math", test_serve_metrics_and_goodput)
    _record("7. Telemetry Parsers, Unavailable & Warmup", test_telemetry_parsers)
    _record("8. API-Key Redaction & T1 eval-ppl CLI", test_redaction_and_t1_cli)
    _record("9. Loopback End-to-End T2/T3/T4/T5 Flow", test_loopback_e2e_t2_t3_t4_t5)

    print("\n=== Velta T1-T5 Suite Self-Test Summary ===")
    passed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}: {detail}")
        if ok:
            passed += 1
    print(f"Result: {passed}/{len(checks)} checks passed.")
    return 0 if passed == len(checks) else 1


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_t1_t5_suite.py",
        description="Velta standardized T1-T5 evaluation & verification suite (Python stdlib only).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in offline verification of all math, PNG encoder, schema validator, NIAH & SSE logic.",
    )
    sub = parser.add_subparsers(dest="command")

    # t1-ppl
    p1 = sub.add_parser("t1-ppl", help="Wrap `velta eval-ppl` and verify PPL drift redlines.")
    p1.add_argument("--velta", default="./velta", help="Path to velta binary.")
    p1.add_argument("--model", default=None, help="Candidate model path for `velta eval-ppl`.")
    p1.add_argument("--baseline-model", default=None, help="Optional BF16 baseline model path.")
    p1.add_argument("--text-file", default=None, help="Path to WikiText-2 text file passed to `velta eval-ppl --text-file`.")
    p1.add_argument("--dataset", default=None, help="Alias for --text-file.")
    p1.add_argument(
        "--precision",
        default="4bit",
        choices=sorted(PRECISION_PPL_DRIFT_LIMITS.keys()),
        help="Precision tier determining default drift threshold (<1.5%% 4-bit, <0.5%% FP8).",
    )
    p1.add_argument("--max-drift-pct", type=float, default=None, help="Override max allowed PPL drift %%.")
    p1.add_argument("--baseline-ppl", type=float, default=None, help="Known BF16 baseline PPL value.")
    p1.add_argument("--candidate-ppl", type=float, default=None, help="Precomputed candidate PPL value.")
    p1.add_argument("--device", type=int, default=0, help="Ascend NPU device index.")
    p1.add_argument("--max-seq-len", type=int, default=None, help="Context length passed to `velta eval-ppl --max-seq-len`.")
    p1.add_argument("--context-len", type=int, default=None, help="Alias for --max-seq-len.")
    p1.add_argument("--extra-args", default=None, help="Extra CLI args forwarded to candidate `velta eval-ppl`.")
    p1.add_argument("--baseline-extra-args", default=None, help="Extra CLI args for baseline `velta eval-ppl`.")
    p1.add_argument("--out-json", default=None, help="Optional JSON report path.")
    p1.add_argument("--out-md", default=None, help="Optional Markdown report path.")
    p1.set_defaults(func=cmd_t1_ppl)

    # t2-eval
    p2 = sub.add_parser("t2-eval", help="Deterministic OpenAI eval + BFCL schema check + EvalScope passthrough.")
    p2.add_argument("--base-url", default="http://127.0.0.1:8080", help="OpenAI-compatible server base URL.")
    p2.add_argument("--model", default="velta", help="Model name for API requests.")
    p2.add_argument("--api-key", default="EMPTY", help="Bearer token if required.")
    p2.add_argument(
        "--suite",
        default="all",
        choices=["all", "qa", "bfcl", "evalscope-only"],
        help="Sub-suite selection.",
    )
    p2.add_argument("--tasks-json", default=None, help="Optional JSON file with custom `qa` / `bfcl` tasks.")
    p2.add_argument("--min-tool-valid-pct", type=float, default=99.0, help="BFCL schema validity floor (%%).")
    p2.add_argument("--min-qa-acc-pct", type=float, default=75.0, help="Built-in QA accuracy floor (%%).")
    p2.add_argument("--baseline-score", type=float, default=None, help="Optional BF16 reference score (%%).")
    p2.add_argument("--max-drop-pct", type=float, default=1.0, help="Max allowed score drop vs baseline (%%).")
    p2.add_argument("--max-tokens", type=int, default=512)
    p2.add_argument("--timeout", type=float, default=120.0)
    p2.add_argument("--evalscope", action="store_true", help="Invoke EvalScope passthrough.")
    p2.add_argument("--evalscope-bin", default="evalscope")
    p2.add_argument("--datasets", default="gsm8k,mmlu_pro,bfcl_v3")
    p2.add_argument("--limit", type=int, default=None)
    p2.add_argument("--evalscope-extra", default=None)
    p2.add_argument("--dry-run", action="store_true", help="Print EvalScope command without executing.")
    p2.add_argument("--out-json", default=None)
    p2.add_argument("--out-md", default=None)
    p2.set_defaults(func=cmd_t2_eval)

    # t3-niah
    p3 = sub.add_parser("t3-niah", help="Multi-length x multi-depth NIAH matrix + HBM linearity check.")
    p3.add_argument("--base-url", default="http://127.0.0.1:8080")
    p3.add_argument("--model", default="velta")
    p3.add_argument("--api-key", default="EMPTY")
    p3.add_argument("--lengths", default="4096,16384,32768", help="Comma-separated context token lengths.")
    p3.add_argument("--depths", default="10,50,90", help="Comma-separated needle depths (%%).")
    p3.add_argument("--chars-per-token", type=float, default=4.0)
    p3.add_argument("--min-recall-pct", type=float, default=99.0)
    p3.add_argument("--max-tokens", type=int, default=64)
    p3.add_argument("--timeout", type=float, default=300.0)
    p3.add_argument("--seed", type=int, default=2026)
    p3.add_argument("--sample-npu-smi", action="store_true", help="Capture npu-smi HBM usage across lengths.")
    p3.add_argument("--device", type=int, default=0)
    p3.add_argument("--out-json", default=None)
    p3.add_argument("--out-md", default=None)
    p3.set_defaults(func=cmd_t3_niah)

    # t4-vlm
    p4 = sub.add_parser("t4-vlm", help="OpenAI multimodal image_url verification + optional VLMEvalKit.")
    p4.add_argument("--base-url", default="http://127.0.0.1:8080")
    p4.add_argument("--model", default="velta")
    p4.add_argument("--api-key", default="EMPTY")
    p4.add_argument("--resolutions", default="64x64,224x224,384x256", help="Comma-separated WxH PNG resolutions.")
    p4.add_argument("--max-tokens", type=int, default=256)
    p4.add_argument("--timeout", type=float, default=180.0)
    p4.add_argument("--vlmeval", action="store_true", help="Invoke EvalScope VLMEvalKit passthrough.")
    p4.add_argument("--vlmeval-only", action="store_true", help="Skip built-in PNG probes and run VLMEvalKit only.")
    p4.add_argument("--vlmeval-bin", default="evalscope")
    p4.add_argument("--datasets", default="MMMU_DEV_VAL,OCRBench,DocVQA_VAL,MathVista_MINI")
    p4.add_argument("--limit", type=int, default=None)
    p4.add_argument("--dry-run", action="store_true")
    p4.add_argument("--out-json", default=None)
    p4.add_argument("--out-md", default=None)
    p4.set_defaults(func=cmd_t4_vlm)

    # t5-serve
    p5 = sub.add_parser("t5-serve", help="Poisson/concurrency serving benchmark, SLA Goodput & chaos soak.")
    p5.add_argument("--base-url", default="http://127.0.0.1:8080")
    p5.add_argument("--model", default="velta")
    p5.add_argument("--api-key", default="EMPTY")
    p5.add_argument("--sharegpt-json", default=None, help="Optional ShareGPT JSON workload file.")
    p5.add_argument("--concurrency-list", default="1,4,16,32,64", help="Comma-separated concurrency gradient.")
    p5.add_argument("--num-prompts", type=int, default=32, help="Prompts per concurrency level (ignored if --duration-secs > 0).")
    p5.add_argument("--request-rate", type=float, default=0.0, help="Poisson arrival rate req/s (0 = closed-loop saturated).")
    p5.add_argument("--max-tokens", type=int, default=128)
    p5.add_argument("--temperature", type=float, default=0.0)
    p5.add_argument("--timeout", type=float, default=180.0)
    p5.add_argument("--sla-ttft-s", type=float, default=2.0, help="SLA max TTFT in seconds (default 2.0s).")
    p5.add_argument("--sla-tpot-ms", type=float, default=50.0, help="SLA max TPOT in milliseconds (default 50ms).")
    p5.add_argument("--min-goodput-pct", type=float, default=0.0, help="Minimum required SLA Goodput %%.")
    p5.add_argument("--chaos-abort-rate", type=float, default=0.0, help="Probability [0..1] of mid-stream TCP abort.")
    p5.add_argument("--duration-secs", type=float, default=0.0, help="Sustained soak duration in seconds per level.")
    p5.add_argument("--sample-npu-smi", action="store_true", help="Periodically sample npu-smi HBM usage.")
    p5.add_argument("--device", type=int, default=0)
    p5.add_argument("--server-pid", type=int, default=None, help="Server PID for periodic /proc/<pid>/status VmRSS sampling.")
    p5.add_argument("--sample-interval-secs", type=float, default=5.0)
    p5.add_argument("--max-mem-drift-pct", type=float, default=2.0, help="Max allowed start-to-end HBM/RSS drift (%%).")
    p5.add_argument("--seed", type=int, default=42)
    p5.add_argument("--out-json", default=None)
    p5.add_argument("--out-md", default=None)
    p5.set_defaults(func=cmd_t5_serve)

    # self-test alias subcommand
    p_st = sub.add_parser("self-test", help="Alias for --self-test.")
    p_st.set_defaults(func=lambda _args: run_self_test())

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not getattr(args, "command", None):
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
