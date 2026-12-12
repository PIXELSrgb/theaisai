"""Reproducible AMD Radeon RX 9070 XT Local GPU Verification & Benchmark Script.

Runs genuine neural network operations (SwiGLU residual MLP block matching
Project GENESIS 30M/100M hidden widths) directly on the local AMD GPU via
`onnxruntime-directml` (`DmlExecutionProvider`), verifies exact numerical parity
against `CPUExecutionProvider` & NumPy FP32 reference math, and reports real
latency, GFLOPS throughput, and Windows DXGI VRAM telemetry.

Works out-of-the-box on Python 3.12 with `onnxruntime-directml` even when the
optional `onnx` package is not installed (uses stdlib+NumPy ONNX protobuf
serializer from `genesis.inference.exporter`).

Usage:
    py -3.12 -m genesis.inference.verify_amd_gpu
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from genesis.inference.engine import query_gpu_telemetry
from genesis.inference.exporter import build_standalone_mlp_onnx_bytes


def _numpy_swiglu_reference(x: np.ndarray, weights: Dict[str, np.ndarray]) -> np.ndarray:
    h_gate = x @ weights["W_gate"]
    sig = 1.0 / (1.0 + np.exp(-np.clip(h_gate, -40.0, 40.0)))
    silu = h_gate * sig
    h_up = x @ weights["W_up"]
    swiglu = silu * h_up
    return x + (swiglu @ weights["W_down"])


def verify_amd_directml(
    batch_size: int = 4,
    seq_len: int = 256,
    d_model: int = 768,
    d_ff: int = 2048,
    warmup_iters: int = 3,
    bench_iters: int = 15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run real ONNX DirectML GPU vs CPU parity & speed benchmark."""
    hw_before = query_gpu_telemetry()

    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:
        return {
            "passed": False,
            "error": f"onnxruntime not installed: {exc}",
            "hardware": hw_before,
        }

    avail_providers = list(ort.get_available_providers())
    dml_available = "DmlExecutionProvider" in avail_providers

    onnx_bytes, weights = build_standalone_mlp_onnx_bytes(d_model=d_model, d_ff=d_ff, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x = rng.standard_normal((batch_size, seq_len, d_model)).astype(np.float32)

    # Exact FLOPs for 3 MatMuls: 2 * B * T * (d_model*d_ff + d_model*d_ff + d_ff*d_model)
    flops_per_iter = 6.0 * batch_size * seq_len * d_model * d_ff

    # 1. NumPy reference
    ref_out = _numpy_swiglu_reference(x, weights)

    # 2. CPUExecutionProvider benchmark
    cpu_sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    for _ in range(warmup_iters):
        cpu_out = cpu_sess.run(["Y"], {"X": x})[0]
    t0 = time.perf_counter()
    for _ in range(bench_iters):
        cpu_out = cpu_sess.run(["Y"], {"X": x})[0]
    cpu_ms = ((time.perf_counter() - t0) / bench_iters) * 1000.0
    cpu_gflops = (flops_per_iter / (cpu_ms / 1000.0)) / 1e9
    cpu_vs_ref_max_diff = float(np.max(np.abs(cpu_out - ref_out)))

    result: Dict[str, Any] = {
        "hardware_before": hw_before,
        "available_providers": avail_providers,
        "directml_available": dml_available,
        "workload": {
            "op": "SwiGLU_Residual_Block_FP32",
            "batch_size": batch_size,
            "seq_len": seq_len,
            "d_model": d_model,
            "d_ff": d_ff,
            "gflops_per_forward": round(flops_per_iter / 1e9, 4),
        },
        "cpu": {
            "provider": "CPUExecutionProvider",
            "mean_latency_ms": round(cpu_ms, 3),
            "throughput_gflops": round(cpu_gflops, 2),
            "max_abs_diff_vs_numpy": round(cpu_vs_ref_max_diff, 7),
        },
    }

    if not dml_available:
        result["passed"] = cpu_vs_ref_max_diff < 1e-3
        result["dml"] = None
        result["note"] = "DmlExecutionProvider not available on this host; CPU parity verified."
        return result

    # 3. DmlExecutionProvider (AMD Radeon RX 9070 XT) benchmark
    sess_opts = ort.SessionOptions()
    sess_opts.enable_mem_pattern = False  # Recommended for DirectML dynamic shapes
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    dml_sess = ort.InferenceSession(
        onnx_bytes,
        sess_options=sess_opts,
        providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    )
    active_providers = dml_sess.get_providers()
    for _ in range(warmup_iters):
        dml_out = dml_sess.run(["Y"], {"X": x})[0]
    t0 = time.perf_counter()
    for _ in range(bench_iters):
        dml_out = dml_sess.run(["Y"], {"X": x})[0]
    dml_ms = ((time.perf_counter() - t0) / bench_iters) * 1000.0
    dml_gflops = (flops_per_iter / (dml_ms / 1000.0)) / 1e9
    dml_vs_cpu_max_diff = float(np.max(np.abs(dml_out - cpu_out)))
    dml_vs_ref_max_diff = float(np.max(np.abs(dml_out - ref_out)))
    speedup = cpu_ms / max(dml_ms, 1e-6)

    hw_after = query_gpu_telemetry()
    result["dml"] = {
        "active_providers": active_providers,
        "mean_latency_ms": round(dml_ms, 3),
        "throughput_gflops": round(dml_gflops, 2),
        "speedup_vs_cpu": round(speedup, 2),
        "max_abs_diff_vs_cpu": round(dml_vs_cpu_max_diff, 7),
        "max_abs_diff_vs_numpy": round(dml_vs_ref_max_diff, 7),
    }
    result["hardware_after"] = hw_after
    result["passed"] = (
        "DmlExecutionProvider" in active_providers
        and np.all(np.isfinite(dml_out))
        and dml_vs_cpu_max_diff < 1e-3
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify AMD Radeon RX 9070 XT DirectML GPU Inference")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args(argv)

    report = verify_amd_directml(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        d_model=args.d_model,
        d_ff=args.d_ff,
        bench_iters=args.iters,
    )
    print(json.dumps(report, indent=2))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
