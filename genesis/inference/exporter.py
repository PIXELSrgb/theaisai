"""ONNX & Colab/Local bundle exporter for Project GENESIS models.

Supports:
1. Exporting any trained `GenesisModel` or `BaselineTransformer` checkpoint (`.pt`)
   to autoregressive-friendly `.onnx` (fp32 or fp16, plus optional dynamic INT8
   quantization when `onnxruntime.quantization` is available) for AMD Radeon
   RX 9070 XT execution via `onnxruntime-directml` (`DmlExecutionProvider`).
2. Packaging complete portable inference bundles (`model_checkpoint.pt`,
   `tokenizer.json`, `metadata.json`, optional `model.onnx`, and `.zip`).
3. Pure-Python/NumPy raw ONNX protobuf builder (`build_standalone_dml_probe_onnx`)
   so AMD RX 9070 XT `DmlExecutionProvider` verification works even when the
   optional `onnx` Python package is not installed locally.
"""

from __future__ import annotations

import json
import shutil
import struct
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from genesis.config import ModelConfig
from genesis.models import build_model, count_parameters


class ONNXAutoregressiveWrapper(nn.Module):
    """Wraps any GENESIS/Baseline model to return raw `logits` for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids, use_cache=False, return_aux=False)
        return out[0] if isinstance(out, tuple) else out


def _convert_onnx_fp16(in_path: Path, out_path: Path) -> Tuple[bool, str]:
    """Convert an fp32 ONNX file to fp16 when `onnx` / `onnxconverter_common` is available."""
    try:
        import onnx  # type: ignore
        from onnxconverter_common import float16  # type: ignore

        model = onnx.load(str(in_path))
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=True)
        onnx.save(model_fp16, str(out_path))
        return True, "converted_fp16"
    except Exception as exc:
        return False, f"fp16_conversion_skipped:{type(exc).__name__}"


def _quantize_onnx_dynamic_int8(in_path: Path, out_path: Path) -> Tuple[bool, str]:
    """Apply dynamic INT8 quantization if `onnxruntime.quantization` is installed."""
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

        quantize_dynamic(
            model_input=str(in_path),
            model_output=str(out_path),
            weight_type=QuantType.QInt8,
        )
        return True, "quantized_int8"
    except Exception as exc:
        return False, f"int8_quantization_skipped:{type(exc).__name__}"


def export_checkpoint_to_onnx(
    checkpoint_path: str | Path,
    output_onnx_path: str | Path,
    precision: str = "fp32",
    quantize_int8: bool = False,
    opset_version: int = 17,
    dummy_seq_len: int = 16,
) -> Dict[str, Any]:
    """Export a genuine trained `.pt` checkpoint to `.onnx` for DirectML/CPU inference.

    Returns a status dictionary; never crashes the caller if optional `onnx` /
    `onnxscript` packages are absent locally (reports `exported=False` cleanly).
    """
    ckpt_p = Path(checkpoint_path)
    out_p = Path(output_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model_cfg_dict = ckpt.get("model_config")
    if not isinstance(model_cfg_dict, dict):
        raise ValueError(f"Checkpoint {ckpt_p} missing `model_config` dict.")

    model_cfg = ModelConfig.from_dict(model_cfg_dict)
    model = build_model(model_cfg)
    state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt.get("model")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint {ckpt_p} missing `model_state_dict`.")
    model.load_state_dict(state_dict)
    model.eval()

    if precision == "fp16":
        # Keep fp32 during CPU trace if fp16 CPU kernels fail, then convert or trace directly
        pass

    wrapper = ONNXAutoregressiveWrapper(model)
    seq_len = max(2, min(int(dummy_seq_len), int(model_cfg.max_seq_len)))
    dummy_ids = torch.ones((1, seq_len), dtype=torch.long)

    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch", 1: "seq_len"},
        },
        "opset_version": int(opset_version),
        "do_constant_folding": True,
    }

    try:
        try:
            torch.onnx.export(wrapper, (dummy_ids,), str(out_p), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_ids,), str(out_p), **export_kwargs)
    except Exception as exc:
        return {
            "exported": False,
            "onnx_path": None,
            "precision": precision,
            "status": f"onnx_unavailable:{type(exc).__name__}:{exc}",
        }

    notes = ["exported_fp32"]
    final_path = out_p
    if precision == "fp16":
        fp16_path = out_p.with_name(out_p.stem + "_fp16.onnx")
        ok_fp16, msg_fp16 = _convert_onnx_fp16(out_p, fp16_path)
        notes.append(msg_fp16)
        if ok_fp16:
            final_path = fp16_path

    if quantize_int8:
        q_path = out_p.with_name(out_p.stem + "_int8.onnx")
        ok_q, msg_q = _quantize_onnx_dynamic_int8(final_path, q_path)
        notes.append(msg_q)
        if ok_q:
            final_path = q_path

    return {
        "exported": True,
        "onnx_path": str(final_path),
        "precision": precision,
        "param_count": int(count_parameters(model)["total"]),
        "status": ";".join(notes),
    }


def package_inference_bundle(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    export_onnx: bool = True,
    precision: str = "fp32",
    quantize_int8: bool = False,
    make_zip: bool = True,
) -> Dict[str, Any]:
    """Package `.pt` checkpoint + tokenizer + `metadata.json` + optional `.onnx` into a bundle."""
    ckpt_p = Path(checkpoint_path)
    tok_p = Path(tokenizer_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    shutil.copy2(ckpt_p, out_dir / "model_checkpoint.pt")
    shutil.copy2(tok_p, out_dir / "tokenizer.json")

    onnx_info: Dict[str, Any] = {"exported": False, "onnx_path": None, "status": "skipped"}
    if export_onnx:
        onnx_info = export_checkpoint_to_onnx(
            checkpoint_path=ckpt_p,
            output_onnx_path=out_dir / "model.onnx",
            precision=precision,
            quantize_int8=quantize_int8,
        )

    metadata = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "best_dev_val_loss": ckpt.get("best_dev_val_loss"),
        "model_config": ckpt.get("model_config"),
        "train_config": ckpt.get("train_config"),
        "mechanism_config": ckpt.get("mechanism_config"),
        "hardware": ckpt.get("hardware"),
        "onnx": onnx_info,
        "recommended_provider": "DmlExecutionProvider (AMD Radeon RX 9070 XT 16GB)",
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    zip_path: Optional[Path] = None
    if make_zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(out_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(out_dir))

    return {
        "bundle_dir": str(out_dir),
        "zip_path": str(zip_path) if zip_path else None,
        "metadata_path": str(meta_path),
        "onnx": onnx_info,
    }


# ---------------------------------------------------------------------------
# Pure-Python Raw ONNX Protobuf Builder (Zero Dependency on `onnx` package!)
# Used by `verify_amd_gpu.py` so real DirectML GPU ops run out-of-the-box on
# Python 3.12 with `onnxruntime-directml` even without `pip install onnx`.
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_int64(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, text: str) -> bytes:
    return _pb_bytes(field_num, text.encode("utf-8"))


def _onnx_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    parts = []
    for dim in arr_f32.shape:
        parts.append(_pb_int64(1, int(dim)))  # dims
    parts.append(_pb_int64(2, 1))  # data_type = FLOAT (1)
    parts.append(_pb_str(8, name))  # name
    parts.append(_pb_bytes(9, arr_f32.tobytes()))  # raw_data
    return b"".join(parts)


def _onnx_value_info(name: str, shape: Sequence[Optional[int]]) -> bytes:
    # TensorShapeProto: repeated Dimension dim = 1; Dimension { dim_value = 1 | dim_param = 2 }
    dim_msgs = []
    for idx, d in enumerate(shape):
        if d is None:
            dim_msgs.append(_pb_bytes(1, _pb_str(2, f"d{idx}")))
        else:
            dim_msgs.append(_pb_bytes(1, _pb_int64(1, int(d))))
    shape_proto = b"".join(dim_msgs)
    # TypeProto.Tensor: elem_type = 1 (FLOAT=1), shape = 2
    tensor_type = _pb_int64(1, 1) + _pb_bytes(2, shape_proto)
    # TypeProto: tensor_type = 1
    type_proto = _pb_bytes(1, tensor_type)
    # ValueInfoProto: name = 1, type = 2
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _onnx_node(
    op_type: str,
    inputs: Sequence[str],
    outputs: Sequence[str],
    name: str,
) -> bytes:
    parts = [_pb_str(1, i) for i in inputs]
    parts.extend(_pb_str(2, o) for o in outputs)
    parts.append(_pb_str(3, name))
    parts.append(_pb_str(4, op_type))
    return b"".join(parts)


def build_standalone_mlp_onnx_bytes(
    d_model: int = 512,
    d_ff: int = 1408,
    seed: int = 42,
) -> Tuple[bytes, Dict[str, np.ndarray]]:
    """Build a valid ONNX opset-17 2-layer SwiGLU-like MLP block purely in stdlib+NumPy.

    Computes:
      h1 = MatMul(X, W_gate)
      g  = Mul(h1, Sigmoid(h1))       # SiLU activation
      h2 = MatMul(X, W_up)
      m  = Mul(g, h2)                 # SwiGLU gating
      Y  = Add(X, MatMul(m, W_down))  # Residual connection

    Returns `(onnx_bytes, weights_dict)` so callers can verify exact numerical
    parity between AMD DirectML GPU and CPU reference math.
    """
    rng = np.random.default_rng(seed)
    scale = 1.0 / np.sqrt(float(d_model))
    w_gate = (rng.standard_normal((d_model, d_ff)) * scale).astype(np.float32)
    w_up = (rng.standard_normal((d_model, d_ff)) * scale).astype(np.float32)
    w_down = (rng.standard_normal((d_ff, d_model)) * (1.0 / np.sqrt(float(d_ff)))).astype(np.float32)

    nodes = [
        _onnx_node("MatMul", ["X", "W_gate"], ["h_gate"], "mm_gate"),
        _onnx_node("Sigmoid", ["h_gate"], ["sig_gate"], "sigmoid_gate"),
        _onnx_node("Mul", ["h_gate", "sig_gate"], ["silu_gate"], "silu_mul"),
        _onnx_node("MatMul", ["X", "W_up"], ["h_up"], "mm_up"),
        _onnx_node("Mul", ["silu_gate", "h_up"], ["swiglu"], "swiglu_mul"),
        _onnx_node("MatMul", ["swiglu", "W_down"], ["proj"], "mm_down"),
        _onnx_node("Add", ["X", "proj"], ["Y"], "residual_add"),
    ]
    initializers = [
        _onnx_tensor_proto("W_gate", w_gate),
        _onnx_tensor_proto("W_up", w_up),
        _onnx_tensor_proto("W_down", w_down),
    ]
    graph_parts = []
    for n in nodes:
        graph_parts.append(_pb_bytes(1, n))  # node
    graph_parts.append(_pb_str(2, "genesis_dml_swiglu_probe"))  # name
    for init in initializers:
        graph_parts.append(_pb_bytes(5, init))  # initializer
    graph_parts.append(_pb_bytes(11, _onnx_value_info("X", [None, None, d_model])))  # input
    graph_parts.append(_pb_bytes(12, _onnx_value_info("Y", [None, None, d_model])))  # output
    graph_proto = b"".join(graph_parts)

    # OperatorSetIdProto: domain="" (default ai.onnx), version=17
    opset = _pb_int64(2, 17)
    # ModelProto: ir_version=8 (field 1), producer_name (field 2), graph (field 7), opset_import (field 8)
    model_proto = (
        _pb_int64(1, 8)
        + _pb_str(2, "project_genesis_exporter")
        + _pb_bytes(7, graph_proto)
        + _pb_bytes(8, opset)
    )
    return model_proto, {"W_gate": w_gate, "W_up": w_up, "W_down": w_down}
