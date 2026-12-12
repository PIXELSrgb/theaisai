"""Project GENESIS Local Offline AI Chat Application Server (SSE Streaming).

Strictly offline — uses ONLY genuine local GENESIS / BaselineTransformer weights
via `GenesisInferenceEngine` (AMD Radeon RX 9070 XT DirectML primary target +
PyTorch CPU fallback).

Usage:
    py -3.12 -m app.server --port 8502
"""

from __future__ import annotations

import argparse
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Type
from urllib.parse import urlparse

from app.storage import LocalAppStorage
from dashboard.data_loader import DashboardDataLoader
from genesis.inference.engine import (
    GenerationConfig,
    GenesisInferenceEngine,
    query_gpu_telemetry,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _format_chat_prompt(messages: list[Dict[str, Any]], system_prompt: str = "") -> str:
    parts: list[str] = []
    if system_prompt.strip():
        parts.append(system_prompt.strip())
    for m in messages[-12:]:
        role = m.get("role", "user")
        content = str(m.get("content", ""))
        if role == "user":
            parts.append(f"<|user|>{content}")
        else:
            parts.append(f"<|assistant|>{content}")
    parts.append("<|assistant|>")
    return "\n".join(parts)


def make_app_handler(
    workspace_root: Path,
    app_data_dir: Path | None = None,
) -> Type[BaseHTTPRequestHandler]:
    storage = LocalAppStorage(workspace_root, app_data_dir=app_data_dir)
    engine = GenesisInferenceEngine()
    dash_loader = DashboardDataLoader(workspace_root)
    gen_lock = threading.Lock()

    class LocalAppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
            pass

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, indent=2, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            if not path.is_file():
                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                return
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            route = urlparse(self.path).path.rstrip("/") or "/"
            if route == "/" or route == "/index.html":
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                return
            if route == "/api/health":
                self._send_json({"ok": True, "service": "genesis_local_ai_app", "offline_only": True})
                return
            if route == "/api/models":
                self._send_json(
                    {
                        "active": engine.status(),
                        "discovered": storage.discover_models(),
                    }
                )
                return
            if route == "/api/telemetry":
                self._send_json(
                    {
                        "engine": engine.status(),
                        "hardware": query_gpu_telemetry(),
                    }
                )
                return
            if route == "/api/conversations":
                self._send_json({"conversations": storage.list_conversations()})
                return
            if route.startswith("/api/conversations/"):
                conv_id = route.split("/")[-1]
                conv = storage.get_conversation(conv_id)
                if conv is None:
                    self._send_json({"error": "Conversation not found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(conv)
                return
            if route == "/api/benchmarks":
                led = dash_loader.load_ledger()
                self._send_json(
                    {
                        "entries": led["entries"][-20:],
                        "leaderboard": dash_loader.build_leaderboard(led["entries"]),
                    }
                )
                return

            self._send_json({"error": f"Unknown endpoint: {route}"}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            route = urlparse(self.path).path.rstrip("/")
            if route.startswith("/api/conversations/"):
                conv_id = route.split("/")[-1]
                deleted = storage.delete_conversation(conv_id)
                self._send_json({"deleted": deleted, "id": conv_id})
                return
            self._send_json({"error": f"Unknown endpoint: {route}"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            route = urlparse(self.path).path.rstrip("/")

            if route == "/api/conversations":
                body = self._read_json()
                conv = storage.create_conversation(title=str(body.get("title", "New Chat")))
                self._send_json(conv, status=HTTPStatus.CREATED)
                return

            if route == "/api/models/import":
                try:
                    body = self._read_json()
                    res = storage.import_bundle_from_path(
                        source_path=body["source_path"],
                        tokenizer_path=body.get("tokenizer_path"),
                        bundle_name=body.get("name"),
                    )
                    self._send_json(res, status=HTTPStatus.CREATED)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if route == "/api/models/load":
                try:
                    body = self._read_json()
                    with gen_lock:
                        st = engine.load_bundle(
                            model_or_dir=body["path"],
                            tokenizer_path=body.get("tokenizer_path"),
                            prefer_onnx=bool(body.get("prefer_onnx", True)),
                            prefer_directml=bool(body.get("prefer_directml", True)),
                        )
                    self._send_json(st)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return

            if route == "/api/chat/stream":
                if not engine.is_loaded:
                    self._send_json(
                        {"error": "No local model checkpoint is loaded. Import or select a model first."},
                        status=HTTPStatus.BAD_REQUEST,
                    )
                    return

                body = self._read_json()
                conv_id = str(body.get("conversation_id") or "")
                user_msg = str(body.get("message", "")).strip()
                system_prompt = str(body.get("system_prompt", ""))
                if not user_msg:
                    self._send_json({"error": "Message cannot be empty."}, status=HTTPStatus.BAD_REQUEST)
                    return

                if not conv_id:
                    conv_id = storage.create_conversation(title=user_msg[:40])["id"]
                conv = storage.append_message(conv_id, role="user", content=user_msg)
                prompt = _format_chat_prompt(conv["messages"], system_prompt=system_prompt)

                gen_cfg = GenerationConfig(
                    max_new_tokens=int(body.get("max_new_tokens", 96)),
                    temperature=float(body.get("temperature", 0.7)),
                    top_k=int(body.get("top_k", 40)),
                    top_p=float(body.get("top_p", 0.95)),
                    repetition_penalty=float(body.get("repetition_penalty", 1.1)),
                    stop_sequences=["<|user|>", "<|eos|>"],
                )

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                final_text = ""
                final_meta: Dict[str, Any] = {}
                try:
                    with gen_lock:
                        for chunk in engine.generate_stream(prompt, gen_cfg=gen_cfg):
                            final_text = chunk.full_text
                            final_meta = {
                                "tokens_per_sec": chunk.tokens_per_sec,
                                "elapsed_sec": chunk.elapsed_sec,
                                "steps": chunk.step,
                                "backend": engine.backend,
                                "provider": engine.active_provider,
                            }
                            payload = {
                                "conversation_id": conv_id,
                                **chunk.to_dict(),
                                "backend": engine.backend,
                            }
                            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    storage.append_message(conv_id, role="assistant", content=final_text, meta=final_meta)
                except Exception as exc:
                    err_payload = {"error": str(exc), "finished": True}
                    try:
                        self.wfile.write(f"data: {json.dumps(err_payload)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except OSError:
                        pass
                return

            self._send_json({"error": f"Unknown endpoint: {route}"}, status=HTTPStatus.NOT_FOUND)

    return LocalAppHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8502,
    workspace_root: str | Path | None = None,
    app_data_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    root = Path(workspace_root).resolve() if workspace_root else Path(__file__).resolve().parent.parent
    handler_cls = make_app_handler(root, app_data_dir=Path(app_data_dir) if app_data_dir else None)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project GENESIS Local Offline AI Application")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--workspace", type=str, default=None)
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, workspace_root=args.workspace)
    actual_port = server.server_address[1]
    print(f"Project GENESIS Local Offline AI App running at http://{args.host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down local AI app server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
