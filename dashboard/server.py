"""Project GENESIS Research Control Centre HTTP Server (stdlib only, zero build tools).

Usage:
    py -3.12 -m dashboard.server --port 8501
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Type
from urllib.parse import urlparse

from dashboard.data_loader import DashboardDataLoader
from genesis.inference.engine import query_gpu_telemetry

STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_dashboard_handler(workspace_root: Path) -> Type[BaseHTTPRequestHandler]:
    loader = DashboardDataLoader(workspace_root)

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server logs
            pass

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
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/") or "/"

            if route == "/" or route == "/index.html":
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                return
            if route == "/api/health":
                self._send_json({"ok": True, "service": "genesis_research_dashboard"})
                return
            if route == "/api/overview":
                self._send_json(loader.build_overview())
                return
            if route == "/api/ledger":
                self._send_json(loader.load_ledger())
                return
            if route == "/api/leaderboard":
                led = loader.load_ledger()
                self._send_json(loader.build_leaderboard(led["entries"]))
                return
            if route == "/api/memory":
                self._send_json(loader.load_memory())
                return
            if route == "/api/research_db":
                self._send_json(loader.load_research_db())
                return
            if route == "/api/runs":
                self._send_json({"runs": loader.load_run_curves()})
                return
            if route == "/api/audit":
                self._send_json({"events": loader.load_audit_events()})
                return
            if route == "/api/hardware":
                self._send_json(query_gpu_telemetry())
                return

            self._send_json({"error": f"Unknown endpoint: {route}"}, status=HTTPStatus.NOT_FOUND)

    return DashboardHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8501,
    workspace_root: str | Path | None = None,
) -> ThreadingHTTPServer:
    root = Path(workspace_root).resolve() if workspace_root else Path(__file__).resolve().parent.parent
    handler_cls = make_dashboard_handler(root)
    return ThreadingHTTPServer((host, int(port)), handler_cls)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Project GENESIS Research Control Centre Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--workspace", type=str, default=None)
    args = parser.parse_args(argv)

    server = create_server(host=args.host, port=args.port, workspace_root=args.workspace)
    actual_port = server.server_address[1]
    print(f"Project GENESIS Research Control Centre running at http://{args.host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
