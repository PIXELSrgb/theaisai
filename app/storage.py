"""Local conversation persistence & checkpoint bundle discovery/import for `app/`."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalAppStorage:
    """Manages local JSON conversation history and imported Colab/local model bundles."""

    def __init__(self, workspace_root: str | Path, app_data_dir: str | Path | None = None) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.data_dir = (
            Path(app_data_dir).resolve()
            if app_data_dir is not None
            else (self.workspace_root / "app_data").resolve()
        )
        self.models_dir = self.data_dir / "models"
        self.conversations_path = self.data_dir / "conversations.json"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    # -- Conversations ------------------------------------------------------

    def _read_conversations(self) -> List[Dict[str, Any]]:
        if not self.conversations_path.is_file():
            return []
        try:
            data = json.loads(self.conversations_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_conversations(self, convs: List[Dict[str, Any]]) -> None:
        self.conversations_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.conversations_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(convs, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.conversations_path)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

    def list_conversations(self) -> List[Dict[str, Any]]:
        convs = self._read_conversations()
        return sorted(convs, key=lambda c: c.get("updated_at", ""), reverse=True)

    def create_conversation(self, title: str = "New Chat") -> Dict[str, Any]:
        convs = self._read_conversations()
        conv = {
            "id": f"conv_{uuid.uuid4().hex[:10]}",
            "title": title,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "messages": [],
        }
        convs.append(conv)
        self._write_conversations(convs)
        return conv

    def get_conversation(self, conv_id: str) -> Optional[Dict[str, Any]]:
        for c in self._read_conversations():
            if c.get("id") == conv_id:
                return c
        return None

    def append_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        convs = self._read_conversations()
        target = None
        for c in convs:
            if c.get("id") == conv_id:
                target = c
                break
        if target is None:
            target = {
                "id": conv_id,
                "title": content[:40].strip() or "New Chat",
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "messages": [],
            }
            convs.append(target)

        if target.get("title") == "New Chat" and role == "user" and content.strip():
            target["title"] = content.strip()[:44]

        msg = {
            "role": role,
            "content": content,
            "timestamp": _utc_now(),
            "meta": dict(meta or {}),
        }
        target.setdefault("messages", []).append(msg)
        target["updated_at"] = _utc_now()
        self._write_conversations(convs)
        return target

    def delete_conversation(self, conv_id: str) -> bool:
        convs = self._read_conversations()
        kept = [c for c in convs if c.get("id") != conv_id]
        if len(kept) == len(convs):
            return False
        self._write_conversations(kept)
        return True

    # -- Model Discovery & Bundle Import ------------------------------------

    def discover_models(self) -> List[Dict[str, Any]]:
        """Discover all loadable local GENESIS model bundles (`.onnx` / `.pt`)."""
        found: List[Dict[str, Any]] = []
        seen_paths: set[str] = set()

        search_roots = [
            self.models_dir,
            self.workspace_root / "exports",
            self.workspace_root / "runs",
        ]

        for root in search_roots:
            if not root.is_dir():
                continue
            for item in sorted(root.rglob("*")):
                if not item.is_dir():
                    continue
                has_onnx = any((item / n).is_file() for n in ("model.onnx", "model_fp16.onnx", "model_int8.onnx"))
                has_pt = any((item / n).is_file() for n in ("model_checkpoint.pt", "checkpoint_best.pt", "checkpoint_latest.pt"))
                has_tok = (item / "tokenizer.json").is_file()
                if (has_onnx or has_pt) and has_tok:
                    key = str(item.resolve())
                    if key in seen_paths:
                        continue
                    seen_paths.add(key)
                    meta = {}
                    if (item / "metadata.json").is_file():
                        try:
                            meta = json.loads((item / "metadata.json").read_text(encoding="utf-8"))
                        except Exception:
                            pass
                    found.append(
                        {
                            "id": item.name,
                            "name": item.name,
                            "path": key,
                            "has_onnx": has_onnx,
                            "has_pt": has_pt,
                            "tokenizer_path": str((item / "tokenizer.json").resolve()),
                            "arch": (meta.get("model_config") or {}).get("arch", "unknown"),
                            "preset": (meta.get("model_config") or {}).get("preset"),
                            "step": meta.get("step"),
                            "best_dev_val_loss": meta.get("best_dev_val_loss"),
                        }
                    )
        return found

    def import_bundle_from_path(
        self,
        source_path: str | Path,
        tokenizer_path: Optional[str | Path] = None,
        bundle_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Import a `.zip` Colab bundle, bundle directory, or `.pt`/`.onnx` + tokenizer into `app_data/models/`."""
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Import source not found: {src}")

        name = bundle_name or src.stem
        safe_name = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name).strip("_") or "imported_model"
        dest_dir = self.models_dir / safe_name
        if dest_dir.exists():
            dest_dir = self.models_dir / f"{safe_name}_{uuid.uuid4().hex[:6]}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        if src.is_file() and src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src, "r") as zf:
                # Safe extraction preventing Zip Slip path traversal
                for member in zf.infolist():
                    target = (dest_dir / member.filename).resolve()
                    target.relative_to(dest_dir.resolve())
                zf.extractall(dest_dir)
        elif src.is_dir():
            shutil.copytree(src, dest_dir, dirs_exist_ok=True)
        elif src.is_file() and src.suffix.lower() in {".pt", ".onnx"}:
            target_name = "model_checkpoint.pt" if src.suffix.lower() == ".pt" else "model.onnx"
            shutil.copy2(src, dest_dir / target_name)
            if tokenizer_path:
                shutil.copy2(Path(tokenizer_path).expanduser().resolve(), dest_dir / "tokenizer.json")
            elif (src.parent / "tokenizer.json").is_file():
                shutil.copy2(src.parent / "tokenizer.json", dest_dir / "tokenizer.json")
            if (src.parent / "metadata.json").is_file():
                shutil.copy2(src.parent / "metadata.json", dest_dir / "metadata.json")
        else:
            raise ValueError(f"Unsupported import source: {src}")

        if not (dest_dir / "tokenizer.json").is_file():
            # Search nested extracted folder if zip had a top-level folder
            nested_toks = list(dest_dir.rglob("tokenizer.json"))
            if nested_toks:
                nested_root = nested_toks[0].parent
                for child in nested_root.iterdir():
                    shutil.move(str(child), str(dest_dir / child.name))

        return {
            "imported_dir": str(dest_dir),
            "name": dest_dir.name,
            "has_tokenizer": (dest_dir / "tokenizer.json").is_file(),
            "has_onnx": (dest_dir / "model.onnx").is_file(),
            "has_pt": (dest_dir / "model_checkpoint.pt").is_file() or any(dest_dir.glob("*.pt")),
        }
