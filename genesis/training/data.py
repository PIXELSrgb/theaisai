"""Strict 3-way partitioned data pipeline for Project GENESIS.

Key guarantees:
1. Deterministic 3-way partitioning (`train`, `dev_val`, `locked_eval`) strictly
   enforced by canonicalized document SHA-256 hashing so zero document overlap
   or leakage can occur between splits.
2. Exact hash manifest persistence and verification (`verify_zero_leakage`).
3. Memory-mapped `.bin` uint16/uint32 token shards with 64-byte aligned headers.
4. Deterministic epoch-shuffled `DeterministicTokenLoader` with exact
   `state_dict()` / `load_state_dict()` resumption across Colab disconnects.
5. Built-in learnable synthetic/procedural corpus generator for rapid offline
   CPU smoke tests, plus lazy HuggingFace `datasets` loaders for open datasets
   (TinyStories, FineWeb-Edu, WikiText-103, Cosmopedia, OpenWebText).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - allows non-torch metadata inspection
    torch = None  # type: ignore[assignment]


SplitName = Literal["train", "dev_val", "locked_eval"]
VALID_SPLITS: Tuple[SplitName, ...] = ("train", "dev_val", "locked_eval")

# 64-byte aligned binary shard header:
# magic (8s) = b"GENESIS1", version (I) = 1, dtype_code (I) (1=uint16, 2=uint32),
# num_tokens (Q), vocab_size (I), reserved (36x)
SHARD_MAGIC = b"GENESIS1"
SHARD_VERSION = 1
SHARD_HEADER_STRUCT = struct.Struct("<8sIIQI36x")
SHARD_HEADER_BYTES = SHARD_HEADER_STRUCT.size  # 64 bytes
assert SHARD_HEADER_BYTES == 64

DTYPE_UINT16 = 1
DTYPE_UINT32 = 2

_WHITESPACE_RE = re.compile(r"\s+")


class TokenizerLike(Protocol):
    """Minimal protocol for any tokenizer compatible with the GENESIS data pipeline."""

    def encode(self, text: str) -> List[int]:
        ...


class ByteFallbackTokenizer:
    """Zero-dependency UTF-8 byte tokenizer (vocab=259) for standalone tests."""

    vocab_size: int = 259
    bos_token_id: int = 256
    eos_token_id: int = 257
    pad_token_id: int = 258

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="replace")


def canonicalize_document(text: str) -> str:
    """Normalize text before content hashing to prevent whitespace-variant leakage."""
    return _WHITESPACE_RE.sub(" ", text.strip())


def document_hash(text: str, salt: str = "genesis-v1") -> str:
    """Compute a deterministic SHA-256 hex digest of a canonicalized document."""
    canonical = canonicalize_document(text)
    h = hashlib.sha256()
    h.update(salt.encode("utf-8"))
    h.update(b"\x00")
    h.update(canonical.encode("utf-8"))
    return h.hexdigest()


@dataclass
class SplitRatios:
    """Strict 3-way partition proportions summing to 1.0."""

    train: float = 0.90
    dev_val: float = 0.05
    locked_eval: float = 0.05

    def __post_init__(self) -> None:
        if self.train <= 0.0 or self.dev_val <= 0.0 or self.locked_eval <= 0.0:
            raise ValueError(
                f"All split fractions must be strictly positive, got {self}"
            )
        total = self.train + self.dev_val + self.locked_eval
        if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Split fractions must sum to 1.0, got {total:.8f} ({self})"
            )


def assign_split(
    doc_hash_hex: str,
    ratios: SplitRatios = SplitRatios(),
    buckets: int = 100_000,
) -> SplitName:
    """Deterministically route a document hash to `train`, `dev_val`, or `locked_eval`.

    Because routing depends solely on the canonical document hash, duplicate
    documents always map to the same split and can never cross partition boundaries.
    """
    # Use first 16 hex chars (64 bits) for uniform bucket projection
    val = int(doc_hash_hex[:16], 16) % buckets
    locked_cutoff = int(round(ratios.locked_eval * buckets))
    dev_cutoff = locked_cutoff + int(round(ratios.dev_val * buckets))
    if val < locked_cutoff:
        return "locked_eval"
    if val < dev_cutoff:
        return "dev_val"
    return "train"


def verify_zero_leakage(
    train_hashes: Iterable[str],
    dev_val_hashes: Iterable[str],
    locked_eval_hashes: Iterable[str],
) -> Dict[str, Any]:
    """Verify strict mutual exclusion between train, dev_val, and locked_eval hashes.

    Raises `ValueError` if any overlap is detected.
    """
    s_train = set(train_hashes)
    s_dev = set(dev_val_hashes)
    s_locked = set(locked_eval_hashes)

    ov_train_dev = s_train & s_dev
    ov_train_locked = s_train & s_locked
    ov_dev_locked = s_dev & s_locked

    if ov_train_dev or ov_train_locked or ov_dev_locked:
        raise ValueError(
            "Data leakage detected across partitions! "
            f"train∩dev_val={len(ov_train_dev)}, "
            f"train∩locked_eval={len(ov_train_locked)}, "
            f"dev_val∩locked_eval={len(ov_dev_locked)}"
        )

    return {
        "ok": True,
        "train_docs": len(s_train),
        "dev_val_docs": len(s_dev),
        "locked_eval_docs": len(s_locked),
        "overlaps": 0,
    }


def verify_partition_directory(data_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load and audit a prepared dataset directory for strict 3-way zero leakage."""
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    hashes: Dict[SplitName, List[str]] = {}
    for split in VALID_SPLITS:
        hash_file = root / f"{split}_doc_hashes.txt"
        if not hash_file.exists():
            raise FileNotFoundError(f"Missing hash manifest for {split}: {hash_file}")
        with hash_file.open("r", encoding="utf-8") as f:
            hashes[split] = [line.strip() for line in f if line.strip()]

    report = verify_zero_leakage(
        hashes["train"], hashes["dev_val"], hashes["locked_eval"]
    )
    # Also confirm shard files exist and headers match manifest counts
    shard_totals: Dict[str, int] = {}
    for split in VALID_SPLITS:
        total = 0
        for rel_shard in manifest["splits"][split]["shards"]:
            shard_path = root / rel_shard
            meta = read_shard_header(shard_path)
            total += meta["num_tokens"]
        expected = manifest["splits"][split]["num_tokens"]
        if total != expected:
            raise ValueError(
                f"Token count mismatch for {split}: shards have {total}, manifest has {expected}"
            )
        shard_totals[split] = total

    report["token_counts"] = shard_totals
    report["salt"] = manifest.get("salt")
    return report


def write_token_shard(
    path: Union[str, Path],
    tokens: np.ndarray,
    vocab_size: int,
) -> Dict[str, Any]:
    """Write a memory-mappable binary token shard with a 64-byte aligned header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    dtype = np.uint16 if vocab_size <= 65535 else np.uint32
    dtype_code = DTYPE_UINT16 if dtype == np.uint16 else DTYPE_UINT32
    arr = np.asarray(tokens, dtype=dtype).reshape(-1)
    header = SHARD_HEADER_STRUCT.pack(
        SHARD_MAGIC, SHARD_VERSION, dtype_code, int(arr.size), int(vocab_size)
    )
    with path.open("wb") as f:
        f.write(header)
        arr.tofile(f)

    return {
        "path": str(path),
        "num_tokens": int(arr.size),
        "dtype": str(dtype.__name__),
        "vocab_size": int(vocab_size),
    }


def read_shard_header(path: Union[str, Path]) -> Dict[str, Any]:
    """Read and validate the 64-byte header of a `.bin` token shard."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(SHARD_HEADER_BYTES)
    if len(raw) != SHARD_HEADER_BYTES:
        raise ValueError(f"Truncated shard header in {path}")
    magic, version, dtype_code, num_tokens, vocab_size = SHARD_HEADER_STRUCT.unpack(raw)
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {path}: {magic!r}")
    if version != SHARD_VERSION:
        raise ValueError(f"Unsupported shard version in {path}: {version}")
    if dtype_code == DTYPE_UINT16:
        np_dtype = np.uint16
    elif dtype_code == DTYPE_UINT32:
        np_dtype = np.uint32
    else:
        raise ValueError(f"Unknown dtype code {dtype_code} in {path}")
    return {
        "version": version,
        "dtype": np_dtype,
        "dtype_name": np_dtype.__name__,
        "num_tokens": int(num_tokens),
        "vocab_size": int(vocab_size),
    }


def open_token_shard(path: Union[str, Path]) -> Tuple[np.memmap, Dict[str, Any]]:
    """Memory-map a `.bin` token shard zero-copy in read-only mode."""
    meta = read_shard_header(path)
    mm = np.memmap(
        path,
        dtype=meta["dtype"],
        mode="r",
        offset=SHARD_HEADER_BYTES,
        shape=(meta["num_tokens"],),
    )
    return mm, meta


# ---------------------------------------------------------------------------
# Fast Built-in Synthetic/Procedural Corpus Generator (for offline smoke tests)
# ---------------------------------------------------------------------------

_NAMES = [
    "Ada", "Bram", "Cora", "Dax", "Elena", "Finn", "Gwen", "Hugo",
    "Iris", "Juno", "Kael", "Lina", "Milo", "Nora", "Owen", "Pia",
    "Quinn", "Rhea", "Soren", "Tessa", "Uma", "Vance", "Wren", "Zara",
]
_PLACES = [
    "observatory", "harbor", "library", "greenhouse", "workshop", "courtyard",
    "glacier", "canyon", "lighthouse", "citadel", "meadow", "foundry",
]
_OBJECTS = [
    "compass", "lantern", "notebook", "prism", "astrolabe", "chrono-key",
    "telescope", "blueprint", "magnet", "crystal", "abacus", "satchel",
]
_COLORS = ["amber", "cobalt", "crimson", "emerald", "ivory", "obsidian", "silver", "violet"]
_VERBS = ["discovered", "repaired", "measured", "calibrated", "examined", "mapped", "recorded", "stored"]
_TOPICS = [
    ("gravity", "pulls objects toward massive bodies according to inverse-square distance"),
    ("optics", "describes how prisms refract wavelengths of light at distinct angles"),
    ("thermodynamics", "governs heat transfer, entropy growth, and engine efficiency"),
    ("combinatorics", "counts structured arrangements, permutations, and graph paths"),
    ("acoustics", "explains wave resonance, harmonics, and standing vibrations"),
    ("cartography", "projects curved planetary coordinates onto accurate flat maps"),
    ("astronomy", "tracks orbital periods, eclipses, and stellar spectra across epochs"),
    ("metallurgy", "tunes alloy crystal lattices for strength and thermal stability"),
]


def generate_synthetic_corpus(
    num_docs: int = 1200,
    seed: int = 42,
    paragraphs_per_doc: int = 2,
) -> Iterator[str]:
    """Generate a deterministic, learnable multi-domain synthetic text corpus.

    Produces structured stories, factual Q&A passages, simple arithmetic reasoning
    chains, and algorithmic sequences so small models genuinely learn grammar,
    long-range coreference, and symbolic rules rapidly on CPU/GPU smoke tests.
    """
    rng = random.Random(seed)
    for idx in range(num_docs):
        mode = idx % 4
        parts: List[str] = []
        for p in range(paragraphs_per_doc):
            if mode == 0:
                # Narrative with entity tracking and consistent attributes
                a = rng.choice(_NAMES)
                b = rng.choice([n for n in _NAMES if n != a])
                place = rng.choice(_PLACES)
                obj = rng.choice(_OBJECTS)
                color = rng.choice(_COLORS)
                verb = rng.choice(_VERBS)
                day = rng.randint(1, 30)
                parts.append(
                    f"Log {idx}-{p}: On day {day}, {a} walked to the {place} carrying a {color} {obj}. "
                    f"{a} {verb} the {obj} carefully while {b} noted every measurement in the ledger. "
                    f"When {b} asked what color the {obj} was, {a} answered that it was {color} and belonged to the {place}."
                )
            elif mode == 1:
                # Factual QA comprehension pattern
                topic, fact = rng.choice(_TOPICS)
                person = rng.choice(_NAMES)
                place = rng.choice(_PLACES)
                code = rng.randint(100, 999)
                parts.append(
                    f"Passage {idx}-{p}: Researcher {person} studied {topic} at the {place} (record {code}). "
                    f"In summary, {topic} {fact}. "
                    f"Question: Where did {person} study {topic}? Answer: At the {place}. "
                    f"Question: What is the record number? Answer: {code}."
                )
            elif mode == 2:
                # Arithmetic & step-by-step reasoning
                x = rng.randint(2, 45)
                y = rng.randint(2, 45)
                z = rng.randint(1, 15)
                s = x + y
                final = s - z
                name = rng.choice(_NAMES)
                obj = rng.choice(_OBJECTS)
                parts.append(
                    f"Exercise {idx}-{p}: {name} starts with {x} {obj}s, receives {y} more, and gives away {z}. "
                    f"Step 1: {x} + {y} = {s}. Step 2: {s} - {z} = {final}. "
                    f"Final Answer: {name} has {final} {obj}s."
                )
            else:
                # Algorithmic pattern & key-value recall
                start = rng.randint(1, 20)
                step = rng.randint(2, 7)
                seq = [start + step * k for k in range(6)]
                k1, k2 = rng.sample(_COLORS, 2)
                v1, v2 = rng.sample(_OBJECTS, 2)
                parts.append(
                    f"Pattern {idx}-{p}: Sequence increases by {step}: "
                    f"{seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, {seq[4]}, {seq[5]}. "
                    f"Mapping: {k1} -> {v1}; {k2} -> {v2}. Lookup {k1}: {v1}. Lookup {k2}: {v2}."
                )
        yield "\n".join(parts)


# ---------------------------------------------------------------------------
# Open Dataset Streamers (HuggingFace datasets, lazily imported)
# ---------------------------------------------------------------------------

SUPPORTED_DATASETS: Dict[str, Dict[str, Any]] = {
    "synthetic": {
        "description": "Built-in deterministic multi-domain synthetic corpus (offline).",
        "license": "Project GENESIS internal procedural generator",
    },
    "tinystories": {
        "hf_path": "roneneldan/TinyStories",
        "hf_name": None,
        "hf_split": "train",
        "text_field": "text",
        "streaming": True,
        "license": "CDLA-Sharing-1.0",
    },
    "fineweb_edu": {
        "hf_path": "HuggingFaceFW/fineweb-edu",
        "hf_name": "sample-10BT",
        "hf_split": "train",
        "text_field": "text",
        "streaming": True,
        "license": "ODC-By-1.0",
    },
    "wikitext": {
        "hf_path": "Salesforce/wikitext",
        "hf_name": "wikitext-103-raw-v1",
        "hf_split": "train",
        "text_field": "text",
        "streaming": True,
        "license": "CC-BY-SA-3.0",
    },
    "cosmopedia": {
        "hf_path": "HuggingFaceTB/cosmopedia",
        "hf_name": "stories",
        "hf_split": "train",
        "text_field": "text",
        "streaming": True,
        "license": "Apache-2.0",
    },
    "openwebtext": {
        "hf_path": "Skylion007/openwebtext",
        "hf_name": None,
        "hf_split": "train",
        "text_field": "text",
        "streaming": True,
        "license": "Public domain / CC0",
    },
}


def iter_dataset_documents(
    dataset_name: str,
    max_docs: Optional[int] = None,
    seed: int = 42,
    local_path: Optional[Union[str, Path]] = None,
    min_chars: int = 20,
) -> Iterator[str]:
    """Stream raw text documents from a supported open dataset, local file, or synthetic generator."""
    if dataset_name == "synthetic":
        n = max_docs if max_docs is not None else 2000
        yield from generate_synthetic_corpus(num_docs=n, seed=seed)
        return

    if dataset_name in ("local_txt", "local_jsonl"):
        if local_path is None:
            raise ValueError(f"local_path must be provided for dataset_name={dataset_name!r}")
        p = Path(local_path)
        count = 0
        if dataset_name == "local_jsonl":
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text", "") if isinstance(obj, dict) else str(obj)
                    if len(text) >= min_chars:
                        yield text
                        count += 1
                        if max_docs is not None and count >= max_docs:
                            break
        else:
            # Split local text file on blank lines into documents
            buf: List[str] = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip() == "":
                        if buf:
                            doc = "\n".join(buf)
                            buf = []
                            if len(doc) >= min_chars:
                                yield doc
                                count += 1
                                if max_docs is not None and count >= max_docs:
                                    return
                    else:
                        buf.append(line.rstrip("\n"))
                if buf:
                    doc = "\n".join(buf)
                    if len(doc) >= min_chars:
                        yield doc
        return

    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Unknown dataset_name={dataset_name!r}. Supported: {sorted(SUPPORTED_DATASETS)}"
        )

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            f"Downloading dataset {dataset_name!r} requires the `datasets` package. "
            "Install it with `pip install datasets` or use dataset_name='synthetic'."
        ) from exc

    spec = SUPPORTED_DATASETS[dataset_name]
    ds = load_dataset(
        spec["hf_path"],
        name=spec["hf_name"],
        split=spec["hf_split"],
        streaming=spec["streaming"],
    )
    text_field = spec["text_field"]
    count = 0
    for row in ds:
        text = row.get(text_field, "")
        if not isinstance(text, str) or len(text.strip()) < min_chars:
            continue
        yield text
        count += 1
        if max_docs is not None and count >= max_docs:
            break


# ---------------------------------------------------------------------------
# Sharded 3-Way Partitioned Dataset Builder
# ---------------------------------------------------------------------------

class _SplitShardWriter:
    """Buffers token IDs for a single split and flushes memory-mappable `.bin` shards."""

    def __init__(
        self,
        root: Path,
        split: SplitName,
        vocab_size: int,
        shard_size_tokens: int,
    ) -> None:
        self.root = root
        self.split = split
        self.vocab_size = vocab_size
        self.shard_size_tokens = shard_size_tokens
        self.dtype = np.uint16 if vocab_size <= 65535 else np.uint32
        self._buffer: List[int] = []
        self.shard_relpaths: List[str] = []
        self.total_tokens: int = 0
        self.doc_hashes: List[str] = []

    def add_document(self, doc_hash_hex: str, token_ids: Sequence[int]) -> None:
        self.doc_hashes.append(doc_hash_hex)
        self._buffer.extend(token_ids)
        while len(self._buffer) >= self.shard_size_tokens:
            chunk = self._buffer[: self.shard_size_tokens]
            del self._buffer[: self.shard_size_tokens]
            self._flush_chunk(chunk)

    def _flush_chunk(self, chunk: Sequence[int]) -> None:
        idx = len(self.shard_relpaths)
        rel = f"{self.split}_{idx:05d}.bin"
        out_path = self.root / rel
        arr = np.asarray(chunk, dtype=self.dtype)
        write_token_shard(out_path, arr, vocab_size=self.vocab_size)
        self.shard_relpaths.append(rel)
        self.total_tokens += int(arr.size)

    def finalize(self) -> Dict[str, Any]:
        if self._buffer or not self.shard_relpaths:
            self._flush_chunk(self._buffer)
            self._buffer = []
        hash_path = self.root / f"{self.split}_doc_hashes.txt"
        with hash_path.open("w", encoding="utf-8") as f:
            for h in self.doc_hashes:
                f.write(h + "\n")
        return {
            "shards": self.shard_relpaths,
            "num_tokens": self.total_tokens,
            "num_docs": len(self.doc_hashes),
            "hash_manifest": hash_path.name,
        }


def prepare_partitioned_dataset(
    output_dir: Union[str, Path],
    documents: Optional[Iterable[str]] = None,
    dataset_name: str = "synthetic",
    tokenizer: Optional[TokenizerLike] = None,
    vocab_size: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    ratios: SplitRatios = SplitRatios(),
    salt: str = "genesis-v1",
    shard_size_tokens: int = 10_000_000,
    max_docs: Optional[int] = None,
    max_tokens: Optional[int] = None,
    seed: int = 42,
    local_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Tokenize, deduplicate, and write strictly disjoint 3-way `.bin` token shards.

    Every document is canonicalized and SHA-256 hashed. Exact duplicate hashes
    are skipped so no document appears more than once globally, and routing is
    determined purely by hash so `train`, `dev_val`, and `locked_eval` are
    mathematically guaranteed to have zero overlap.
    """
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    tok: Any = tokenizer if tokenizer is not None else ByteFallbackTokenizer()
    inferred_vocab = vocab_size
    if inferred_vocab is None:
        inferred_vocab = int(getattr(tok, "vocab_size", 32768))
    inferred_eos = eos_token_id
    if inferred_eos is None:
        inferred_eos = getattr(tok, "eos_id", None)
    if inferred_eos is None:
        inferred_eos = getattr(tok, "eos_token_id", None)

    doc_iter = (
        documents
        if documents is not None
        else iter_dataset_documents(
            dataset_name=dataset_name,
            max_docs=max_docs,
            seed=seed,
            local_path=local_path,
        )
    )

    writers: Dict[SplitName, _SplitShardWriter] = {
        split: _SplitShardWriter(root, split, inferred_vocab, shard_size_tokens)
        for split in VALID_SPLITS
    }

    seen_hashes: Set[str] = set()
    duplicates_skipped = 0
    total_tokens_written = 0

    for doc in doc_iter:
        if not doc or not doc.strip():
            continue
        h = document_hash(doc, salt=salt)
        if h in seen_hashes:
            duplicates_skipped += 1
            continue
        seen_hashes.add(h)

        ids = list(tok.encode(doc))
        if not ids:
            continue
        if inferred_eos is not None and (not ids or ids[-1] != inferred_eos):
            ids.append(int(inferred_eos))

        split = assign_split(h, ratios=ratios)
        writers[split].add_document(h, ids)
        total_tokens_written += len(ids)

        if max_tokens is not None and total_tokens_written >= max_tokens:
            break

    split_meta: Dict[str, Any] = {}
    for split in VALID_SPLITS:
        split_meta[split] = writers[split].finalize()

    # Self-audit zero leakage immediately after building
    leakage_check = verify_zero_leakage(
        writers["train"].doc_hashes,
        writers["dev_val"].doc_hashes,
        writers["locked_eval"].doc_hashes,
    )

    manifest = {
        "version": SHARD_VERSION,
        "dataset_name": dataset_name,
        "salt": salt,
        "ratios": asdict(ratios),
        "vocab_size": inferred_vocab,
        "eos_token_id": inferred_eos,
        "dtype": "uint16" if inferred_vocab <= 65535 else "uint32",
        "duplicates_skipped": duplicates_skipped,
        "total_tokens": total_tokens_written,
        "splits": split_meta,
        "leakage_audit": leakage_check,
    }
    manifest_path = root / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


# ---------------------------------------------------------------------------
# Deterministic Resumable Memory-Mapped Token DataLoader
# ---------------------------------------------------------------------------

@dataclass
class TokenBatch:
    """Single batch yielded by `DeterministicTokenLoader`."""

    input_ids: Any  # torch.LongTensor [B, T]
    targets: Any  # torch.LongTensor [B, T]
    sample_indices: np.ndarray  # [B] global sequence index inside the split
    epoch: int
    cursor: int


class DeterministicTokenLoader:
    """Memory-mapped, deterministically shuffled, checkpoint-resumable token loader.

    Guarantees exact batch-for-batch continuation after `load_state_dict(state)`
    across Colab disconnects or process restarts.
    """

    def __init__(
        self,
        data_dir: Union[str, Path],
        split: SplitName,
        seq_len: int,
        batch_size: int,
        seed: int = 1337,
        shuffle: Optional[bool] = None,
        stride: Optional[int] = None,
        device: Optional[Union[str, Any]] = None,
        for_training: bool = False,
        allow_locked_eval: bool = True,
        drop_last: bool = True,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}")
        if split == "locked_eval" and (for_training or not allow_locked_eval):
            raise PermissionError(
                "Access denied: `locked_eval` partition cannot be used for training or "
                "autonomous tuning. Pass allow_locked_eval=True from independent evaluation only."
            )
        if seq_len <= 0 or batch_size <= 0:
            raise ValueError("seq_len and batch_size must be positive integers.")

        self.data_dir = Path(data_dir)
        self.split: SplitName = split
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.shuffle = (split == "train") if shuffle is None else bool(shuffle)
        self.device = device
        self.drop_last = drop_last

        manifest_path = self.data_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Dataset manifest not found at {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        split_info = self.manifest["splits"][split]
        self._shards: List[np.memmap] = []
        self._shard_offsets: List[int] = []
        offset = 0
        for rel in split_info["shards"]:
            mm, _ = open_token_shard(self.data_dir / rel)
            if mm.size > 0:
                self._shards.append(mm)
                self._shard_offsets.append(offset)
                offset += int(mm.size)
        self.total_tokens = offset
        self.vocab_size = int(self.manifest["vocab_size"])

        if self.total_tokens < self.seq_len + 1:
            raise ValueError(
                f"Split {split!r} has only {self.total_tokens} tokens, which is smaller "
                f"than seq_len + 1 ({self.seq_len + 1})."
            )

        # Compute sequence start positions. If non-overlapping stride yields fewer
        # sequences than batch_size (common on tiny dev_val smoke tests), gracefully
        # tighten stride so at least `batch_size` windows exist where possible.
        default_stride = self.seq_len if stride is None else int(stride)
        max_start = self.total_tokens - (self.seq_len + 1)
        num_seq = (max_start // default_stride) + 1
        if stride is None and num_seq < self.batch_size and max_start > 0:
            default_stride = max(1, max_start // max(1, self.batch_size - 1))
            num_seq = (max_start // default_stride) + 1

        self.stride = default_stride
        self.num_sequences = num_seq
        self._starts = np.arange(0, self.num_sequences, dtype=np.int64) * self.stride

        # Mutable iteration cursor state (persisted in checkpoints)
        self.epoch: int = 0
        self.cursor: int = 0
        self.total_samples_yielded: int = 0
        self.total_tokens_yielded: int = 0
        self._order: np.ndarray = self._build_epoch_order(self.epoch)
        self._closed: bool = False

    def close(self) -> None:
        """Close underlying memory-mapped shard file handles (important on Windows)."""
        if self._closed:
            return
        for mm in self._shards:
            mmap_obj = getattr(mm, "_mmap", None)
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
        self._shards = []
        self._closed = True

    def __enter__(self) -> "DeterministicTokenLoader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _build_epoch_order(self, epoch: int) -> np.ndarray:
        idx = np.arange(self.num_sequences, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + epoch * 1_000_003)
            rng.shuffle(idx)
        return idx

    def _read_slice(self, global_start: int, length: int) -> np.ndarray:
        """Read `length` contiguous tokens across one or more memory-mapped shards."""
        end = global_start + length
        out = np.empty(length, dtype=np.int64)
        written = 0
        # Locate starting shard via binary search
        lo, hi = 0, len(self._shards) - 1
        shard_idx = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if self._shard_offsets[mid] <= global_start:
                shard_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1

        pos = global_start
        while written < length:
            shard = self._shards[shard_idx]
            shard_start = self._shard_offsets[shard_idx]
            local_start = pos - shard_start
            avail = int(shard.size) - local_start
            take = min(avail, length - written)
            out[written : written + take] = shard[local_start : local_start + take]
            written += take
            pos += take
            shard_idx += 1
        assert pos == end
        return out

    def __len__(self) -> int:
        if self.drop_last:
            return max(1, self.num_sequences // self.batch_size)
        return math.ceil(self.num_sequences / self.batch_size)

    def reset(self, epoch: int = 0) -> None:
        self.epoch = int(epoch)
        self.cursor = 0
        self._order = self._build_epoch_order(self.epoch)

    def next_batch(self, wrap_epoch: bool = True) -> TokenBatch:
        """Fetch the next deterministic batch and advance internal cursor state."""
        if torch is None:  # pragma: no cover
            raise RuntimeError("PyTorch is required to yield tensor batches.")

        if self.cursor >= self.num_sequences:
            if not wrap_epoch:
                raise StopIteration
            self.epoch += 1
            self.cursor = 0
            self._order = self._build_epoch_order(self.epoch)

        remaining = self.num_sequences - self.cursor
        if remaining < self.batch_size:
            if wrap_epoch:
                # Finish epoch cleanly by advancing to next epoch when drop_last is True
                if self.drop_last and self.num_sequences >= self.batch_size:
                    self.epoch += 1
                    self.cursor = 0
                    self._order = self._build_epoch_order(self.epoch)
                    chosen = self._order[self.cursor : self.cursor + self.batch_size]
                    self.cursor += self.batch_size
                else:
                    # Small split where num_sequences < batch_size: wrap deterministically
                    chosen_list = list(self._order[self.cursor :])
                    need = self.batch_size - len(chosen_list)
                    self.epoch += 1
                    self.cursor = 0
                    self._order = self._build_epoch_order(self.epoch)
                    while need > 0:
                        take = min(need, self.num_sequences)
                        chosen_list.extend(self._order[self.cursor : self.cursor + take])
                        self.cursor += take
                        need -= take
                        if self.cursor >= self.num_sequences and need > 0:
                            self.epoch += 1
                            self.cursor = 0
                            self._order = self._build_epoch_order(self.epoch)
                    chosen = np.asarray(chosen_list, dtype=np.int64)
            else:
                if self.drop_last and self.num_sequences >= self.batch_size:
                    raise StopIteration
                chosen = self._order[self.cursor :]
                self.cursor = self.num_sequences
        else:
            chosen = self._order[self.cursor : self.cursor + self.batch_size]
            self.cursor += self.batch_size

        bsz = int(chosen.size)
        buf = np.empty((bsz, self.seq_len + 1), dtype=np.int64)
        for i, seq_idx in enumerate(chosen):
            start = int(self._starts[int(seq_idx)])
            buf[i] = self._read_slice(start, self.seq_len + 1)

        x = torch.from_numpy(buf[:, :-1].copy())
        y = torch.from_numpy(buf[:, 1:].copy())
        if self.device is not None:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

        self.total_samples_yielded += bsz
        self.total_tokens_yielded += bsz * self.seq_len

        return TokenBatch(
            input_ids=x,
            targets=y,
            sample_indices=chosen.copy(),
            epoch=self.epoch,
            cursor=self.cursor,
        )

    def iter_eval(self, max_batches: Optional[int] = None) -> Iterator[TokenBatch]:
        """Iterate deterministically over a non-wrapping evaluation pass without mutating train state."""
        saved = self.state_dict()
        try:
            self.reset(epoch=0)
            yielded = 0
            while True:
                if max_batches is not None and yielded >= max_batches:
                    break
                try:
                    batch = self.next_batch(wrap_epoch=False)
                except StopIteration:
                    break
                yield batch
                yielded += 1
        finally:
            self.load_state_dict(saved)

    def state_dict(self) -> Dict[str, Any]:
        """Exact resumable cursor state."""
        return {
            "split": self.split,
            "seq_len": self.seq_len,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "stride": self.stride,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "total_samples_yielded": self.total_samples_yielded,
            "total_tokens_yielded": self.total_tokens_yielded,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore exact loader position so the next batch matches pre-disconnect state."""
        if state.get("split") != self.split:
            raise ValueError(
                f"Cannot load loader state for split={state.get('split')!r} into {self.split!r}"
            )
        self.seed = int(state["seed"])
        self.shuffle = bool(state["shuffle"])
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.total_samples_yielded = int(state.get("total_samples_yielded", 0))
        self.total_tokens_yielded = int(state.get("total_tokens_yielded", 0))
        self._order = self._build_epoch_order(self.epoch)


__all__ = [
    "SplitName",
    "VALID_SPLITS",
    "SHARD_HEADER_BYTES",
    "TokenizerLike",
    "ByteFallbackTokenizer",
    "SplitRatios",
    "TokenBatch",
    "SUPPORTED_DATASETS",
    "canonicalize_document",
    "document_hash",
    "assign_split",
    "verify_zero_leakage",
    "verify_partition_directory",
    "write_token_shard",
    "read_shard_header",
    "open_token_shard",
    "generate_synthetic_corpus",
    "iter_dataset_documents",
    "prepare_partitioned_dataset",
    "DeterministicTokenLoader",
]
