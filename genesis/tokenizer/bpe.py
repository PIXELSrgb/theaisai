"""Fast byte-level BPE tokenizer for Project GENESIS.

Supports training from scratch on raw text corpora, lossless UTF-8 byte-level
encoding/decoding, special tokens (<|pad|>, <|bos|>, <|eos|>, <|user|>,
<|assistant|>, <|thought|>), portable JSON serialization, optional HuggingFace
`tokenizers` acceleration for training, and an indexed heap pure-Python trainer
and cached encoder fallback.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional, Sequence

from genesis.config import DEFAULT_SPECIAL_TOKENS, TokenizerConfig

try:
    import regex as _regex_mod  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _regex_mod = None

# GPT-2 / Llama-style pre-tokenization pattern.
# Uses `regex` Unicode properties when available, with a clean stdlib `re` fallback.
_UNICODE_PRETOKENIZE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
_STDLIB_PRETOKENIZE_PATTERN = (
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _compile_pretokenizer():
    if _regex_mod is not None:
        return _regex_mod.compile(_UNICODE_PRETOKENIZE_PATTERN)
    return re.compile(_STDLIB_PRETOKENIZE_PATTERN)


_PRETOKENIZE_RE = _compile_pretokenizer()


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """Standard GPT-2 bijection from byte value (0..255) to printable unicode char."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_GPT2_BYTE_TO_UNI = _gpt2_bytes_to_unicode()
_GPT2_UNI_TO_BYTE = {v: k for k, v in _GPT2_BYTE_TO_UNI.items()}


def _has_hf_tokenizers() -> bool:
    try:
        import tokenizers  # noqa: F401
        return True
    except ImportError:
        return False


class BPETokenizer:
    """Lossless byte-level BPE tokenizer with deterministic JSON persistence.

    Token ID layout:
        0 .. len(special_tokens) - 1              -> Special tokens
        len(special_tokens) .. +255               -> Raw single bytes 0..255
        len(special_tokens) + 256 .. vocab_size-1 -> Learned BPE merge tokens
    """

    FORMAT_VERSION = 1

    def __init__(
        self,
        special_tokens: Sequence[str] = DEFAULT_SPECIAL_TOKENS,
        merges: Optional[Sequence[tuple[int, int, int]]] = None,
        backend_used: str = "pure_python",
    ) -> None:
        self.special_tokens: list[str] = list(dict.fromkeys(special_tokens))
        if not self.special_tokens:
            self.special_tokens = list(DEFAULT_SPECIAL_TOKENS)
        self.backend_used: str = backend_used

        self.special_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.special_tokens)
        }
        self.id_to_special: dict[int, str] = {
            idx: tok for idx, tok in enumerate(self.special_tokens)
        }
        self.byte_offset: int = len(self.special_tokens)

        # Map every non-special token ID to its raw byte sequence
        self.id_to_bytes: dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        self.merges: list[tuple[int, int, int]] = []
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}  # (a, b) -> (rank, new_id)

        if merges:
            self._load_merges(merges)

        self._special_regex = self._build_special_regex()
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}
        self._max_cache_size: int = 65536

    def _build_special_regex(self) -> Optional[re.Pattern[str]]:
        if not self.special_tokens:
            return None
        # Longest-first prevents prefix collisions if custom special tokens overlap
        escaped = [re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)]
        return re.compile("(" + "|".join(escaped) + ")")

    def _load_merges(self, merges: Sequence[tuple[int, int, int]]) -> None:
        self.merges = []
        self.merge_ranks = {}
        for rank, (a, b, new_id) in enumerate(merges):
            a_int, b_int, new_int = int(a), int(b), int(new_id)
            if a_int not in self.id_to_bytes or b_int not in self.id_to_bytes:
                raise ValueError(f"Invalid merge ({a_int}, {b_int}) -> {new_int}: unknown constituent ID")
            self.id_to_bytes[new_int] = self.id_to_bytes[a_int] + self.id_to_bytes[b_int]
            self.merges.append((a_int, b_int, new_int))
            self.merge_ranks[(a_int, b_int)] = (rank, new_int)

    # ------------------------------------------------------------------
    # Properties & special token IDs
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    def __len__(self) -> int:
        return self.vocab_size

    def token_to_id(self, token: str) -> Optional[int]:
        if token in self.special_to_id:
            return self.special_to_id[token]
        raw = token.encode("utf-8")
        for tid, b in self.id_to_bytes.items():
            if b == raw:
                return tid
        return None

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    @property
    def user_id(self) -> int:
        return self.special_to_id["<|user|>"]

    @property
    def assistant_id(self) -> int:
        return self.special_to_id["<|assistant|>"]

    @property
    def thought_id(self) -> int:
        return self.special_to_id["<|thought|>"]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        config: Optional[TokenizerConfig] = None,
        vocab_size: Optional[int] = None,
        min_frequency: Optional[int] = None,
        special_tokens: Optional[Sequence[str]] = None,
        backend: Optional[str] = None,
    ) -> "BPETokenizer":
        """Train a byte-level BPE tokenizer from scratch on an iterable of strings."""
        cfg = config or TokenizerConfig()
        target_vocab = vocab_size if vocab_size is not None else cfg.vocab_size
        min_freq = min_frequency if min_frequency is not None else cfg.min_frequency
        spec_tokens = list(special_tokens) if special_tokens is not None else list(cfg.special_tokens)
        chosen_backend = backend if backend is not None else cfg.backend

        min_possible = len(spec_tokens) + 256
        if target_vocab < min_possible:
            raise ValueError(
                f"vocab_size ({target_vocab}) must be >= {min_possible} (special_tokens + 256 bytes)"
            )

        use_hf = chosen_backend == "hf_tokenizers" or (
            chosen_backend == "auto" and _has_hf_tokenizers()
        )
        if use_hf:
            try:
                return cls._train_hf_tokenizers(
                    texts=texts,
                    vocab_size=target_vocab,
                    min_frequency=min_freq,
                    special_tokens=spec_tokens,
                )
            except ImportError:
                if chosen_backend == "hf_tokenizers":
                    raise

        return cls._train_pure_python(
            texts=texts,
            vocab_size=target_vocab,
            min_frequency=min_freq,
            special_tokens=spec_tokens,
        )

    @classmethod
    def train_from_files(
        cls,
        paths: Sequence[str | Path],
        config: Optional[TokenizerConfig] = None,
        **kwargs,
    ) -> "BPETokenizer":
        """Train a tokenizer from one or more UTF-8 text files."""
        def _iter_files() -> Iterable[str]:
            for p in paths:
                with open(p, "r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line:
                            yield line

        return cls.train(_iter_files(), config=config, **kwargs)

    @classmethod
    def _train_hf_tokenizers(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        min_frequency: int,
        special_tokens: list[str],
    ) -> "BPETokenizer":
        from tokenizers import Tokenizer as HFTokenizer  # type: ignore
        from tokenizers.models import BPE as HFBPE  # type: ignore
        from tokenizers.pre_tokenizers import ByteLevel as HFByteLevel  # type: ignore
        from tokenizers.trainers import BpeTrainer as HFBpeTrainer  # type: ignore

        hf_tok = HFTokenizer(HFBPE())
        hf_tok.pre_tokenizer = HFByteLevel(add_prefix_space=False, use_regex=True)

        # Reserve slots for special tokens and all 256 base bytes
        initial_alphabet = HFByteLevel.alphabet()
        trainer = HFBpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            initial_alphabet=initial_alphabet,
            show_progress=False,
        )
        hf_tok.train_from_iterator(texts, trainer=trainer)

        raw_model = json.loads(hf_tok.to_str())["model"]
        hf_merges = raw_model.get("merges", [])

        byte_offset = len(special_tokens)
        bytes_to_id: dict[bytes, int] = {bytes([b]): byte_offset + b for b in range(256)}
        next_id = byte_offset + 256
        max_merges = vocab_size - next_id
        merges: list[tuple[int, int, int]] = []

        for merge_item in hf_merges:
            if len(merges) >= max_merges:
                break
            if isinstance(merge_item, str):
                parts = merge_item.split(" ", 1)
                if len(parts) != 2:
                    continue
                a_str, b_str = parts
            else:
                a_str, b_str = merge_item[0], merge_item[1]

            try:
                a_bytes = bytes(_GPT2_UNI_TO_BYTE[ch] for ch in a_str)
                b_bytes = bytes(_GPT2_UNI_TO_BYTE[ch] for ch in b_str)
            except KeyError:
                continue

            a_id = bytes_to_id.get(a_bytes)
            b_id = bytes_to_id.get(b_bytes)
            if a_id is None or b_id is None:
                continue
            merged_bytes = a_bytes + b_bytes
            if merged_bytes in bytes_to_id:
                continue
            bytes_to_id[merged_bytes] = next_id
            merges.append((a_id, b_id, next_id))
            next_id += 1

        return cls(
            special_tokens=special_tokens,
            merges=merges,
            backend_used="hf_tokenizers",
        )

    @classmethod
    def _train_pure_python(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        min_frequency: int,
        special_tokens: list[str],
    ) -> "BPETokenizer":
        byte_offset = len(special_tokens)
        special_re = (
            re.compile(
                "(" + "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)) + ")"
            )
            if special_tokens
            else None
        )
        special_set = set(special_tokens)

        # Count unique pre-tokenized chunks as tuples of raw byte IDs
        chunk_counter: Counter[bytes] = Counter()
        for text in texts:
            if not text:
                continue
            segments = special_re.split(text) if special_re is not None else [text]
            for seg in segments:
                if not seg or seg in special_set:
                    continue
                for piece in _PRETOKENIZE_RE.findall(seg):
                    raw = piece.encode("utf-8")
                    if len(raw) >= 2:
                        chunk_counter[raw] += 1

        words: list[list[int]] = []
        word_freqs: list[int] = []
        for raw_chunk, freq in chunk_counter.items():
            words.append([byte_offset + b for b in raw_chunk])
            word_freqs.append(freq)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        for wi, w in enumerate(words):
            freq = word_freqs[wi]
            for i in range(len(w) - 1):
                pair = (w[i], w[i + 1])
                pair_counts[pair] += freq
                pair_to_words[pair].add(wi)

        # Max-heap via negated counts; deterministic tie-breaking by (a, b)
        heap: list[tuple[int, tuple[int, int]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_frequency
        ]
        heapq.heapify(heap)

        next_id = byte_offset + 256
        target_merges = vocab_size - next_id
        merges: list[tuple[int, int, int]] = []

        while len(merges) < target_merges and heap:
            neg_cnt, best_pair = heapq.heappop(heap)
            current_cnt = pair_counts.get(best_pair, 0)
            if current_cnt != -neg_cnt or current_cnt < min_frequency:
                continue

            new_id = next_id
            next_id += 1
            merges.append((best_pair[0], best_pair[1], new_id))

            affected_words = list(pair_to_words.pop(best_pair, ()))
            touched_pairs: set[tuple[int, int]] = set()
            a_tok, b_tok = best_pair

            for wi in affected_words:
                w = words[wi]
                freq = word_freqs[wi]
                if len(w) < 2:
                    continue

                # Subtract old pairs for this word
                for i in range(len(w) - 1):
                    p = (w[i], w[i + 1])
                    pair_counts[p] -= freq
                    touched_pairs.add(p)

                # Merge left-to-right non-overlapping occurrences of best_pair
                merged_w: list[int] = []
                i = 0
                n = len(w)
                while i < n:
                    if i < n - 1 and w[i] == a_tok and w[i + 1] == b_tok:
                        merged_w.append(new_id)
                        i += 2
                    else:
                        merged_w.append(w[i])
                        i += 1
                words[wi] = merged_w

                # Add new pairs for this word
                for i in range(len(merged_w) - 1):
                    p = (merged_w[i], merged_w[i + 1])
                    pair_counts[p] += freq
                    pair_to_words[p].add(wi)
                    touched_pairs.add(p)

            pair_counts[best_pair] = 0
            for p in touched_pairs:
                cnt = pair_counts.get(p, 0)
                if cnt >= min_frequency:
                    heapq.heappush(heap, (-cnt, p))

        return cls(
            special_tokens=special_tokens,
            merges=merges,
            backend_used="pure_python",
        )

    # ------------------------------------------------------------------
    # Encoding & Decoding
    # ------------------------------------------------------------------
    def _encode_chunk_bytes(self, raw: bytes) -> tuple[int, ...]:
        cached = self._encode_cache.get(raw)
        if cached is not None:
            return cached

        offset = self.byte_offset
        tokens = [offset + b for b in raw]
        if len(tokens) >= 2 and self.merge_ranks:
            ranks = self.merge_ranks
            while len(tokens) >= 2:
                best_rank: Optional[int] = None
                best_pair: Optional[tuple[int, int]] = None
                best_new_id = -1

                for i in range(len(tokens) - 1):
                    pair = (tokens[i], tokens[i + 1])
                    entry = ranks.get(pair)
                    if entry is not None:
                        rank, new_id = entry
                        if best_rank is None or rank < best_rank:
                            best_rank = rank
                            best_pair = pair
                            best_new_id = new_id

                if best_pair is None:
                    break

                a_tok, b_tok = best_pair
                merged: list[int] = []
                i = 0
                n = len(tokens)
                while i < n:
                    if i < n - 1 and tokens[i] == a_tok and tokens[i + 1] == b_tok:
                        merged.append(best_new_id)
                        i += 2
                    else:
                        merged.append(tokens[i])
                        i += 1
                tokens = merged

        result = tuple(tokens)
        if len(self._encode_cache) < self._max_cache_size:
            self._encode_cache[raw] = result
        return result

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[int]:
        """Encode a string into a list of integer token IDs."""
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        if text:
            if allow_special and self._special_regex is not None:
                segments = self._special_regex.split(text)
            else:
                segments = [text]

            for seg in segments:
                if not seg:
                    continue
                if allow_special and seg in self.special_to_id:
                    ids.append(self.special_to_id[seg])
                else:
                    for piece in _PRETOKENIZE_RE.findall(seg):
                        ids.extend(self._encode_chunk_bytes(piece.encode("utf-8")))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(
        self,
        texts: Sequence[str],
        add_bos: bool = False,
        add_eos: bool = False,
        allow_special: bool = True,
    ) -> list[list[int]]:
        """Encode a batch of strings."""
        return [
            self.encode(t, add_bos=add_bos, add_eos=add_eos, allow_special=allow_special)
            for t in texts
        ]

    def decode(
        self,
        ids: Sequence[int],
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string."""
        parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_int = int(tid)
            if tid_int in self.id_to_special:
                if not skip_special_tokens:
                    _flush_bytes()
                    parts.append(self.id_to_special[tid_int])
            elif tid_int in self.id_to_bytes:
                byte_buf.extend(self.id_to_bytes[tid_int])
            else:
                raise ValueError(f"Unknown token ID {tid_int} (vocab_size={self.vocab_size})")

        _flush_bytes()
        return "".join(parts)

    def decode_batch(
        self,
        batch_ids: Sequence[Sequence[int]],
        skip_special_tokens: bool = False,
    ) -> list[str]:
        """Decode a batch of token ID sequences."""
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in batch_ids]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format_version": self.FORMAT_VERSION,
            "type": "genesis_byte_bpe",
            "backend_used": self.backend_used,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        if data.get("type") != "genesis_byte_bpe":
            raise ValueError(f"Unsupported tokenizer JSON type: {data.get('type')}")
        merges = [tuple(m) for m in data.get("merges", [])]
        return cls(
            special_tokens=data["special_tokens"],
            merges=merges,  # type: ignore[arg-type]
            backend_used=data.get("backend_used", "pure_python"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(data)
