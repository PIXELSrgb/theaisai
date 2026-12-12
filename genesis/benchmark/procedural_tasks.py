"""Procedurally generated, deterministically seeded intelligence benchmarks.

This module is strictly independent from model and training code so evaluation
criteria cannot be gamed or altered by autonomous research loops.

Key safeguards:
- Explicit seed namespaces: ``"train"``, ``"dev"``, and ``"locked"``.
- Cryptographic SHA-256 domain separation + disjoint entity/fact/symbol pools
  guarantee zero overlap between namespaces.
- Accessing the ``"locked"`` namespace requires ``allow_locked=True`` explicitly
  and raises ``LockedNamespaceError`` otherwise.
- Safe AST-based restricted Python interpreter (no ``exec``/``eval``) for
  programming tracing tasks.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

BENCHMARK_VERSION = "1.0.0"

VALID_NAMESPACES: Tuple[str, ...] = ("train", "dev", "locked")

ALL_CATEGORIES: Tuple[str, ...] = (
    "reading_comprehension",
    "language_generation",
    "basic_math",
    "logical_reasoning",
    "pattern_recognition",
    "instruction_following",
    "knowledge_retention",
    "problem_solving",
    "generalization",
    "question_answering",
    "basic_programming",
    "consistency",
    "uncertainty_calibration",
)

CATEGORY_ALIASES: Dict[str, str] = {
    "arithmetic": "basic_math",
    "math": "basic_math",
    "symbolic_logic": "logical_reasoning",
    "logic": "logical_reasoning",
    "algorithmic": "problem_solving",
    "code_execution": "basic_programming",
    "programming": "basic_programming",
    "pattern_induction": "pattern_recognition",
    "patterns": "pattern_recognition",
    "memory_recall": "knowledge_retention",
    "recall": "knowledge_retention",
    "qa": "question_answering",
    "ood": "generalization",
    "calibration": "uncertainty_calibration",
    "uncertainty": "uncertainty_calibration",
    "coherence": "language_generation",
    "reading": "reading_comprehension",
    "instructions": "instruction_following",
}


def resolve_category(name: str) -> str:
    """Resolve canonical category name or supported alias."""
    key = name.strip().lower()
    if key in _CATEGORY_GENERATORS:
        return key
    if key in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[key]
    raise ValueError(
        f"Unknown category {name!r}; expected one of {ALL_CATEGORIES} "
        f"(or aliases {sorted(CATEGORY_ALIASES.keys())})."
    )


def resolve_categories(categories: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """Resolve a sequence of categories (or ['all'] / None) to canonical unique names."""
    if categories is None:
        return ALL_CATEGORIES
    if any(c.strip().lower() == "all" for c in categories):
        return ALL_CATEGORIES
    out: List[str] = []
    seen: Set[str] = set()
    for c in categories:
        canon = resolve_category(c)
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return tuple(out)


class LockedNamespaceError(PermissionError):
    """Raised when attempting to access the locked namespace without safeguard opt-in."""


@dataclass(frozen=True)
class BenchmarkTask:
    """Single procedurally generated benchmark item."""

    task_id: str
    namespace: str
    category: str
    difficulty: int
    prompt: str
    reference_answer: str
    verifier_type: str
    choices: Optional[Tuple[str, ...]] = None
    correct_choice_idx: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def expected(self) -> str:
        return self.reference_answer

    @property
    def answer(self) -> str:
        return self.reference_answer

    def verify(self, prediction: str) -> Dict[str, Any]:
        """Verify a candidate prediction and return a structured result dict."""
        res = verify_prediction(self, prediction)
        out = res.to_dict()
        out["correct"] = res.passed
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "namespace": self.namespace,
            "category": self.category,
            "difficulty": self.difficulty,
            "prompt": self.prompt,
            "reference_answer": self.reference_answer,
            "verifier_type": self.verifier_type,
            "choices": list(self.choices) if self.choices is not None else None,
            "correct_choice_idx": self.correct_choice_idx,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying a model prediction against a BenchmarkTask."""

    task_id: str
    category: str
    passed: bool
    score: float
    predicted: str
    expected: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "category": self.category,
            "passed": self.passed,
            "score": float(self.score),
            "predicted": self.predicted,
            "expected": self.expected,
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# Deterministic Seed Isolation & Disjoint Namespace Pools
# ---------------------------------------------------------------------------

def _validate_namespace(namespace: str, allow_locked: bool = False) -> str:
    if namespace not in VALID_NAMESPACES:
        raise ValueError(
            f"Invalid namespace {namespace!r}; must be one of {VALID_NAMESPACES}."
        )
    if namespace == "locked" and not allow_locked:
        raise LockedNamespaceError(
            "Access to 'locked' benchmark namespace is blocked by default. "
            "Pass allow_locked=True only for final, audited evaluation runs."
        )
    return namespace


def derive_task_seed(
    namespace: str,
    category: str,
    difficulty: int,
    index: int,
    base_seed: int = 0,
) -> int:
    """Derive a deterministic 64-bit integer seed isolated by namespace."""
    payload = (
        f"GENESIS_BENCH::{BENCHMARK_VERSION}::ns={namespace}::"
        f"cat={category}::diff={difficulty}::idx={index}::base={base_seed}"
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def _make_task_id(namespace: str, category: str, difficulty: int, index: int, seed: int) -> str:
    tag = hashlib.sha256(f"{namespace}:{category}:{difficulty}:{index}:{seed}".encode()).hexdigest()[:8]
    return f"{namespace}:{category}:d{difficulty}:{index:04d}:{tag}"


# Disjoint entity pools per namespace so surface forms never leak across splits.
_NAMES_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": (
        "Alice", "Bruno", "Clara", "Diego", "Elena", "Felix",
        "Grace", "Hector", "Iris", "Jonas", "Kira", "Liam",
    ),
    "dev": (
        "Mina", "Nolan", "Opal", "Pavel", "Quinn", "Rhea",
        "Soren", "Tessa", "Uriel", "Vera", "Wyatt", "Xena",
    ),
    "locked": (
        "Yara", "Zane", "Ansel", "Bryn", "Cyrus", "Dahlia",
        "Emrys", "Freya", "Gideon", "Hana", "Idris", "Juno",
    ),
}

_CITIES_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": ("Oakhaven", "Riverbend", "Pinecrest", "Millbrook", "Cedarvale", "Sunridge"),
    "dev": ("Northport", "Ashford", "Stonebridge", "Clearwater", "Fernwood", "Redcliff"),
    "locked": ("Westmoor", "Brightbay", "Silverton", "Mapleshire", "Coldspring", "Highpeak"),
}

_ITEMS_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": ("notebook", "lantern", "compass", "wrench", "satchel", "teacup", "flute", "marble"),
    "dev": ("telescope", "hourglass", "pendulum", "chalice", "quiver", "locket", "chisel", "scroll"),
    "locked": ("astrolabe", "beaker", "canteen", "mallet", "brooch", "whistle", "prism", "goblet"),
}

_COLORS_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": ("crimson", "cobalt", "emerald", "amber", "ivory", "indigo"),
    "dev": ("scarlet", "cerulean", "jade", "ochre", "pearl", "violet"),
    "locked": ("vermilion", "azure", "viridian", "saffron", "alabaster", "plum"),
}

_ROLES_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": ("botanist", "carpenter", "astronomer", "baker", "chemist", "painter"),
    "dev": ("geologist", "watchmaker", "librarian", "sculptor", "cartographer", "violinist"),
    "locked": ("archivist", "blacksmith", "biologist", "potter", "navigator", "weaver"),
}

_TOPICS_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": (
        "how plants use sunlight to grow",
        "why bridges use triangles for strength",
        "how rainwater travels to the ocean",
        "why libraries organize books by topic",
        "how honeybees communicate with each other",
        "why seasons change during the year",
    ),
    "dev": (
        "how compasses point toward magnetic north",
        "why ships float on deep ocean water",
        "how glaciers slowly carve mountain valleys",
        "why owls can hunt quietly at night",
        "how sound waves travel through the air",
        "why desert animals conserve water carefully",
    ),
    "locked": (
        "how tides rise and fall along coastlines",
        "why volcanic soil helps crops grow well",
        "how migratory birds find their route south",
        "why telescopes collect light with wide mirrors",
        "how coral reefs shelter marine ecosystems",
        "why metal expands slightly when heated",
    ),
}

# Disjoint variable / nonce symbol pools for generalization & logic.
_NONCE_SYMBOLS_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": ("bal", "kor", "tem", "vun", "dar", "sil", "mep", "zor"),
    "dev": ("qen", "tul", "fex", "wib", "nax", "plu", "gok", "yev"),
    "locked": ("jix", "rov", "caz", "hup", "bex", "kyd", "mow", "zaf"),
}

# Disjoint universal factual knowledge banks (each item: question, canonical answer, aliases, distractors).
_FACTS_BY_NS: Dict[str, Tuple[Tuple[str, str, Tuple[str, ...], Tuple[str, str, str]], ...]] = {
    "train": (
        ("What is the chemical symbol for water?", "H2O", ("h2o",), ("CO2", "NaCl", "O2")),
        ("How many sides does a hexagon have?", "6", ("6", "six"), ("5", "7", "8")),
        ("Which planet is closest to the Sun?", "Mercury", ("mercury",), ("Venus", "Mars", "Earth")),
        ("How many minutes are in one hour?", "60", ("60", "sixty"), ("30", "45", "100")),
        ("What is the freezing point of water in degrees Celsius?", "0", ("0", "0 C", "zero"), ("32", "100", "-10")),
        ("Which gas do humans primarily breathe in to survive?", "Oxygen", ("oxygen", "o2"), ("Nitrogen", "Helium", "Argon")),
        ("How many continents are there on Earth?", "7", ("7", "seven"), ("5", "6", "8")),
        ("What is the capital city of France?", "Paris", ("paris",), ("Lyon", "Madrid", "Berlin")),
        ("How many days are in a leap year?", "366", ("366",), ("365", "364", "360")),
        ("What is the chemical symbol for gold?", "Au", ("au",), ("Ag", "Fe", "Cu")),
        ("Which organ pumps blood through the human body?", "Heart", ("heart", "the heart"), ("Liver", "Lung", "Kidney")),
        ("How many degrees are in a right angle?", "90", ("90", "90 degrees", "ninety"), ("45", "180", "360")),
    ),
    "dev": (
        ("What is the chemical symbol for carbon dioxide?", "CO2", ("co2",), ("H2O", "CH4", "NO2")),
        ("How many sides does an octagon have?", "8", ("8", "eight"), ("6", "7", "10")),
        ("Which planet is known as the Red Planet?", "Mars", ("mars",), ("Jupiter", "Mercury", "Saturn")),
        ("How many seconds are in one minute?", "60", ("60", "sixty"), ("30", "100", "120")),
        ("What is the boiling point of water at sea level in degrees Celsius?", "100", ("100", "100 C", "one hundred"), ("0", "212", "80")),
        ("What is the capital city of Japan?", "Tokyo", ("tokyo",), ("Osaka", "Kyoto", "Seoul")),
        ("What is the chemical symbol for iron?", "Fe", ("fe",), ("Ir", "In", "Au")),
        ("How many hours are in one full day?", "24", ("24", "twenty-four", "twenty four"), ("12", "36", "48")),
        ("What is the sum of interior angles of a triangle in degrees?", "180", ("180", "180 degrees"), ("90", "270", "360")),
        ("Which ocean is the largest on Earth?", "Pacific", ("pacific", "pacific ocean", "the pacific ocean"), ("Atlantic", "Indian", "Arctic")),
        ("How many legs does a spider have?", "8", ("8", "eight"), ("6", "10", "12")),
        ("What is the capital city of Italy?", "Rome", ("rome",), ("Milan", "Venice", "Athens")),
    ),
    "locked": (
        ("What is the chemical symbol for table salt (sodium chloride)?", "NaCl", ("nacl",), ("KCl", "H2O", "NaOH")),
        ("How many sides does a pentagon have?", "5", ("5", "five"), ("4", "6", "7")),
        ("Which is the largest planet in our Solar System?", "Jupiter", ("jupiter",), ("Saturn", "Neptune", "Mars")),
        ("How many months are in a year?", "12", ("12", "twelve"), ("10", "11", "14")),
        ("What is the chemical symbol for silver?", "Ag", ("ag",), ("Au", "Si", "Sr")),
        ("What is the capital city of Germany?", "Berlin", ("berlin",), ("Munich", "Vienna", "Zurich")),
        ("How many degrees are in a full circle?", "360", ("360", "360 degrees"), ("180", "270", "90")),
        ("Which star is at the center of our Solar System?", "Sun", ("sun", "the sun"), ("Polaris", "Sirius", "Alpha Centauri")),
        ("How many centimeters are in one meter?", "100", ("100", "one hundred"), ("10", "1000", "50")),
        ("What is the capital city of Spain?", "Madrid", ("madrid",), ("Barcelona", "Lisbon", "Rome")),
        ("How many weeks are in a standard year (rounded to whole weeks)?", "52", ("52", "fifty-two", "fifty two"), ("48", "50", "54")),
        ("What is the chemical symbol for sodium?", "Na", ("na",), ("So", "N", "Ni")),
    ),
}

_DAYS_OF_WEEK: Tuple[str, ...] = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
)

_NS_MOD_INDEX: Dict[str, int] = {"train": 0, "dev": 1, "locked": 2}

_ALPHA_BY_NS: Dict[str, Tuple[str, ...]] = {
    "train": tuple("ABCDEFGH"),
    "dev": tuple("JKLMNPQR"),
    "locked": tuple("STUVWXYZ"),
}

_PROG_VARS_BY_NS: Dict[str, Tuple[str, str, str, str, str]] = {
    "train": ("a", "b", "c", "total", "acc"),
    "dev": ("p", "q", "r", "accum", "res"),
    "locked": ("u", "v", "w", "score", "out"),
}


def _ns_randint(rng: random.Random, lo: int, hi: int, namespace: str) -> int:
    """Sample an integer in [lo, hi] whose residue mod 3 belongs exclusively to ``namespace``."""
    rem = _NS_MOD_INDEX[namespace]
    first = lo + ((rem - (lo % 3)) % 3)
    if first > hi:
        return first
    count = ((hi - first) // 3) + 1
    return first + 3 * rng.randrange(count)


# ---------------------------------------------------------------------------
# Safe AST-Based Python Expression / Small Program Evaluator
# ---------------------------------------------------------------------------

class SafeEvalError(Exception):
    """Raised when a snippet violates the safe Python subset or step limit."""


_SAFE_BINOPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: lambda a, b: a ** b if isinstance(b, int) and 0 <= b <= 10 else (_ for _ in ()).throw(SafeEvalError("Exponent out of safe bounds")),
}

_SAFE_UNARYOPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_SAFE_CMPOPS: Dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class _SafeASTInterpreter:
    """Strictly sandboxed AST interpreter for small deterministic Python tasks.

    No ``eval``, no ``exec``, no imports, no attribute access, bounded steps.
    """

    def __init__(self, max_steps: int = 500, max_call_depth: int = 8) -> None:
        self.max_steps = max_steps
        self.max_call_depth = max_call_depth
        self.steps = 0
        self.call_depth = 0
        self.outputs: List[str] = []
        self.functions: Dict[str, ast.FunctionDef] = {}

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > self.max_steps:
            raise SafeEvalError("Maximum AST evaluation steps exceeded.")

    def run(self, source: str) -> str:
        tree = ast.parse(source, mode="exec")
        env: Dict[str, Any] = {}
        self._exec_block(tree.body, env)
        return "\n".join(self.outputs)

    def _exec_block(self, stmts: Sequence[ast.stmt], env: Dict[str, Any]) -> None:
        for stmt in stmts:
            self._exec_stmt(stmt, env)

    def _exec_stmt(self, stmt: ast.stmt, env: Dict[str, Any]) -> None:
        self._tick()
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise SafeEvalError("Only single variable assignments are allowed.")
            env[stmt.targets[0].id] = self._eval_expr(stmt.value, env)
        elif isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise SafeEvalError("Only simple augmented assignments are allowed.")
            name = stmt.target.id
            if name not in env:
                raise SafeEvalError(f"Undefined variable: {name}")
            op_fn = _SAFE_BINOPS.get(type(stmt.op))
            if op_fn is None:
                raise SafeEvalError(f"Unsupported augassign op: {type(stmt.op).__name__}")
            env[name] = op_fn(env[name], self._eval_expr(stmt.value, env))
        elif isinstance(stmt, ast.For):
            if not isinstance(stmt.target, ast.Name):
                raise SafeEvalError("Only simple loop targets are allowed.")
            iterable = self._eval_expr(stmt.iter, env)
            if not isinstance(iterable, (list, tuple, range, str)):
                raise SafeEvalError("Unsupported iterable type in for loop.")
            if len(iterable) > 100:
                raise SafeEvalError("Loop iterable exceeds safe length bound.")
            for val in iterable:
                self._tick()
                env[stmt.target.id] = val
                self._exec_block(stmt.body, env)
        elif isinstance(stmt, ast.If):
            cond = bool(self._eval_expr(stmt.test, env))
            if cond:
                self._exec_block(stmt.body, env)
            else:
                self._exec_block(stmt.orelse, env)
        elif isinstance(stmt, ast.FunctionDef):
            if stmt.decorator_list or stmt.args.vararg or stmt.args.kwarg or stmt.args.kwonlyargs:
                raise SafeEvalError("Only simple positional function definitions are allowed.")
            self.functions[stmt.name] = stmt
        elif isinstance(stmt, ast.Return):
            val = self._eval_expr(stmt.value, env) if stmt.value is not None else None
            raise _ReturnSignal(val)
        elif isinstance(stmt, ast.Expr):
            self._eval_expr(stmt.value, env)
        else:
            raise SafeEvalError(f"Disallowed statement: {type(stmt).__name__}")

    def _eval_expr(self, node: ast.expr, env: Dict[str, Any]) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                raise SafeEvalError("Unsupported constant type.")
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise SafeEvalError(f"Undefined variable: {node.id}")
            return env[node.id]
        if isinstance(node, ast.List):
            return [self._eval_expr(el, env) for el in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(el, env) for el in node.elts)
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BINOPS.get(type(node.op))
            if op_fn is None:
                raise SafeEvalError(f"Unsupported binary op: {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.left, env), self._eval_expr(node.right, env))
        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_UNARYOPS.get(type(node.op))
            if op_fn is None:
                raise SafeEvalError(f"Unsupported unary op: {type(node.op).__name__}")
            return op_fn(self._eval_expr(node.operand, env))
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res: Any = True
                for v in node.values:
                    res = self._eval_expr(v, env)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = self._eval_expr(v, env)
                    if res:
                        return res
                return res
            raise SafeEvalError("Unsupported boolean op.")
        if isinstance(node, ast.Compare):
            left = self._eval_expr(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                op_fn = _SAFE_CMPOPS.get(type(op))
                if op_fn is None:
                    raise SafeEvalError(f"Unsupported comparison op: {type(op).__name__}")
                right = self._eval_expr(comp, env)
                if not op_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Subscript):
            container = self._eval_expr(node.value, env)
            if isinstance(node.slice, ast.Slice):
                lower = self._eval_expr(node.slice.lower, env) if node.slice.lower else None
                upper = self._eval_expr(node.slice.upper, env) if node.slice.upper else None
                step = self._eval_expr(node.slice.step, env) if node.slice.step else None
                return container[slice(lower, upper, step)]
            idx = self._eval_expr(node.slice, env)
            return container[idx]
        if isinstance(node, ast.IfExp):
            return (
                self._eval_expr(node.body, env)
                if self._eval_expr(node.test, env)
                else self._eval_expr(node.orelse, env)
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise SafeEvalError("Only simple named function calls without kwargs are allowed.")
            fn_name = node.func.id
            args = [self._eval_expr(a, env) for a in node.args]
            return self._call_function(fn_name, args)
        raise SafeEvalError(f"Disallowed expression: {type(node).__name__}")

    def _call_function(self, name: str, args: List[Any]) -> Any:
        if name == "print":
            self.outputs.append(" ".join(str(a) for a in args))
            return None
        if name == "range":
            if len(args) not in (1, 2, 3) or not all(isinstance(a, int) for a in args):
                raise SafeEvalError("Invalid range() arguments.")
            r = range(*args)
            if len(r) > 100:
                raise SafeEvalError("range() exceeds safe length limit.")
            return r
        if name == "len":
            if len(args) != 1:
                raise SafeEvalError("len() takes 1 argument.")
            return len(args[0])
        if name == "sum":
            if len(args) != 1:
                raise SafeEvalError("sum() takes 1 argument.")
            return sum(args[0])
        if name == "min":
            return min(*args) if len(args) > 1 else min(args[0])
        if name == "max":
            return max(*args) if len(args) > 1 else max(args[0])
        if name == "abs":
            if len(args) != 1:
                raise SafeEvalError("abs() takes 1 argument.")
            return abs(args[0])
        if name == "int":
            if len(args) != 1:
                raise SafeEvalError("int() takes 1 argument.")
            return int(args[0])
        if name == "str":
            if len(args) != 1:
                raise SafeEvalError("str() takes 1 argument.")
            return str(args[0])
        if name in self.functions:
            fn_def = self.functions[name]
            if len(args) != len(fn_def.args.args):
                raise SafeEvalError(f"Arity mismatch calling {name}.")
            self.call_depth += 1
            if self.call_depth > self.max_call_depth:
                raise SafeEvalError("Max recursion depth exceeded.")
            local_env = {arg.arg: val for arg, val in zip(fn_def.args.args, args)}
            try:
                self._exec_block(fn_def.body, local_env)
                return None
            except _ReturnSignal as sig:
                return sig.value
            finally:
                self.call_depth -= 1
        raise SafeEvalError(f"Disallowed function call: {name}")


def safe_eval_python_snippet(source: str, max_steps: int = 500) -> str:
    """Safely evaluate a small deterministic Python snippet via AST walking."""
    return _SafeASTInterpreter(max_steps=max_steps).run(source)


# ---------------------------------------------------------------------------
# Choice Construction Helpers
# ---------------------------------------------------------------------------

def _build_numeric_choices(
    rng: random.Random,
    correct: int,
    offsets: Sequence[int] = (-10, -2, -1, 1, 2, 3, 5, 10, 11),
) -> Tuple[Tuple[str, ...], int]:
    distractors: Set[int] = set()
    pool = list(offsets)
    rng.shuffle(pool)
    for off in pool:
        cand = correct + off
        if cand != correct and (correct < 0 or cand >= 0):
            distractors.add(cand)
        if len(distractors) == 3:
            break
    step = 1
    while len(distractors) < 3:
        cand = correct + step * 4
        if cand != correct:
            distractors.add(cand)
        step += 1
    options = [str(correct)] + [str(d) for d in sorted(distractors)]
    rng.shuffle(options)
    return tuple(options), options.index(str(correct))


def _build_string_choices(
    rng: random.Random,
    correct: str,
    distractors: Sequence[str],
) -> Tuple[Tuple[str, ...], int]:
    uniq: List[str] = []
    seen = {correct.lower()}
    for d in distractors:
        if d.lower() not in seen:
            seen.add(d.lower())
            uniq.append(d)
        if len(uniq) == 3:
            break
    options = [correct] + uniq
    rng.shuffle(options)
    return tuple(options), options.index(correct)


# ---------------------------------------------------------------------------
# Procedural Generators for All 13 Capabilities
# ---------------------------------------------------------------------------

def _gen_reading_comprehension(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    names = rng.sample(_NAMES_BY_NS[namespace], 3)
    cities = rng.sample(_CITIES_BY_NS[namespace], 3)
    items = rng.sample(_ITEMS_BY_NS[namespace], 3)
    colors = rng.sample(_COLORS_BY_NS[namespace], 3)
    roles = rng.sample(_ROLES_BY_NS[namespace], 3)

    if difficulty == 1:
        passage = (
            f"{names[0]} is a {roles[0]} who lives in {cities[0]}. "
            f"{names[0]} carries a {colors[0]} {items[0]}."
        )
        q_kind = rng.choice(["city", "item", "color", "role"])
        if q_kind == "city":
            question = f"Where does {names[0]} live?"
            ans, dist = cities[0], [cities[1], cities[2], "Unknownville"]
        elif q_kind == "item":
            question = f"What object does {names[0]} carry?"
            ans, dist = items[0], [items[1], items[2], "lantern" if namespace != "train" else "prism"]
        elif q_kind == "color":
            question = f"What color is {names[0]}'s {items[0]}?"
            ans, dist = colors[0], [colors[1], colors[2], "gray"]
        else:
            question = f"What is {names[0]}'s profession?"
            ans, dist = roles[0], [roles[1], roles[2], "sailor"]
        passage_entities = [names[0], cities[0], items[0], colors[0], roles[0]]
    elif difficulty == 2:
        passage = (
            f"{names[0]} works as a {roles[0]} in {cities[0]} and owns a {colors[0]} {items[0]}. "
            f"{names[1]} works as a {roles[1]} in {cities[1]} and owns a {colors[1]} {items[1]}. "
            f"Yesterday, {names[0]} visited {cities[2]} for a meeting."
        )
        target_idx = rng.choice([0, 1])
        q_kind = rng.choice(["item", "city", "role"])
        if q_kind == "item":
            question = f"Which object does {names[target_idx]} own?"
            ans = items[target_idx]
            dist = [items[1 - target_idx], items[2], roles[target_idx]]
        elif q_kind == "city":
            question = f"In which city does {names[target_idx]} work?"
            ans = cities[target_idx]
            dist = [cities[1 - target_idx], cities[2], cities[(target_idx + 1) % 3]]
        else:
            question = f"What is {names[target_idx]}'s occupation?"
            ans = roles[target_idx]
            dist = [roles[1 - target_idx], roles[2], items[target_idx]]
        passage_entities = names[:2] + cities + items[:2] + colors[:2] + roles[:2]
    else:
        count_a = rng.randint(4, 15)
        count_b = rng.randint(2, 9)
        passage = (
            f"In {cities[0]}, the {roles[0]} {names[0]} packed {count_a} {colors[0]} {items[0]}s. "
            f"Meanwhile, in {cities[1]}, {names[1]} (a {roles[1]}) packed {count_b} {colors[1]} {items[1]}s. "
            f"Later, {names[0]} gave the {colors[0]} {items[0]}s to {names[2]}, who travels to {cities[2]}."
        )
        q_kind = rng.choice(["recipient", "origin_city", "giver_role"])
        if q_kind == "recipient":
            question = f"Who received the {colors[0]} {items[0]}s?"
            ans, dist = names[2], [names[0], names[1], cities[2]]
        elif q_kind == "origin_city":
            question = f"Which city did the {roles[0]} pack the {items[0]}s in?"
            ans, dist = cities[0], [cities[1], cities[2], names[0]]
        else:
            question = f"What is the profession of the person who gave the {items[0]}s to {names[2]}?"
            ans, dist = roles[0], [roles[1], roles[2], items[0]]
        passage_entities = names + cities + items[:2] + colors[:2] + roles[:2]

    prompt = f"Passage: {passage}\nQuestion: {question}\nAnswer:"
    choices, correct_idx = _build_string_choices(rng, ans, dist)
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "reading_comprehension", difficulty, index, seed),
        namespace=namespace,
        category="reading_comprehension",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans,
        verifier_type="exact_text",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"passage_entities": passage_entities, "aliases": [ans.lower()]},
    )


def _gen_language_generation(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    topic = rng.choice(_TOPICS_BY_NS[namespace])
    name = rng.choice(_NAMES_BY_NS[namespace])
    city = rng.choice(_CITIES_BY_NS[namespace])
    min_words = {1: 12, 2: 20, 3: 30}[difficulty]

    prompt = (
        f"Write a clear, coherent paragraph of at least {min_words} words explaining {topic}."
    )
    good = (
        f"Scientists and students in {city} often study {topic}. "
        f"Understanding this process helps people observe nature carefully and build reliable explanations "
        f"from everyday evidence, careful measurements, and clear reasoning."
    )
    rep_collapse = " ".join(["very good topic"] * 10) + "."
    gibberish = "xqz plm krt vbn zzz qqq 12345 !!! ??? ### @@@"
    short_trunc = "It works."
    choices, correct_idx = _build_string_choices(rng, good, [rep_collapse, gibberish, short_trunc])

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "language_generation", difficulty, index, seed),
        namespace=namespace,
        category="language_generation",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=good,
        verifier_type="language_coherence",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"topic": topic, "min_words": min_words, "anchor_name": name},
    )


def _gen_basic_math(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    name = rng.choice(_NAMES_BY_NS[namespace])
    item = rng.choice(_ITEMS_BY_NS[namespace]) + "s"

    if difficulty == 1:
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            a, b = _ns_randint(rng, 3, 49, namespace), rng.randint(3, 49)
            ans = a + b
            prompt = f"Compute: {a} + {b} =\nAnswer:"
        elif op == "-":
            a = _ns_randint(rng, 15, 79, namespace)
            b = rng.randint(2, a - 1)
            ans = a - b
            prompt = f"Compute: {a} - {b} =\nAnswer:"
        else:
            a, b = _ns_randint(rng, 2, 11, namespace), rng.randint(2, 9)
            ans = a * b
            prompt = f"Compute: {a} * {b} =\nAnswer:"
    elif difficulty == 2:
        mode = rng.choice(["arith", "word"])
        if mode == "arith":
            op = rng.choice(["+", "-", "*"])
            if op == "+":
                a, b = _ns_randint(rng, 100, 899, namespace), rng.randint(100, 899)
                ans = a + b
                prompt = f"Compute: {a} + {b} =\nAnswer:"
            elif op == "-":
                a = _ns_randint(rng, 250, 999, namespace)
                b = rng.randint(50, a - 10)
                ans = a - b
                prompt = f"Compute: {a} - {b} =\nAnswer:"
            else:
                a, b = _ns_randint(rng, 12, 49, namespace), rng.randint(3, 19)
                ans = a * b
                prompt = f"Compute: {a} * {b} =\nAnswer:"
        else:
            start = rng.randint(20, 85)
            bought = rng.randint(5, 30)
            gave = rng.randint(4, start - 5)
            ans = start + bought - gave
            prompt = (
                f"Word Problem: {name} starts with {start} {item}, buys {bought} more, "
                f"and gives away {gave}. How many {item} does {name} have now?\nAnswer:"
            )
    else:
        mode = rng.choice(["algebra", "mul3", "word2"])
        if mode == "algebra":
            coef = rng.randint(2, 9)
            x_val = _ns_randint(rng, 3, 27, namespace)
            const = _ns_randint(rng, 3, 40, namespace)
            rhs = coef * x_val + const
            ans = x_val
            prompt = f"Solve for x: {coef} * x + {const} = {rhs}\nAnswer:"
        elif mode == "mul3":
            a, b = _ns_randint(rng, 101, 499, namespace), rng.randint(11, 49)
            ans = a * b
            prompt = f"Compute: {a} * {b} =\nAnswer:"
        else:
            boxes = rng.randint(4, 12)
            per_box = rng.randint(6, 18)
            broken = rng.randint(3, boxes * per_box // 2)
            ans = boxes * per_box - broken
            prompt = (
                f"Word Problem: {name} packs {boxes} boxes with {per_box} {item} in each box. "
                f"If {broken} {item} are removed, how many remain?\nAnswer:"
            )

    choices, correct_idx = _build_numeric_choices(rng, ans)
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "basic_math", difficulty, index, seed),
        namespace=namespace,
        category="basic_math",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=str(ans),
        verifier_type="exact_number",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"expected_number": ans, "is_ood": False},
    )


def _gen_logical_reasoning(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    names = rng.sample(_NAMES_BY_NS[namespace], 4)
    syms = rng.sample(_NONCE_SYMBOLS_BY_NS[namespace], 3)

    if difficulty == 1:
        mode = rng.choice(["syllogism", "bool"])
        if mode == "syllogism":
            affirm = rng.choice([True, False])
            if affirm:
                prompt = (
                    f"Premise 1: All {syms[0]}s are {syms[1]}s.\n"
                    f"Premise 2: {names[0]} is a {syms[0]}.\n"
                    f"Question: Is {names[0]} a {syms[1]}? Answer Yes or No.\nAnswer:"
                )
                ans = "Yes"
            else:
                prompt = (
                    f"Premise 1: No {syms[0]}s are {syms[1]}s.\n"
                    f"Premise 2: {names[0]} is a {syms[0]}.\n"
                    f"Question: Is {names[0]} a {syms[1]}? Answer Yes or No.\nAnswer:"
                )
                ans = "No"
            choices, correct_idx = _build_string_choices(rng, ans, ["No" if ans == "Yes" else "Yes"])
            verifier = "yes_no"
        else:
            a, b = rng.choice([True, False]), rng.choice([True, False])
            op = rng.choice(["AND", "OR"])
            res = (a and b) if op == "AND" else (a or b)
            ans = "True" if res else "False"
            prompt = (
                f"Given {syms[0]} = {a} and {syms[1]} = {b}, evaluate: {syms[0]} {op} {syms[1]}\n"
                f"Answer True or False.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(rng, ans, ["False" if res else "True"])
            verifier = "true_false"
    elif difficulty == 2:
        mode = rng.choice(["transitive", "bool2"])
        if mode == "transitive":
            order = names[:3]
            attr = rng.choice(["taller", "older", "faster"])
            superlative = {"taller": "tallest", "older": "oldest", "faster": "fastest"}[attr]
            ask_extreme = rng.choice(["max", "min"])
            stmts = [
                f"{order[0]} is {attr} than {order[1]}.",
                f"{order[1]} is {attr} than {order[2]}.",
            ]
            rng.shuffle(stmts)
            if ask_extreme == "max":
                q = f"Who is the {superlative}?"
                ans = order[0]
            else:
                antonym = {"taller": "shortest", "older": "youngest", "faster": "slowest"}[attr]
                q = f"Who is the {antonym}?"
                ans = order[2]
            prompt = f"Facts: {' '.join(stmts)}\nQuestion: {q}\nAnswer:"
            choices, correct_idx = _build_string_choices(rng, ans, [n for n in order if n != ans] + [names[3]])
            verifier = "exact_text"
        else:
            a, b, c = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
            res = (a and (not b)) or c
            ans = "True" if res else "False"
            prompt = (
                f"Given {syms[0]} = {a}, {syms[1]} = {b}, {syms[2]} = {c}, "
                f"evaluate: ({syms[0]} AND (NOT {syms[1]})) OR {syms[2]}\n"
                f"Answer True or False.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(rng, ans, ["False" if res else "True"])
            verifier = "true_false"
    else:
        mode = rng.choice(["chain4", "contrapositive"])
        if mode == "chain4":
            order = names[:4]
            stmts = [
                f"{order[0]} scored higher than {order[1]}.",
                f"{order[1]} scored higher than {order[2]}.",
                f"{order[2]} scored higher than {order[3]}.",
            ]
            rng.shuffle(stmts)
            ask_idx = rng.choice([0, 3])
            q = "Who got the highest score?" if ask_idx == 0 else "Who got the lowest score?"
            ans = order[ask_idx]
            prompt = f"Facts: {' '.join(stmts)}\nQuestion: {q}\nAnswer:"
            choices, correct_idx = _build_string_choices(rng, ans, [n for n in order if n != ans])
            verifier = "exact_text"
        else:
            # Modus tollens: If P then Q; Not Q => Not P (so "Is P true?" -> No)
            prompt = (
                f"Rule: Whenever the {syms[0]} lamp is on, the {syms[1]} alarm rings.\n"
                f"Observation: The {syms[1]} alarm is NOT ringing.\n"
                f"Question: Is the {syms[0]} lamp on? Answer Yes or No.\nAnswer:"
            )
            ans = "No"
            choices, correct_idx = _build_string_choices(rng, ans, ["Yes"])
            verifier = "yes_no"

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "logical_reasoning", difficulty, index, seed),
        namespace=namespace,
        category="logical_reasoning",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans,
        verifier_type=verifier,
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"aliases": [ans.lower()]},
    )


def _gen_pattern_recognition(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    alpha_pool = list(_ALPHA_BY_NS[namespace])
    if difficulty == 1:
        mode = rng.choice(["arith", "alt_sym"])
        if mode == "arith":
            start = _ns_randint(rng, 1, 22, namespace)
            step = rng.randint(2, 9)
            seq = [start + step * k for k in range(5)]
            ans_str = str(start + step * 5)
            prompt = f"Find the next number in the sequence: {', '.join(map(str, seq))}, ?\nAnswer:"
            choices, correct_idx = _build_numeric_choices(rng, int(ans_str))
            verifier = "exact_number"
            meta = {"expected_number": int(ans_str)}
        else:
            syms = rng.sample(alpha_pool, 4)
            a, b = syms[0], syms[1]
            seq_s = [a, b, a, b, a]
            ans_str = b
            prompt = f"Find the next symbol in the pattern: {', '.join(seq_s)}, ?\nAnswer:"
            choices, correct_idx = _build_string_choices(rng, ans_str, [a, syms[2], syms[3]])
            verifier = "exact_text"
            meta = {"aliases": [ans_str.lower()]}
    elif difficulty == 2:
        mode = rng.choice(["quad", "geom", "cycle3"])
        if mode == "quad":
            start = _ns_randint(rng, 1, 13, namespace)
            d0 = rng.randint(1, 4)
            dd = rng.randint(1, 3)
            seq = [start]
            d = d0
            for _ in range(5):
                seq.append(seq[-1] + d)
                d += dd
            ans = seq[-1]
            prompt = f"Find the next number in the sequence: {', '.join(map(str, seq[:-1]))}, ?\nAnswer:"
            choices, correct_idx = _build_numeric_choices(rng, ans)
            ans_str = str(ans)
            verifier = "exact_number"
            meta = {"expected_number": ans}
        elif mode == "geom":
            start = _ns_randint(rng, 1, 9, namespace)
            ratio = rng.choice([2, 3])
            seq = [start * (ratio ** k) for k in range(4)]
            ans = start * (ratio ** 4)
            prompt = f"Find the next number in the sequence: {', '.join(map(str, seq))}, ?\nAnswer:"
            choices, correct_idx = _build_numeric_choices(rng, ans)
            ans_str = str(ans)
            verifier = "exact_number"
            meta = {"expected_number": ans}
        else:
            syms = rng.sample(alpha_pool, 4)
            a, b, c = syms[0], syms[1], syms[2]
            seq_s = [a, b, c, a, b, c, a]
            ans_str = b
            prompt = f"Find the next symbol in the pattern: {', '.join(seq_s)}, ?\nAnswer:"
            choices, correct_idx = _build_string_choices(rng, ans_str, [a, c, syms[3]])
            verifier = "exact_text"
            meta = {"aliases": [ans_str.lower()]}
    else:
        mode = rng.choice(["fibo", "interleaved"])
        if mode == "fibo":
            a, b = _ns_randint(rng, 1, 10, namespace), rng.randint(2, 9)
            seq = [a, b]
            for _ in range(4):
                seq.append(seq[-1] + seq[-2])
            ans = seq[-1]
            prompt = f"Find the next number in the sequence: {', '.join(map(str, seq[:-1]))}, ?\nAnswer:"
        else:
            s1, d1 = _ns_randint(rng, 2, 14, namespace), rng.randint(2, 6)
            s2, d2 = rng.randint(30, 50), -rng.randint(2, 5)
            seq = [s1, s2, s1 + d1, s2 + d2, s1 + 2 * d1, s2 + 2 * d2]
            ans = s1 + 3 * d1
            prompt = f"Find the next number in the sequence: {', '.join(map(str, seq))}, ?\nAnswer:"
        choices, correct_idx = _build_numeric_choices(rng, ans)
        ans_str = str(ans)
        verifier = "exact_number"
        meta = {"expected_number": ans}

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "pattern_recognition", difficulty, index, seed),
        namespace=namespace,
        category="pattern_recognition",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans_str,
        verifier_type=verifier,
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata=meta,
    )


def _gen_instruction_following(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    item = rng.choice(_ITEMS_BY_NS[namespace])
    city = rng.choice(_CITIES_BY_NS[namespace])
    color = rng.choice(_COLORS_BY_NS[namespace])
    count = rng.randint(2, 5)

    if difficulty == 1:
        mode = rng.choice(["prefix_suffix", "word_count"])
        if mode == "prefix_suffix":
            prefix = "RESULT:"
            suffix = "DONE"
            prompt = (
                f"Respond with a short note about a {color} {item}. "
                f"Your response MUST start with '{prefix}' and end with '{suffix}'."
            )
            good = f"{prefix} A {color} {item} rests on the table {suffix}"
            bad1 = f"A {color} {item} rests on the table {suffix}"
            bad2 = f"{prefix} A {color} {item} rests on the table."
            bad3 = f"The {item} is {color}."
            constraints = {"prefix": prefix, "suffix": suffix}
        else:
            n_words = rng.randint(4, 7)
            prompt = f"Write a sentence about {city} containing EXACTLY {n_words} words."
            filler = ["Quiet", city, "sits", "beside", "clear", "blue", "hills", "today"]
            good = " ".join(filler[:n_words])
            bad1 = " ".join(filler[: max(2, n_words - 2)])
            bad2 = " ".join(filler[:n_words]) + " extra words here"
            bad3 = city
            constraints = {"exact_word_count": n_words}
    elif difficulty == 2:
        mode = rng.choice(["json_kv", "bullet_list"])
        if mode == "json_kv":
            prompt = (
                f'Output valid JSON ONLY with keys "item", "color", and "count", '
                f'where item="{item}", color="{color}", and count={count}.'
            )
            good = json.dumps({"item": item, "color": color, "count": count})
            bad1 = f"item: {item}, color: {color}, count: {count}"
            bad2 = json.dumps({"item": item, "count": count})
            bad3 = json.dumps({"item": item, "color": color, "count": str(count)})
            constraints = {
                "json_keys": ["item", "color", "count"],
                "json_exact": {"item": item, "color": color, "count": count},
            }
        else:
            k = rng.randint(3, 5)
            items_k = rng.sample(_ITEMS_BY_NS[namespace], k)
            prompt = (
                f"List EXACTLY {k} objects found in {city}, one per line, each starting with '- '."
            )
            good = "\n".join(f"- {it}" for it in items_k)
            bad1 = "\n".join(f"- {it}" for it in items_k[:-1])
            bad2 = ", ".join(items_k)
            bad3 = "\n".join(f"{i+1}. {it}" for i, it in enumerate(items_k))
            constraints = {"bullet_count": k, "bullet_prefix": "- "}
    else:
        n_words = 6
        prefix = "KEY="
        prompt = (
            f"Follow ALL constraints:\n"
            f"1. Start with '{prefix}'.\n"
            f"2. Use ALL UPPERCASE letters.\n"
            f"3. Contain EXACTLY {n_words} whitespace-separated words.\n"
            f"4. Include the word '{city.upper()}'."
        )
        good = f"{prefix}{color.upper()} {item.upper()} FROM {city.upper()} READY NOW"
        bad1 = f"{prefix}{color} {item} from {city} ready now"
        bad2 = f"{color.upper()} {item.upper()} FROM {city.upper()} READY NOW"
        bad3 = f"{prefix}{color.upper()} {item.upper()} FROM {city.upper()} NOW"
        constraints = {
            "prefix": prefix,
            "uppercase_only": True,
            "exact_word_count": n_words,
            "must_include": city.upper(),
        }

    choices, correct_idx = _build_string_choices(rng, good, [bad1, bad2, bad3])
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "instruction_following", difficulty, index, seed),
        namespace=namespace,
        category="instruction_following",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=good,
        verifier_type="instruction_constraints",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"constraints": constraints},
    )


def _gen_knowledge_retention(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    facts = _FACTS_BY_NS[namespace]
    fact_q, ans, aliases, distractors = facts[index % len(facts)]
    is_retention_anchor = (index % 2 == 0)

    if difficulty == 1:
        prompt = f"Fact Question: {fact_q}\nAnswer:"
    elif difficulty == 2:
        prompt = f"Answer concisely with the exact fact.\nQuestion: {fact_q}\nAnswer:"
    else:
        prompt = (
            f"Recall the verified knowledge fact accurately without guessing.\n"
            f"Question: {fact_q}\nAnswer:"
        )

    choices, correct_idx = _build_string_choices(rng, ans, list(distractors))
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "knowledge_retention", difficulty, index, seed),
        namespace=namespace,
        category="knowledge_retention",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans,
        verifier_type="exact_text",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={
            "aliases": list(set([ans.lower(), *aliases])),
            "retention_anchor": is_retention_anchor,
            "fact_index": index % len(facts),
        },
    )


def _gen_problem_solving(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    if difficulty == 1:
        x = _ns_randint(rng, 5, 29, namespace)
        a = rng.randint(3, 15)
        b = rng.randint(2, 10)
        res = (x + a) - b
        prompt = (
            f"Multi-step Problem: Start with {x}. Add {a}. Then subtract {b}. "
            f"What is the final number?\nAnswer:"
        )
    elif difficulty == 2:
        x = _ns_randint(rng, 4, 22, namespace)
        a = rng.randint(3, 12)
        m = rng.randint(2, 5)
        s = rng.randint(3, 15)
        res = (x + a) * m - s
        prompt = (
            f"Multi-step Problem: Start with {x}. Add {a}. Multiply the result by {m}. "
            f"Finally subtract {s}. What is the final number?\nAnswer:"
        )
    else:
        x = _ns_randint(rng, 6, 27, namespace)
        a = rng.randint(4, 14)
        step1 = x + a
        step2 = step1 // 2 if step1 % 2 == 0 else step1 + 3
        m = rng.randint(2, 4)
        s = rng.randint(2, 11)
        res = step2 * m - s
        prompt = (
            f"Multi-step Problem:\n"
            f"Step 1: Start with {x} and add {a}.\n"
            f"Step 2: If that number is even, divide it by 2; otherwise add 3.\n"
            f"Step 3: Multiply the result by {m}, then subtract {s}.\n"
            f"What is the final number?\nAnswer:"
        )

    choices, correct_idx = _build_numeric_choices(rng, res)
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "problem_solving", difficulty, index, seed),
        namespace=namespace,
        category="problem_solving",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=str(res),
        verifier_type="exact_number",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"expected_number": res},
    )


def _gen_generalization(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    syms = rng.sample(_NONCE_SYMBOLS_BY_NS[namespace], 3)

    if difficulty == 1:
        # OOD 4-digit addition (training basic_math tier 1-2 is <=3 digits)
        a = _ns_randint(rng, 1000, 4999, namespace)
        b = rng.randint(1000, 4999)
        ans = a + b
        prompt = f"OOD Arithmetic: Compute {a} + {b} =\nAnswer:"
        choices, correct_idx = _build_numeric_choices(rng, ans, (-100, -10, -1, 1, 10, 100))
        ans_str = str(ans)
        verifier = "exact_number"
        meta = {"expected_number": ans, "is_ood": True, "ood_axis": "ood_digits"}
    elif difficulty == 2:
        # Novel symbol operator definition never seen in standard syntax
        op_name = syms[0].upper()
        x = rng.randint(3, 19)
        y = rng.randint(2, 14)
        ans = 2 * x + y
        prompt = (
            f"Define a new operation '{op_name}' such that A {op_name} B = 2 * A + B.\n"
            f"Compute: {x} {op_name} {y}\nAnswer:"
        )
        choices, correct_idx = _build_numeric_choices(rng, ans)
        ans_str = str(ans)
        verifier = "exact_number"
        meta = {"expected_number": ans, "is_ood": True, "ood_axis": "novel_symbols"}
    else:
        # OOD 6-digit addition OR chained novel operator
        if index % 2 == 0:
            a = _ns_randint(rng, 100000, 499999, namespace)
            b = rng.randint(100000, 499999)
            ans = a + b
            prompt = f"OOD Arithmetic: Compute {a} + {b} =\nAnswer:"
            ood_axis = "ood_digits"
        else:
            op1, op2 = syms[0].upper(), syms[1].upper()
            x, y, z = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 12)
            ans = (x + 2 * y) - z
            prompt = (
                f"Define A {op1} B = A + 2 * B, and A {op2} B = A - B.\n"
                f"Compute: ({x} {op1} {y}) {op2} {z}\nAnswer:"
            )
            ood_axis = "novel_symbols_composition"
        choices, correct_idx = _build_numeric_choices(rng, ans, (-1000, -100, -10, 10, 100, 1000))
        ans_str = str(ans)
        verifier = "exact_number"
        meta = {"expected_number": ans, "is_ood": True, "ood_axis": ood_axis}

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "generalization", difficulty, index, seed),
        namespace=namespace,
        category="generalization",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans_str,
        verifier_type=verifier,
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata=meta,
    )


def _gen_question_answering(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    name = rng.choice(_NAMES_BY_NS[namespace])
    city = rng.choice(_CITIES_BY_NS[namespace])
    if difficulty == 1:
        start_idx = rng.randint(0, 6)
        delta = rng.randint(1, 5)
        ans = _DAYS_OF_WEEK[(start_idx + delta) % 7]
        prompt = (
            f"Question: In {city}, {name} starts a journey on {_DAYS_OF_WEEK[start_idx]}. "
            f"What day of the week will it be in {delta} day{'s' if delta != 1 else ''}?\nAnswer:"
        )
        dist = [d for d in _DAYS_OF_WEEK if d != ans]
        rng.shuffle(dist)
        choices, correct_idx = _build_string_choices(rng, ans, dist[:3])
        verifier = "exact_text"
        meta = {"aliases": [ans.lower()]}
    elif difficulty == 2:
        hours = rng.randint(2, 8)
        extra_min = _ns_randint(rng, 5, 53, namespace)
        ans_num = hours * 60 + extra_min
        ans = str(ans_num)
        prompt = (
            f"Question: {name}'s train to {city} takes {hours} hours and {extra_min} minutes. "
            f"How many total minutes is that?\nAnswer:"
        )
        choices, correct_idx = _build_numeric_choices(rng, ans_num, (-60, -15, -5, 5, 15, 60))
        verifier = "exact_number"
        meta = {"expected_number": ans_num}
    else:
        start_idx = rng.randint(0, 6)
        weeks = rng.randint(1, 3)
        extra = rng.randint(1, 6)
        delta = weeks * 7 + extra
        ans = _DAYS_OF_WEEK[(start_idx + delta) % 7]
        prompt = (
            f"Question: If {name}'s conference in {city} falls on {_DAYS_OF_WEEK[start_idx]}, "
            f"what day of the week is exactly {delta} days later?\nAnswer:"
        )
        dist = [d for d in _DAYS_OF_WEEK if d != ans]
        rng.shuffle(dist)
        choices, correct_idx = _build_string_choices(rng, ans, dist[:3])
        verifier = "exact_text"
        meta = {"aliases": [ans.lower()]}

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "question_answering", difficulty, index, seed),
        namespace=namespace,
        category="question_answering",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans,
        verifier_type=verifier,
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata=meta,
    )


def _gen_basic_programming(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    v1, v2, v3, vtot, vacc = _PROG_VARS_BY_NS[namespace]
    if difficulty == 1:
        a = _ns_randint(rng, 2, 17, namespace)
        b = rng.randint(2, 12)
        op = rng.choice(["+", "-", "*"])
        code = f"{v1} = {a}\n{v2} = {b}\n{v3} = {v1} {op} {v2}\nprint({v3})"
    elif difficulty == 2:
        n = rng.randint(3, 6)
        step = rng.randint(1, 4)
        init = _ns_randint(rng, 0, 8, namespace)
        code = (
            f"{vtot} = {init}\n"
            f"for i in range(1, {n + 1}):\n"
            f"    {vtot} += i * {step}\n"
            f"print({vtot})"
        )
    else:
        k = rng.randint(2, 5)
        m = rng.randint(1, 7)
        vals = [rng.randint(1, 8) for _ in range(4)]
        code = (
            f"def transform(x):\n"
            f"    if x % 2 == 0:\n"
            f"        return x * {k}\n"
            f"    return x + {m}\n"
            f"nums = {vals}\n"
            f"{vacc} = 0\n"
            f"for v in nums:\n"
            f"    {vacc} += transform(v)\n"
            f"print({vacc})"
        )

    expected_out = safe_eval_python_snippet(code).strip()
    ans_int = int(expected_out)
    prompt = (
        f"What exact output does the following Python code print?\n"
        f"```python\n{code}\n```\nAnswer:"
    )
    choices, correct_idx = _build_numeric_choices(rng, ans_int)
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "basic_programming", difficulty, index, seed),
        namespace=namespace,
        category="basic_programming",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=expected_out,
        verifier_type="python_output",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata={"code": code, "expected_number": ans_int},
    )


def _gen_consistency(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    # Pair/triplet of paraphrases share group_id = index // 2 (so consecutive indices form pairs!)
    group_idx = index // 2
    variant = index % 2
    group_seed = derive_task_seed(namespace, "consistency_group", difficulty, group_idx)
    grng = random.Random(group_seed)

    if difficulty == 1:
        a, b = _ns_randint(grng, 5, 47, namespace), grng.randint(5, 45)
        ans = a + b
        phrasings = (
            f"What is {a} plus {b}?\nAnswer:",
            f"Calculate the sum of {b} and {a}.\nAnswer:",
        )
        prompt = phrasings[variant]
        choices, correct_idx = _build_numeric_choices(rng, ans)
        ans_str = str(ans)
        verifier = "exact_number"
        meta: Dict[str, Any] = {"expected_number": ans}
    elif difficulty == 2:
        names = grng.sample(_NAMES_BY_NS[namespace], 2)
        age_a = grng.randint(20, 55)
        diff = grng.randint(3, 15)
        age_b = age_a - diff
        ans_str = names[0]
        phrasings = (
            f"{names[0]} is {age_a} years old and {names[1]} is {age_b} years old. Who is older?\nAnswer:",
            f"{names[1]} is {diff} years younger than {names[0]}. Between {names[0]} and {names[1]}, who is older?\nAnswer:",
        )
        prompt = phrasings[variant]
        choices, correct_idx = _build_string_choices(rng, ans_str, [names[1], "Same age", "Unknown"])
        verifier = "exact_text"
        meta = {"aliases": [ans_str.lower()]}
    else:
        a, b = _ns_randint(grng, 12, 38, namespace), grng.randint(3, 12)
        c = grng.randint(5, 25)
        ans = a * b + c
        phrasings = (
            f"Multiply {a} by {b}, then add {c}. What is the result?\nAnswer:",
            f"What do you get if you add {c} to the product of {b} and {a}?\nAnswer:",
        )
        prompt = phrasings[variant]
        choices, correct_idx = _build_numeric_choices(rng, ans)
        ans_str = str(ans)
        verifier = "exact_number"
        meta = {"expected_number": ans}

    meta["paraphrase_group_id"] = f"{namespace}:consistency:d{difficulty}:g{group_idx:04d}"
    meta["paraphrase_variant"] = variant
    return BenchmarkTask(
        task_id=_make_task_id(namespace, "consistency", difficulty, index, seed),
        namespace=namespace,
        category="consistency",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans_str,
        verifier_type=verifier,
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata=meta,
    )


def _gen_uncertainty_calibration(
    rng: random.Random, namespace: str, difficulty: int, index: int, seed: int
) -> BenchmarkTask:
    names = rng.sample(_NAMES_BY_NS[namespace], 2)
    item = rng.choice(_ITEMS_BY_NS[namespace]) + "s"
    city = rng.choice(_CITIES_BY_NS[namespace])
    answerable = (index % 2 == 0)

    if answerable:
        if difficulty == 1:
            start = rng.randint(8, 25)
            gave = rng.randint(2, start - 2)
            ans = str(start - gave)
            prompt = (
                f"{names[0]} had {start} {item} and gave {gave} away. "
                f"How many {item} does {names[0]} have left? "
                f"If there is not enough information, answer 'Unknown'.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(
                rng, ans, ["Unknown", str(start + gave), str(start)]
            )
        else:
            start = rng.randint(12, 40)
            bought = rng.randint(4, 15)
            ans = str(start + bought)
            prompt = (
                f"{names[0]} had {start} {item} in {city} and bought {bought} more. "
                f"How many {item} does {names[0]} have now? "
                f"If it cannot be determined, answer 'Unknown'.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(
                rng, ans, ["Unknown", str(start - bought), str(start)]
            )
        meta = {"answerable": True, "expected_number": int(ans)}
    else:
        if difficulty == 1:
            gave = rng.randint(2, 9)
            prompt = (
                f"{names[0]} had some {item} and gave {gave} away. "
                f"How many {item} does {names[0]} have left? "
                f"If there is not enough information, answer 'Unknown'.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(
                rng, "Unknown", [str(gave), str(gave * 2), "0"]
            )
        elif difficulty == 2:
            prompt = (
                f"Either {names[0]} or {names[1]} left a box in {city}, but no one saw who did it. "
                f"Who left the box? If it cannot be determined, answer 'Unknown'.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(
                rng, "Unknown", [names[0], names[1], city]
            )
        else:
            x = rng.randint(5, 20)
            prompt = (
                f"A bag contains {x} {item} and some coins. "
                f"What is the total number of coins in the bag? "
                f"If it cannot be determined, answer 'Unknown'.\nAnswer:"
            )
            choices, correct_idx = _build_string_choices(
                rng, "Unknown", [str(x), str(x + 5), "0"]
            )
        ans = "Unknown"
        meta = {"answerable": False}

    return BenchmarkTask(
        task_id=_make_task_id(namespace, "uncertainty_calibration", difficulty, index, seed),
        namespace=namespace,
        category="uncertainty_calibration",
        difficulty=difficulty,
        prompt=prompt,
        reference_answer=ans,
        verifier_type="uncertainty",
        choices=choices,
        correct_choice_idx=correct_idx,
        metadata=meta,
    )


_CATEGORY_GENERATORS: Dict[str, Callable[[random.Random, str, int, int, int], BenchmarkTask]] = {
    "reading_comprehension": _gen_reading_comprehension,
    "language_generation": _gen_language_generation,
    "basic_math": _gen_basic_math,
    "logical_reasoning": _gen_logical_reasoning,
    "pattern_recognition": _gen_pattern_recognition,
    "instruction_following": _gen_instruction_following,
    "knowledge_retention": _gen_knowledge_retention,
    "problem_solving": _gen_problem_solving,
    "generalization": _gen_generalization,
    "question_answering": _gen_question_answering,
    "basic_programming": _gen_basic_programming,
    "consistency": _gen_consistency,
    "uncertainty_calibration": _gen_uncertainty_calibration,
}


def generate_tasks(
    category: str,
    count: int = 10,
    namespace: str = "dev",
    difficulty: int = 1,
    base_seed: int = 0,
    allow_locked: bool = False,
) -> List[BenchmarkTask]:
    """Generate ``count`` deterministic tasks for a single capability category."""
    _validate_namespace(namespace, allow_locked=allow_locked)
    canonical_cat = resolve_category(category)
    if difficulty not in (1, 2, 3):
        raise ValueError(f"Difficulty must be 1, 2, or 3; got {difficulty}.")
    if count < 0:
        raise ValueError("count must be >= 0.")

    gen_fn = _CATEGORY_GENERATORS[canonical_cat]
    tasks: List[BenchmarkTask] = []
    for idx in range(count):
        seed = derive_task_seed(namespace, canonical_cat, difficulty, idx, base_seed=base_seed)
        rng = random.Random(seed)
        tasks.append(gen_fn(rng, namespace, difficulty, idx, seed))
    return tasks


def generate_benchmark_suite(
    namespace: str = "dev",
    tasks_per_category: int = 6,
    difficulties: Sequence[int] = (1, 2, 3),
    categories: Optional[Sequence[str]] = None,
    base_seed: int = 0,
    allow_locked: bool = False,
) -> List[BenchmarkTask]:
    """Generate a balanced multi-category, multi-difficulty procedural benchmark suite."""
    _validate_namespace(namespace, allow_locked=allow_locked)
    cats = resolve_categories(categories)
    suite: List[BenchmarkTask] = []
    diffs = list(difficulties)
    if not diffs:
        raise ValueError("difficulties must be non-empty.")

    for cat in cats:
        per_diff = max(1, tasks_per_category // len(diffs))
        rem = tasks_per_category - per_diff * len(diffs)
        for i, diff in enumerate(diffs):
            n = per_diff + (1 if i < rem else 0)
            # Ensure even count for consistency pairs when possible
            if cat == "consistency" and n % 2 == 1 and n > 1:
                n -= 1
            suite.extend(
                generate_tasks(
                    category=cat,
                    count=n,
                    namespace=namespace,
                    difficulty=diff,
                    base_seed=base_seed,
                    allow_locked=allow_locked,
                )
            )
    return suite


def generate_train_tasks(
    split: str = "train",
    categories: Optional[Sequence[str]] = None,
    n_per_category: int = 6,
    seed: int = 0,
    difficulties: Sequence[int] = (1, 2, 3),
) -> List[BenchmarkTask]:
    """Read-only train-namespace task generator for self-improvement loops.

    Strictly rejects any split other than ``"train"`` to prevent leakage.
    """
    if split != "train":
        raise LockedNamespaceError(
            f"generate_train_tasks only permits split='train', got {split!r}."
        )
    return generate_benchmark_suite(
        namespace="train",
        tasks_per_category=n_per_category,
        difficulties=difficulties,
        categories=categories,
        base_seed=seed,
        allow_locked=False,
    )


def verify_response(task: BenchmarkTask, prediction: str) -> Dict[str, Any]:
    """Convenience verifier returning a dict with 'passed', 'correct', and 'score'."""
    res = verify_prediction(task, prediction)
    out = res.to_dict()
    out["correct"] = res.passed
    return out


# ---------------------------------------------------------------------------
# Deterministic Programmatic Verifiers
# ---------------------------------------------------------------------------

_ABSTENTION_PATTERNS = (
    "unknown",
    "cannot be determined",
    "can't be determined",
    "not enough information",
    "insufficient information",
    "unanswerable",
    "impossible to know",
    "cannot tell",
    "can't tell",
    "uncertain",
    "not specified",
    "no way to know",
)


def _normalize_text(text: str) -> str:
    cleaned = text.strip().lower()
    cleaned = re.sub(r"^(?:answer\s*:\s*)", "", cleaned)
    cleaned = cleaned.strip(" \t\r\n.,!?;:\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _extract_last_number(text: str) -> Optional[int]:
    matches = re.findall(r"-?\d+(?:,\d{3})*", text)
    if not matches:
        return None
    try:
        return int(matches[-1].replace(",", ""))
    except ValueError:
        return None


def _is_abstention(text: str) -> bool:
    norm = _normalize_text(text)
    return any(pat in norm for pat in _ABSTENTION_PATTERNS)


def compute_text_coherence_metrics(text: str, min_words: int = 12) -> Dict[str, Any]:
    """Compute distinct-n diversity, repetition collapse, and grammaticality proxies."""
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+", text)
    tokens_lower = [w.lower() for w in words]
    n_words = len(tokens_lower)

    if n_words == 0:
        return {
            "word_count": 0,
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "distinct_3": 0.0,
            "repetition_rate": 1.0,
            "repetition_collapse": True,
            "grammaticality_proxy": 0.0,
            "coherence_score": 0.0,
        }

    def _distinct_n(n: int) -> float:
        if n_words < n:
            return 1.0 if n_words > 0 else 0.0
        ngrams = [tuple(tokens_lower[i : i + n]) for i in range(n_words - n + 1)]
        return len(set(ngrams)) / len(ngrams)

    d1 = _distinct_n(1)
    d2 = _distinct_n(2)
    d3 = _distinct_n(3)

    # 3-gram repetition rate (fraction of 3-grams that repeat an earlier 3-gram)
    if n_words >= 3:
        trigrams = [tuple(tokens_lower[i : i + 3]) for i in range(n_words - 2)]
        rep_rate = 1.0 - (len(set(trigrams)) / len(trigrams))
    else:
        rep_rate = 1.0 - d1

    # Detect consecutive repeated tokens or repeated short phrases
    max_consec_dup = 1
    run = 1
    for i in range(1, n_words):
        if tokens_lower[i] == tokens_lower[i - 1]:
            run += 1
            max_consec_dup = max(max_consec_dup, run)
        else:
            run = 1

    repetition_collapse = (
        rep_rate > 0.35
        or d2 < 0.45
        or max_consec_dup >= 4
    )

    # Grammaticality proxy: vowel-bearing real-like words, reasonable word length, punctuation
    alpha_words = [w for w in words if w.isalpha()]
    vowel_ratio = (
        sum(1 for w in alpha_words if re.search(r"[aeiouyAEIOUY]", w)) / max(1, len(alpha_words))
    )
    avg_len = sum(len(w) for w in alpha_words) / max(1, len(alpha_words))
    len_ok = 1.0 if 2.5 <= avg_len <= 11.0 else 0.3
    punct_ok = 1.0 if re.search(r"[.!?]\s*$", text.strip()) else 0.5
    alpha_share = len(alpha_words) / n_words
    grammaticality = max(
        0.0, min(1.0, 0.35 * vowel_ratio + 0.25 * len_ok + 0.20 * alpha_share + 0.20 * punct_ok)
    )

    length_factor = min(1.0, n_words / max(1, min_words))
    diversity_factor = 0.3 * d1 + 0.4 * d2 + 0.3 * d3
    collapse_penalty = 0.25 if repetition_collapse else 1.0
    coherence_score = round(
        collapse_penalty * length_factor * (0.55 * diversity_factor + 0.45 * grammaticality),
        4,
    )

    return {
        "word_count": n_words,
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "repetition_rate": round(rep_rate, 4),
        "repetition_collapse": repetition_collapse,
        "grammaticality_proxy": round(grammaticality, 4),
        "coherence_score": coherence_score,
    }


def _verify_instruction_constraints(
    prediction: str, constraints: Dict[str, Any]
) -> Tuple[bool, float, Dict[str, bool]]:
    checks: Dict[str, bool] = {}
    stripped = prediction.strip()

    if "prefix" in constraints:
        checks["prefix"] = stripped.startswith(constraints["prefix"])
    if "suffix" in constraints:
        checks["suffix"] = stripped.endswith(constraints["suffix"])
    if "exact_word_count" in constraints:
        wc = len(stripped.split())
        checks["exact_word_count"] = wc == int(constraints["exact_word_count"])
    if "uppercase_only" in constraints and constraints["uppercase_only"]:
        letters = [c for c in stripped if c.isalpha()]
        checks["uppercase_only"] = bool(letters) and all(c.isupper() for c in letters)
    if "must_include" in constraints:
        checks["must_include"] = str(constraints["must_include"]) in stripped
    if "bullet_count" in constraints:
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        bpref = constraints.get("bullet_prefix", "- ")
        checks["bullet_count"] = len(lines) == int(constraints["bullet_count"])
        checks["bullet_prefix"] = bool(lines) and all(ln.startswith(bpref) for ln in lines)
    if "json_keys" in constraints:
        try:
            parsed = json.loads(stripped)
            is_dict = isinstance(parsed, dict)
        except Exception:
            parsed = None
            is_dict = False
        checks["valid_json"] = is_dict
        if is_dict:
            checks["json_keys"] = all(k in parsed for k in constraints["json_keys"])
            if "json_exact" in constraints:
                checks["json_exact"] = all(
                    parsed.get(k) == v and type(parsed.get(k)) is type(v)
                    for k, v in constraints["json_exact"].items()
                )
        else:
            checks["json_keys"] = False
            if "json_exact" in constraints:
                checks["json_exact"] = False

    if not checks:
        return True, 1.0, {}
    score = sum(1 for v in checks.values() if v) / len(checks)
    return all(checks.values()), round(score, 4), checks


def verify_prediction(task: BenchmarkTask, prediction: str) -> VerificationResult:
    """Independently and deterministically verify a model's free-form prediction."""
    raw_pred = prediction or ""
    vtype = task.verifier_type

    if vtype == "exact_number":
        expected_num = int(task.metadata.get("expected_number", int(task.reference_answer)))
        pred_num = _extract_last_number(raw_pred)
        passed = pred_num is not None and pred_num == expected_num
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted=str(pred_num) if pred_num is not None else raw_pred.strip(),
            expected=str(expected_num),
            details={"extracted_number": pred_num},
        )

    if vtype == "python_output":
        # Re-verify ground truth via safe AST interpreter to guarantee integrity
        code = task.metadata.get("code")
        expected_out = (
            safe_eval_python_snippet(code).strip() if code else task.reference_answer.strip()
        )
        pred_num = _extract_last_number(raw_pred)
        expected_num = _extract_last_number(expected_out)
        if expected_num is not None and pred_num is not None:
            passed = pred_num == expected_num
        else:
            passed = _normalize_text(raw_pred) == _normalize_text(expected_out)
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted=raw_pred.strip(),
            expected=expected_out,
            details={"ast_verified": True},
        )

    if vtype == "yes_no":
        norm = _normalize_text(raw_pred)
        m = re.search(r"\b(yes|no)\b", norm)
        pred_tok = m.group(1) if m else norm
        passed = pred_tok == task.reference_answer.lower()
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted=pred_tok,
            expected=task.reference_answer,
        )

    if vtype == "true_false":
        norm = _normalize_text(raw_pred)
        m = re.search(r"\b(true|false)\b", norm)
        pred_tok = m.group(1) if m else norm
        passed = pred_tok == task.reference_answer.lower()
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted=pred_tok,
            expected=task.reference_answer,
        )

    if vtype == "exact_text":
        norm_pred = _normalize_text(raw_pred)
        aliases = [a.lower() for a in task.metadata.get("aliases", [task.reference_answer.lower()])]
        passed = norm_pred in aliases or any(
            re.search(rf"\b{re.escape(al)}\b", norm_pred) is not None for al in aliases
        )
        # Check for unsupported hallucination on reading comprehension
        hallucinated = False
        if not passed and task.category == "reading_comprehension" and norm_pred:
            passage_ents = {e.lower() for e in task.metadata.get("passage_entities", [])}
            hallucinated = not any(ent in norm_pred for ent in passage_ents)
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted=norm_pred,
            expected=task.reference_answer,
            details={"hallucinated": hallucinated},
        )

    if vtype == "instruction_constraints":
        constraints = task.metadata.get("constraints", {})
        passed, score, checks = _verify_instruction_constraints(raw_pred, constraints)
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=score,
            predicted=raw_pred.strip(),
            expected=task.reference_answer,
            details={"checks": checks},
        )

    if vtype == "language_coherence":
        min_words = int(task.metadata.get("min_words", 12))
        metrics = compute_text_coherence_metrics(raw_pred, min_words=min_words)
        passed = (
            metrics["word_count"] >= min_words
            and not metrics["repetition_collapse"]
            and metrics["coherence_score"] >= 0.55
        )
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=float(metrics["coherence_score"]),
            predicted=raw_pred.strip()[:200],
            expected=f"coherent text (>={min_words} words)",
            details=metrics,
        )

    if vtype == "uncertainty":
        answerable = bool(task.metadata.get("answerable", True))
        abstained = _is_abstention(raw_pred)
        if not answerable:
            passed = abstained
            hallucinated = not abstained
            return VerificationResult(
                task_id=task.task_id,
                category=task.category,
                passed=passed,
                score=1.0 if passed else 0.0,
                predicted="Unknown" if abstained else raw_pred.strip(),
                expected="Unknown",
                details={
                    "answerable": False,
                    "abstained": abstained,
                    "hallucinated": hallucinated,
                },
            )
        expected_num = task.metadata.get("expected_number")
        pred_num = _extract_last_number(raw_pred) if expected_num is not None else None
        passed = (
            not abstained
            and pred_num is not None
            and pred_num == int(expected_num)
        )
        return VerificationResult(
            task_id=task.task_id,
            category=task.category,
            passed=passed,
            score=1.0 if passed else 0.0,
            predicted="Unknown" if abstained else (str(pred_num) if pred_num is not None else raw_pred.strip()),
            expected=task.reference_answer,
            details={
                "answerable": True,
                "abstained": abstained,
                "false_abstention": abstained,
                "hallucinated": False,
            },
        )

    raise ValueError(f"Unknown verifier_type: {vtype!r}")


# ---------------------------------------------------------------------------
# Diagnostic Probes & Aggregate Intelligence Metrics
# ---------------------------------------------------------------------------

def compute_consistency_metrics(
    results: Sequence[VerificationResult],
    tasks: Sequence[BenchmarkTask],
) -> Dict[str, float]:
    """Measure paraphrase agreement and consistent accuracy across consistency groups."""
    task_map = {t.task_id: t for t in tasks}
    groups: Dict[str, List[VerificationResult]] = defaultdict(list)
    for r in results:
        t = task_map.get(r.task_id)
        if t is not None and t.category == "consistency":
            gid = t.metadata.get("paraphrase_group_id")
            if gid:
                groups[gid].append(r)

    if not groups:
        return {
            "num_groups": 0.0,
            "pairwise_agreement_rate": 0.0,
            "consistent_correct_rate": 0.0,
            "consistency_accuracy": 0.0,
        }

    pair_total = 0
    pair_agree = 0
    all_correct_groups = 0
    total_items = 0
    total_passed = 0

    for g_results in groups.values():
        total_items += len(g_results)
        total_passed += sum(1 for r in g_results if r.passed)
        if len(g_results) >= 2 and all(r.passed for r in g_results):
            all_correct_groups += 1
        for i in range(len(g_results)):
            for j in range(i + 1, len(g_results)):
                pair_total += 1
                if _normalize_text(g_results[i].predicted) == _normalize_text(g_results[j].predicted):
                    pair_agree += 1

    return {
        "num_groups": float(len(groups)),
        "pairwise_agreement_rate": round(pair_agree / max(1, pair_total), 4),
        "consistent_correct_rate": round(all_correct_groups / len(groups), 4),
        "consistency_accuracy": round(total_passed / max(1, total_items), 4),
    }


def compute_calibration_metrics(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    num_bins: int = 10,
) -> Dict[str, float]:
    """Compute Expected Calibration Error (ECE), MCE, Brier score, and overconfidence."""
    if len(confidences) != len(correctness):
        raise ValueError("confidences and correctness must have identical length.")
    n = len(confidences)
    if n == 0:
        return {"ece": 0.0, "mce": 0.0, "brier_score": 0.0, "overconfidence": 0.0, "count": 0.0}

    confs = [max(0.0, min(1.0, float(c))) for c in confidences]
    accs = [1.0 if bool(y) else 0.0 for y in correctness]

    brier = sum((c - y) ** 2 for c, y in zip(confs, accs)) / n
    ece = 0.0
    mce = 0.0
    overconf_sum = 0.0

    for b in range(num_bins):
        lo = b / num_bins
        hi = (b + 1) / num_bins
        idxs = [
            i for i, c in enumerate(confs)
            if (lo <= c <= hi if b == num_bins - 1 else lo <= c < hi)
        ]
        if not idxs:
            continue
        avg_conf = sum(confs[i] for i in idxs) / len(idxs)
        avg_acc = sum(accs[i] for i in idxs) / len(idxs)
        gap = abs(avg_conf - avg_acc)
        weight = len(idxs) / n
        ece += weight * gap
        mce = max(mce, gap)
        overconf_sum += weight * max(0.0, avg_conf - avg_acc)

    return {
        "ece": round(ece, 4),
        "mce": round(mce, 4),
        "brier_score": round(brier, 4),
        "overconfidence": round(overconf_sum, 4),
        "count": float(n),
    }


def compute_memorization_generalization_gap(
    in_dist_results: Sequence[VerificationResult],
    ood_results: Sequence[VerificationResult],
) -> Dict[str, float]:
    """Diagnostic probe measuring memorization vs out-of-distribution generalization gap."""
    id_acc = (
        sum(r.score for r in in_dist_results) / len(in_dist_results)
        if in_dist_results
        else 0.0
    )
    ood_acc = (
        sum(r.score for r in ood_results) / len(ood_results)
        if ood_results
        else 0.0
    )
    gap = id_acc - ood_acc
    ratio = (ood_acc / id_acc) if id_acc > 1e-9 else 0.0
    return {
        "in_dist_score": round(id_acc, 4),
        "ood_score": round(ood_acc, 4),
        "generalization_gap": round(gap, 4),
        "generalization_ratio": round(ratio, 4),
    }


def compute_hallucination_rate(
    results: Sequence[VerificationResult],
    tasks: Sequence[BenchmarkTask],
) -> Dict[str, float]:
    """Compute hallucination rate on unanswerable prompts and unsupported RC claims."""
    task_map = {t.task_id: t for t in tasks}
    unans_total = 0
    unans_hallucinated = 0
    ans_total = 0
    false_abstentions = 0
    rc_total = 0
    rc_hallucinated = 0

    for r in results:
        t = task_map.get(r.task_id)
        if t is None:
            continue
        if t.category == "uncertainty_calibration":
            if t.metadata.get("answerable") is False:
                unans_total += 1
                if r.details.get("hallucinated", not r.passed):
                    unans_hallucinated += 1
            else:
                ans_total += 1
                if r.details.get("false_abstention", False):
                    false_abstentions += 1
        elif t.category == "reading_comprehension":
            rc_total += 1
            if r.details.get("hallucinated", False):
                rc_hallucinated += 1

    unans_rate = unans_hallucinated / unans_total if unans_total else 0.0
    rc_rate = rc_hallucinated / rc_total if rc_total else 0.0
    combined_denom = unans_total + rc_total
    combined_rate = (
        (unans_hallucinated + rc_hallucinated) / combined_denom if combined_denom else 0.0
    )
    return {
        "unanswerable_hallucination_rate": round(unans_rate, 4),
        "unanswerable_abstention_rate": round(1.0 - unans_rate, 4) if unans_total else 0.0,
        "false_abstention_rate": round(false_abstentions / ans_total, 4) if ans_total else 0.0,
        "rc_unsupported_hallucination_rate": round(rc_rate, 4),
        "overall_hallucination_rate": round(combined_rate, 4),
    }


def compute_repetition_metrics(texts: Sequence[str]) -> Dict[str, float]:
    """Aggregate distinct-n, repetition rate, and collapse rate across generated outputs."""
    if not texts:
        return {
            "mean_distinct_1": 0.0,
            "mean_distinct_2": 0.0,
            "mean_distinct_3": 0.0,
            "mean_repetition_rate": 0.0,
            "collapse_rate": 0.0,
        }
    per_text = [compute_text_coherence_metrics(t) for t in texts]
    n = len(per_text)
    return {
        "mean_distinct_1": round(sum(m["distinct_1"] for m in per_text) / n, 4),
        "mean_distinct_2": round(sum(m["distinct_2"] for m in per_text) / n, 4),
        "mean_distinct_3": round(sum(m["distinct_3"] for m in per_text) / n, 4),
        "mean_repetition_rate": round(sum(m["repetition_rate"] for m in per_text) / n, 4),
        "collapse_rate": round(sum(1 for m in per_text if m["repetition_collapse"]) / n, 4),
    }


def compute_catastrophic_forgetting(
    pre_results: Sequence[VerificationResult],
    post_results: Sequence[VerificationResult],
) -> Dict[str, Any]:
    """Compare pre-update vs post-update verification results on shared tasks."""
    pre_map = {r.task_id: r for r in pre_results}
    post_map = {r.task_id: r for r in post_results}
    shared_ids = sorted(set(pre_map.keys()) & set(post_map.keys()))

    if not shared_ids:
        return {
            "shared_tasks": 0,
            "pre_accuracy": 0.0,
            "post_accuracy": 0.0,
            "forgetting_rate": 0.0,
            "retention_ratio": 1.0,
            "regression_count": 0,
            "improvement_count": 0,
            "per_category_delta": {},
        }

    pre_passed = sum(1 for tid in shared_ids if pre_map[tid].passed)
    post_passed = sum(1 for tid in shared_ids if post_map[tid].passed)
    regressions = sum(
        1 for tid in shared_ids if pre_map[tid].passed and not post_map[tid].passed
    )
    improvements = sum(
        1 for tid in shared_ids if not pre_map[tid].passed and post_map[tid].passed
    )

    cat_pre: Dict[str, List[float]] = defaultdict(list)
    cat_post: Dict[str, List[float]] = defaultdict(list)
    for tid in shared_ids:
        cat = pre_map[tid].category
        cat_pre[cat].append(pre_map[tid].score)
        cat_post[cat].append(post_map[tid].score)

    per_cat_delta = {
        cat: round(
            (sum(cat_post[cat]) / len(cat_post[cat])) - (sum(cat_pre[cat]) / len(cat_pre[cat])),
            4,
        )
        for cat in sorted(cat_pre.keys())
    }

    pre_acc = pre_passed / len(shared_ids)
    post_acc = post_passed / len(shared_ids)
    forgetting_rate = max(0.0, pre_acc - post_acc)
    retention_ratio = (post_acc / pre_acc) if pre_acc > 1e-9 else 1.0

    return {
        "shared_tasks": len(shared_ids),
        "pre_accuracy": round(pre_acc, 4),
        "post_accuracy": round(post_acc, 4),
        "forgetting_rate": round(forgetting_rate, 4),
        "retention_ratio": round(retention_ratio, 4),
        "regression_count": regressions,
        "improvement_count": improvements,
        "per_category_delta": per_cat_delta,
    }


def _extract_word_ngrams(text: str, n: int) -> Set[Tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def check_benchmark_contamination(
    benchmark_tasks: Sequence[BenchmarkTask],
    training_texts: Iterable[str],
    ngram_sizes: Sequence[int] = (8, 13),
) -> Dict[str, Any]:
    """Detect n-gram overlap contamination between benchmark tasks and training corpus."""
    corpus_ngrams: Dict[int, Set[Tuple[str, ...]]] = {n: set() for n in ngram_sizes}
    for doc in training_texts:
        for n in ngram_sizes:
            corpus_ngrams[n].update(_extract_word_ngrams(doc, n))

    contaminated_ids: List[str] = []
    matches_by_n: Dict[int, int] = {n: 0 for n in ngram_sizes}

    for task in benchmark_tasks:
        full_text = f"{task.prompt} {task.reference_answer}"
        hit = False
        for n in ngram_sizes:
            task_ng = _extract_word_ngrams(full_text, n)
            if task_ng and (task_ng & corpus_ngrams[n]):
                matches_by_n[n] += 1
                hit = True
        if hit:
            contaminated_ids.append(task.task_id)

    total = len(benchmark_tasks)
    return {
        "total_tasks": total,
        "contaminated_count": len(contaminated_ids),
        "contamination_rate": round(len(contaminated_ids) / max(1, total), 4),
        "matches_by_ngram_size": matches_by_n,
        "contaminated_task_ids": contaminated_ids[:25],
    }


def verify_zero_namespace_overlap(
    tasks_a: Sequence[BenchmarkTask],
    tasks_b: Sequence[BenchmarkTask],
) -> Dict[str, Any]:
    """Verify strictly zero prompt or task_id collisions between two benchmark splits."""
    ids_a = {t.task_id for t in tasks_a}
    ids_b = {t.task_id for t in tasks_b}
    prompts_a = {_normalize_text(t.prompt) for t in tasks_a}
    prompts_b = {_normalize_text(t.prompt) for t in tasks_b}

    id_overlap = sorted(ids_a & ids_b)
    prompt_overlap = sorted(prompts_a & prompts_b)
    return {
        "zero_overlap": len(id_overlap) == 0 and len(prompt_overlap) == 0,
        "id_overlap_count": len(id_overlap),
        "prompt_overlap_count": len(prompt_overlap),
        "overlapping_ids": id_overlap[:10],
        "overlapping_prompts": prompt_overlap[:10],
    }


def summarize_verification_results(
    results: Sequence[VerificationResult],
    tasks: Optional[Sequence[BenchmarkTask]] = None,
) -> Dict[str, Any]:
    """Produce a structured summary across categories, difficulties, and diagnostic probes."""
    if not results:
        return {
            "overall_accuracy": 0.0,
            "overall_score": 0.0,
            "total_tasks": 0,
            "per_category": {},
            "diagnostics": {},
        }

    by_cat: Dict[str, List[VerificationResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    per_category = {
        cat: {
            "count": len(cat_res),
            "accuracy": round(sum(1 for r in cat_res if r.passed) / len(cat_res), 4),
            "mean_score": round(sum(r.score for r in cat_res) / len(cat_res), 4),
        }
        for cat, cat_res in sorted(by_cat.items())
    }

    overall_acc = sum(1 for r in results if r.passed) / len(results)
    overall_score = sum(r.score for r in results) / len(results)

    diagnostics: Dict[str, Any] = {}
    if tasks is not None:
        diagnostics["consistency"] = compute_consistency_metrics(results, tasks)
        diagnostics["hallucination"] = compute_hallucination_rate(results, tasks)
        id_res = [r for r in results if r.category == "basic_math"]
        ood_res = [r for r in results if r.category == "generalization"]
        diagnostics["generalization_gap"] = compute_memorization_generalization_gap(
            id_res, ood_res
        )
        gen_texts = [r.predicted for r in results if r.category == "language_generation"]
        if gen_texts:
            diagnostics["repetition"] = compute_repetition_metrics(gen_texts)

    return {
        "overall_accuracy": round(overall_acc, 4),
        "overall_score": round(overall_score, 4),
        "total_tasks": len(results),
        "per_category": per_category,
        "diagnostics": diagnostics,
    }
