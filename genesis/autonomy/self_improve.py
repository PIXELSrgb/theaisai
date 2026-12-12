"""Verified Continual Self-Improvement Pipeline for Project GENESIS.

Implements genuine, grounded weight self-improvement without model collapse or
benchmark leakage:
1. Generates candidate solutions, self-critiques, and token-level uncertainty
   estimates on procedurally generated exercises from the STRICTLY ISOLATED
   `train` seed namespace (NEVER `dev` or `locked`).
2. Verifies every candidate with deterministic external verifiers (read-only
   from `genesis.benchmark.procedural_tasks`).
3. Logs verified failure modes and builds a targeted curriculum oversampling
   weak categories using fresh `train`-namespace seeds.
4. Filters strictly for verified-correct solutions (rejecting unverified or
   hallucinated model outputs).
5. Runs continual-learning PyTorch weight updates combining:
   - Supervised loss on verified solutions
   - Experience replay loss on general training batches
   - KL-divergence regularization against the pre-update reference policy
   - Elastic Weight Consolidation (diagonal Fisher EWC) penalty
6. Measures pre- vs post-update `dev_val` loss, `dev` procedural reasoning
   accuracy, and retention probes; automatically rolls back weights if
   catastrophic forgetting or regression occurs.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis.autonomy.guardrails import GuardrailEnforcer
from genesis.autonomy.memory import ResearchMemory


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class SelfImproveConfig:
    """Hyperparameters and anti-forgetting controls for one self-improvement round."""

    namespace: str = "train"  # MUST ALWAYS remain "train" (enforced by GuardrailEnforcer)
    categories: list[str] = field(
        default_factory=lambda: [
            "math",
            "logic",
            "pattern",
            "instruction",
            "programming",
        ]
    )
    exercises_per_category: int = 8
    targeted_exercises: int = 16
    candidates_per_exercise: int = 3
    max_new_tokens: int = 48
    temperature: float = 0.7
    top_k: int = 40
    use_self_critique: bool = True
    allow_procedural_gold_fallback: bool = True
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    update_steps: int = 20
    batch_size: int = 4
    max_seq_len: int = 256
    grad_clip: float = 1.0
    replay_weight: float = 0.5
    kl_beta: float = 0.05
    ewc_lambda: float = 0.1
    fisher_batches: int = 4
    max_val_loss_regression: float = 0.05
    max_retention_drop: float = 0.05
    min_reasoning_gain: float = 0.0
    seed: int = 2026

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateAttempt:
    task_id: str
    category: str
    prompt: str
    generated_text: str
    verified_correct: bool
    verifier_score: float
    mean_logprob: float
    mean_entropy: float
    confidence: float
    critique: str = ""
    failure_mode: str | None = None
    source: str = "self_verified"  # "self_verified" | "procedural_gold_train"


@dataclass
class SelfImproveReport:
    accepted: bool
    rolled_back: bool
    reason: str
    wall_clock_sec: float
    total_exercises: int
    total_candidates: int
    verified_self_solutions: int
    procedural_gold_used: int
    failure_modes_by_category: dict[str, int]
    high_confidence_wrong_count: int
    mean_candidate_entropy: float
    update_steps_executed: int
    mean_update_loss: float
    mean_kl_penalty: float
    mean_ewc_penalty: float
    pre_metrics: dict[str, float]
    post_metrics: dict[str, float]
    deltas: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Procedural Task Bridge (Read-Only Consumer of genesis.benchmark.procedural_tasks)
# ---------------------------------------------------------------------------


@dataclass
class VerifiableExercise:
    """Normalized representation of a procedural exercise + deterministic verifier."""

    task_id: str
    category: str
    prompt: str
    expected_answer: str
    verify_fn: Callable[[str], tuple[bool, float]]
    metadata: dict[str, Any] = field(default_factory=dict)


def _fallback_train_exercises(
    category: str,
    count: int,
    seed: int,
) -> list[VerifiableExercise]:
    """Deterministic `train`-only procedural arithmetic/pattern/logic exercises.

    Used only if `genesis.benchmark.procedural_tasks` does not expose a category
    or is not yet available in isolated unit tests. Uses a dedicated offset seed
    space disjoint from dev/locked namespaces.
    """
    import random

    rng = random.Random(seed ^ 0x5A17_7EA1)
    exercises: list[VerifiableExercise] = []

    for i in range(count):
        if category in {"math", "arithmetic", "basic_math"}:
            a = rng.randint(2, 99)
            b = rng.randint(2, 99)
            op = rng.choice(["+", "-", "*"])
            ans = str(a + b if op == "+" else (a - b if op == "-" else a * b))
            prompt = f"Compute: {a} {op} {b} = "

            def _make_verifier(expected: str) -> Callable[[str], tuple[bool, float]]:
                def _verify(resp: str) -> tuple[bool, float]:
                    cleaned = resp.strip().split()[0].rstrip(".,;") if resp.strip() else ""
                    ok = cleaned == expected or expected in resp.strip().splitlines()[:1]
                    return ok, 1.0 if ok else 0.0
                return _verify

            exercises.append(
                VerifiableExercise(
                    task_id=f"train_math_{seed}_{i}",
                    category=category,
                    prompt=prompt,
                    expected_answer=ans,
                    verify_fn=_make_verifier(ans),
                )
            )
        elif category in {"pattern", "pattern_recognition", "pattern_induction"}:
            start = rng.randint(1, 20)
            step = rng.randint(2, 9)
            seq = [start + step * k for k in range(4)]
            ans = str(start + step * 4)
            prompt = f"Next number in sequence {', '.join(map(str, seq))}, "

            def _make_pat_verifier(expected: str) -> Callable[[str], tuple[bool, float]]:
                def _verify(resp: str) -> tuple[bool, float]:
                    tok = resp.strip().split()[0].rstrip(".,;") if resp.strip() else ""
                    ok = tok == expected
                    return ok, 1.0 if ok else 0.0
                return _verify

            exercises.append(
                VerifiableExercise(
                    task_id=f"train_pattern_{seed}_{i}",
                    category=category,
                    prompt=prompt,
                    expected_answer=ans,
                    verify_fn=_make_pat_verifier(ans),
                )
            )
        else:
            # Simple boolean/transitive logic exercise
            a_val = rng.choice([True, False])
            b_val = rng.choice([True, False])
            op = rng.choice(["AND", "OR"])
            res = (a_val and b_val) if op == "AND" else (a_val or b_val)
            ans = "True" if res else "False"
            prompt = f"Evaluate boolean expression: {a_val} {op} {b_val} = "

            def _make_bool_verifier(expected: str) -> Callable[[str], tuple[bool, float]]:
                def _verify(resp: str) -> tuple[bool, float]:
                    first = resp.strip().split()[0].rstrip(".,;").lower() if resp.strip() else ""
                    ok = first == expected.lower()
                    return ok, 1.0 if ok else 0.0
                return _verify

            exercises.append(
                VerifiableExercise(
                    task_id=f"train_{category}_{seed}_{i}",
                    category=category,
                    prompt=prompt,
                    expected_answer=ans,
                    verify_fn=_make_bool_verifier(ans),
                )
            )
    return exercises


def load_train_namespace_exercises(
    categories: Sequence[str],
    count_per_category: int,
    seed: int,
    guardrails: GuardrailEnforcer,
    namespace: str = "train",
) -> list[VerifiableExercise]:
    """Load procedural exercises STRICTLY from the `train` seed namespace.

    Imports read-only from `genesis.benchmark.procedural_tasks` when available.
    Raises `SplitLeakageError` if any namespace other than `train` is requested.
    """
    guardrails.assert_self_improve_namespace(namespace)

    # Attempt read-only import of benchmark's deterministic procedural task generator.
    # Supports multiple adapter signatures cleanly so benchmarker can evolve freely.
    bench_mod = None
    try:
        from genesis.benchmark import procedural_tasks as bench_mod  # type: ignore
    except Exception:
        bench_mod = None

    exercises: list[VerifiableExercise] = []
    if bench_mod is not None:
        gen_suite = getattr(bench_mod, "generate_benchmark_suite", None)
        verify_pred = getattr(bench_mod, "verify_prediction", None)
        if callable(gen_suite) and callable(verify_pred):
            try:
                raw_tasks = gen_suite(
                    namespace="train",
                    tasks_per_category=count_per_category,
                    difficulties=(1, 2),
                    categories=list(categories),
                    base_seed=seed,
                    allow_locked=False,
                )
            except Exception:
                raw_tasks = []

            for idx, item in enumerate(raw_tasks or []):
                task_id = str(getattr(item, "task_id", f"bench_train_{idx}"))
                cat = str(getattr(item, "category", "general"))
                prompt = str(getattr(item, "prompt", ""))
                expected = str(getattr(item, "reference_answer", ""))

                def _bind_verifier(task_obj: Any) -> Callable[[str], tuple[bool, float]]:
                    def _v(resp: str) -> tuple[bool, float]:
                        vr = verify_pred(task_obj, resp)
                        return bool(getattr(vr, "passed", False)), float(getattr(vr, "score", 0.0))
                    return _v

                if prompt:
                    exercises.append(
                        VerifiableExercise(
                            task_id=task_id,
                            category=cat,
                            prompt=prompt,
                            expected_answer=expected,
                            verify_fn=_bind_verifier(item),
                            metadata={
                                "source_module": "genesis.benchmark.procedural_tasks",
                                "namespace": getattr(item, "namespace", "train"),
                                "difficulty": getattr(item, "difficulty", 1),
                            },
                        )
                    )

    if not exercises:
        for cat_idx, cat in enumerate(categories):
            exercises.extend(
                _fallback_train_exercises(
                    category=cat,
                    count=count_per_category,
                    seed=seed + cat_idx * 1009,
                )
            )
    return exercises


# ---------------------------------------------------------------------------
# Model Forward / Generation / Uncertainty Helpers
# ---------------------------------------------------------------------------


def _extract_logits(model_output: Any) -> torch.Tensor:
    """Handle `(logits, loss, aux)` tuple, `(logits, loss)`, dict, or raw tensor."""
    if isinstance(model_output, torch.Tensor):
        return model_output
    if isinstance(model_output, (tuple, list)):
        return model_output[0]
    if isinstance(model_output, dict):
        return model_output["logits"]
    if hasattr(model_output, "logits"):
        return model_output.logits
    raise TypeError(f"Unsupported model output type: {type(model_output).__name__}")


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    ids = tokenizer.encode(text)
    if hasattr(ids, "ids"):
        return list(ids.ids)
    return [int(x) for x in ids]


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    return str(tokenizer.decode(list(ids)))


@torch.no_grad()
def generate_with_uncertainty(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 32,
    temperature: float = 0.7,
    top_k: int = 40,
    max_seq_len: int = 256,
    generator: torch.Generator | None = None,
) -> tuple[str, float, float, float]:
    """Generate a continuation and compute real mean logprob, entropy, and confidence."""
    model.eval()
    prompt_ids = _encode_text(tokenizer, prompt)
    if not prompt_ids:
        prompt_ids = [1]
    if len(prompt_ids) >= max_seq_len:
        prompt_ids = prompt_ids[-(max_seq_len - 1) :]

    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None and hasattr(tokenizer, "token_to_id"):
        eos_id = tokenizer.token_to_id("<|eos|>")

    ctx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated_ids: list[int] = []
    logprobs: list[float] = []
    entropies: list[float] = []

    for _ in range(max_new_tokens):
        if ctx.size(1) > max_seq_len:
            ctx_in = ctx[:, -max_seq_len:]
        else:
            ctx_in = ctx
        logits = _extract_logits(model(ctx_in))
        next_logits = logits[:, -1, :].float()

        probs_full = F.softmax(next_logits, dim=-1)
        log_probs_full = F.log_softmax(next_logits, dim=-1)
        entropy = -(probs_full * log_probs_full).sum(dim=-1).item()
        entropies.append(float(entropy))

        if temperature <= 0.0:
            next_id = int(torch.argmax(next_logits, dim=-1).item())
        else:
            scaled = next_logits / max(temperature, 1e-4)
            if top_k > 0 and top_k < scaled.size(-1):
                vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                thresh = vals[:, -1].unsqueeze(-1)
                scaled = torch.where(scaled < thresh, torch.full_like(scaled, -float("inf")), scaled)
            sample_probs = F.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(sample_probs, num_samples=1, generator=generator).item())

        chosen_lp = float(log_probs_full[0, next_id].item())
        logprobs.append(chosen_lp)
        generated_ids.append(next_id)

        if eos_id is not None and next_id == eos_id:
            break
        next_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
        ctx = torch.cat([ctx, next_tok], dim=1)

    text = _decode_ids(tokenizer, generated_ids)
    mean_lp = sum(logprobs) / max(1, len(logprobs))
    mean_ent = sum(entropies) / max(1, len(entropies))
    # Confidence proxy in (0, 1]: geometric mean token probability exp(mean_logprob)
    confidence = float(math.exp(max(-20.0, min(0.0, mean_lp))))
    return text, mean_lp, mean_ent, confidence


# ---------------------------------------------------------------------------
# EWC Fisher & Anti-Forgetting Continual Learning Engine
# ---------------------------------------------------------------------------


def compute_diagonal_fisher(
    model: nn.Module,
    replay_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    max_batches: int = 4,
) -> dict[str, torch.Tensor]:
    """Estimate empirical diagonal Fisher information on replay batches for EWC."""
    fisher: dict[str, torch.Tensor] = {
        name: torch.zeros_like(param, device=device, dtype=torch.float32)
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not replay_batches:
        return fisher

    model.eval()
    count = 0
    for x, y in replay_batches[:max_batches]:
        x = x.to(device)
        y = y.to(device)
        model.zero_grad(set_to_none=True)
        logits = _extract_logits(model(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.detach().float().pow(2)
        count += 1

    if count > 0:
        for name in fisher:
            fisher[name] /= float(count)
    model.zero_grad(set_to_none=True)
    return fisher


def _build_token_batches(
    texts: Sequence[str],
    tokenizer: Any,
    batch_size: int,
    max_seq_len: int,
    pad_id: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Tokenize verified solution texts into `(input_ids, target_ids, loss_mask)` batches."""
    encoded_seqs: list[list[int]] = []
    for text in texts:
        ids = _encode_text(tokenizer, text)
        if len(ids) >= 2:
            encoded_seqs.append(ids[: max_seq_len + 1])

    if not encoded_seqs:
        return []

    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for start in range(0, len(encoded_seqs), batch_size):
        chunk = encoded_seqs[start : start + batch_size]
        seq_len = max(len(s) - 1 for s in chunk)
        seq_len = max(1, min(seq_len, max_seq_len))
        x = torch.full((len(chunk), seq_len), pad_id, dtype=torch.long)
        y = torch.full((len(chunk), seq_len), -100, dtype=torch.long)
        mask = torch.zeros((len(chunk), seq_len), dtype=torch.float32)
        for row_idx, seq in enumerate(chunk):
            usable = min(len(seq) - 1, seq_len)
            x[row_idx, :usable] = torch.tensor(seq[:usable], dtype=torch.long)
            y[row_idx, :usable] = torch.tensor(seq[1 : usable + 1], dtype=torch.long)
            mask[row_idx, :usable] = 1.0
        batches.append((x, y, mask))
    return batches


class VerifiedSelfImprover:
    """Runs verified continual self-improvement with rollback safety."""

    def __init__(
        self,
        guardrails: GuardrailEnforcer,
        memory: ResearchMemory | None = None,
        config: SelfImproveConfig | None = None,
    ) -> None:
        self.guardrails = guardrails
        self.memory = memory
        self.config = config or SelfImproveConfig()
        # Enforce strict train-only namespace at construction time
        self.guardrails.assert_self_improve_namespace(self.config.namespace)

    def _collect_attempts(
        self,
        model: nn.Module,
        tokenizer: Any,
        exercises: Sequence[VerifiableExercise],
        device: torch.device,
        rng_seed: int,
    ) -> list[CandidateAttempt]:
        gen = torch.Generator(device=device.type if device.type != "mps" else "cpu")
        gen.manual_seed(rng_seed)

        attempts: list[CandidateAttempt] = []
        for ex in exercises:
            self.guardrails.check_emergency_stop()
            for k in range(self.config.candidates_per_exercise):
                temp = 0.0 if k == 0 else self.config.temperature
                text, mean_lp, mean_ent, conf = generate_with_uncertainty(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=ex.prompt,
                    device=device,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=temp,
                    top_k=self.config.top_k,
                    max_seq_len=self.config.max_seq_len,
                    generator=gen,
                )
                ok, score = ex.verify_fn(text)
                critique = ""
                if self.config.use_self_critique and not ok:
                    critique_prompt = f"{ex.prompt}{text}\nCheck answer: "
                    critique, _, _, _ = generate_with_uncertainty(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=critique_prompt,
                        device=device,
                        max_new_tokens=min(24, self.config.max_new_tokens),
                        temperature=0.0,
                        top_k=self.config.top_k,
                        max_seq_len=self.config.max_seq_len,
                        generator=gen,
                    )

                failure_mode = None
                if not ok:
                    if not text.strip():
                        failure_mode = "empty_output"
                    elif conf >= 0.7:
                        failure_mode = "high_confidence_wrong"
                    else:
                        failure_mode = "incorrect_reasoning"

                attempts.append(
                    CandidateAttempt(
                        task_id=ex.task_id,
                        category=ex.category,
                        prompt=ex.prompt,
                        generated_text=text,
                        verified_correct=bool(ok),
                        verifier_score=float(score),
                        mean_logprob=float(mean_lp),
                        mean_entropy=float(mean_ent),
                        confidence=float(conf),
                        critique=critique,
                        failure_mode=failure_mode,
                        source="self_verified",
                    )
                )
        return attempts

    def run_round(
        self,
        model: nn.Module,
        tokenizer: Any,
        eval_dev_fn: Callable[[nn.Module], Mapping[str, float]],
        replay_batches: Sequence[tuple[torch.Tensor, torch.Tensor]],
        device: torch.device | str = "cpu",
        round_index: int = 0,
    ) -> SelfImproveReport:
        """Execute one complete verified self-improvement round with pre/post `dev_val` check.

        `eval_dev_fn(model)` MUST evaluate strictly on `dev_val` + retention probes
        (NEVER `locked_eval`) and return a dict containing at least `dev_val_loss`
        and optionally `dev_reasoning_acc` and `retention_score`.
        """
        t0 = time.monotonic()
        self.guardrails.assert_self_improve_namespace(self.config.namespace)
        self.guardrails.check_emergency_stop()
        self.guardrails.verify_protected_integrity()

        dev = torch.device(device)
        model.to(dev)

        # 1. Measure pre-update `dev_val` & retention probes
        pre_metrics = {k: float(v) for k, v in eval_dev_fn(model).items()}

        # Snapshot weights for KL reference, EWC anchor, and atomic rollback
        pre_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ref_model = copy.deepcopy(model).to(dev)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        # 2. Load initial `train`-namespace procedural exercises
        round_seed = self.config.seed + round_index * 9973
        initial_exercises = load_train_namespace_exercises(
            categories=self.config.categories,
            count_per_category=self.config.exercises_per_category,
            seed=round_seed,
            guardrails=self.guardrails,
            namespace=self.config.namespace,
        )

        # 3. Generate candidates, uncertainty estimates, critiques & externally verify
        attempts = self._collect_attempts(model, tokenizer, initial_exercises, dev, rng_seed=round_seed)

        failure_by_cat: dict[str, int] = {}
        for att in attempts:
            if not att.verified_correct:
                failure_by_cat[att.category] = failure_by_cat.get(att.category, 0) + 1

        # 4. Targeted curriculum oversampling weakest verifiable categories (train namespace ONLY)
        targeted_exercises: list[VerifiableExercise] = []
        if failure_by_cat and self.config.targeted_exercises > 0:
            weak_cats = sorted(failure_by_cat.keys(), key=lambda c: failure_by_cat[c], reverse=True)
            per_cat = max(1, self.config.targeted_exercises // len(weak_cats))
            targeted_exercises = load_train_namespace_exercises(
                categories=weak_cats,
                count_per_category=per_cat,
                seed=round_seed + 50021,
                guardrails=self.guardrails,
                namespace=self.config.namespace,
            )
            attempts.extend(
                self._collect_attempts(
                    model, tokenizer, targeted_exercises, dev, rng_seed=round_seed + 50021
                )
            )

        all_exercises = initial_exercises + targeted_exercises

        # 5. Strictly filter for externally verified-correct training samples
        verified_texts: list[str] = []
        verified_task_ids: set[str] = set()
        verified_self_count = 0
        for att in attempts:
            if att.verified_correct:
                verified_texts.append(f"{att.prompt}{att.generated_text.strip()}")
                verified_task_ids.add(att.task_id)
                verified_self_count += 1

        gold_used = 0
        if self.config.allow_procedural_gold_fallback:
            # For train-namespace exercises where the model found zero verified solutions,
            # use the deterministic procedural generator's canonical solution so small
            # models can bootstrap without ever training on hallucinated outputs.
            for ex in all_exercises:
                if ex.task_id not in verified_task_ids and ex.expected_answer:
                    ok_gold, _ = ex.verify_fn(ex.expected_answer)
                    if ok_gold:
                        verified_texts.append(f"{ex.prompt}{ex.expected_answer}")
                        gold_used += 1

        high_conf_wrong = sum(1 for a in attempts if a.failure_mode == "high_confidence_wrong")
        mean_entropy = (
            sum(a.mean_entropy for a in attempts) / max(1, len(attempts))
        )

        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        verified_batches = _build_token_batches(
            texts=verified_texts,
            tokenizer=tokenizer,
            batch_size=self.config.batch_size,
            max_seq_len=self.config.max_seq_len,
            pad_id=pad_id,
        )

        if not verified_batches:
            elapsed = time.monotonic() - t0
            return SelfImproveReport(
                accepted=False,
                rolled_back=False,
                reason="zero_verified_training_samples",
                wall_clock_sec=elapsed,
                total_exercises=len(all_exercises),
                total_candidates=len(attempts),
                verified_self_solutions=0,
                procedural_gold_used=0,
                failure_modes_by_category=failure_by_cat,
                high_confidence_wrong_count=high_conf_wrong,
                mean_candidate_entropy=mean_entropy,
                update_steps_executed=0,
                mean_update_loss=0.0,
                mean_kl_penalty=0.0,
                mean_ewc_penalty=0.0,
                pre_metrics=pre_metrics,
                post_metrics=dict(pre_metrics),
                deltas={k: 0.0 for k in pre_metrics},
            )

        # 6. Compute diagonal Fisher for EWC on replay distribution
        fisher = (
            compute_diagonal_fisher(
                model=model,
                replay_batches=replay_batches,
                device=dev,
                max_batches=self.config.fisher_batches,
            )
            if self.config.ewc_lambda > 0.0 and replay_batches
            else {}
        )
        anchor_params = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        # 7. Continual-learning weight update with Replay + KL + EWC
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        model.train()

        total_loss_acc = 0.0
        total_kl_acc = 0.0
        total_ewc_acc = 0.0
        steps_done = 0

        for step in range(self.config.update_steps):
            self.guardrails.check_run_tick(time.monotonic() - t0)
            vx, vy, vmask = verified_batches[step % len(verified_batches)]
            vx = vx.to(dev)
            vy = vy.to(dev)
            vmask = vmask.to(dev)

            optimizer.zero_grad(set_to_none=True)
            v_logits = _extract_logits(model(vx))
            ce_loss = F.cross_entropy(
                v_logits.reshape(-1, v_logits.size(-1)),
                vy.reshape(-1),
                ignore_index=-100,
            )
            loss = ce_loss

            # KL regularization against frozen pre-update reference model
            kl_val = torch.tensor(0.0, device=dev)
            if self.config.kl_beta > 0.0:
                with torch.no_grad():
                    ref_logits = _extract_logits(ref_model(vx))
                p_ref = F.softmax(ref_logits.float(), dim=-1)
                log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
                log_p_cur = F.log_softmax(v_logits.float(), dim=-1)
                tok_kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1)
                kl_val = (tok_kl * vmask).sum() / vmask.sum().clamp_min(1.0)
                loss = loss + self.config.kl_beta * kl_val

            # Experience replay loss to prevent distribution collapse / forgetting
            if self.config.replay_weight > 0.0 and replay_batches:
                rx, ry = replay_batches[step % len(replay_batches)]
                rx = rx.to(dev)
                ry = ry.to(dev)
                r_logits = _extract_logits(model(rx))
                r_loss = F.cross_entropy(r_logits.reshape(-1, r_logits.size(-1)), ry.reshape(-1))
                loss = loss + self.config.replay_weight * r_loss

            # EWC quadratic penalty around pre-update weights
            ewc_val = torch.tensor(0.0, device=dev)
            if self.config.ewc_lambda > 0.0 and fisher:
                pen = torch.tensor(0.0, device=dev)
                for name, param in model.named_parameters():
                    if name in fisher and param.requires_grad:
                        pen = pen + (fisher[name] * (param - anchor_params[name]).pow(2)).sum()
                ewc_val = 0.5 * pen
                loss = loss + self.config.ewc_lambda * ewc_val

            if not torch.isfinite(loss):
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.grad_clip)
            optimizer.step()

            total_loss_acc += float(loss.detach().item())
            total_kl_acc += float(kl_val.detach().item())
            total_ewc_acc += float(ewc_val.detach().item())
            steps_done += 1

        # 8. Measure post-update `dev_val` & retention probes
        post_metrics = {k: float(v) for k, v in eval_dev_fn(model).items()}
        deltas = {
            k: post_metrics[k] - pre_metrics.get(k, 0.0)
            for k in post_metrics
        }

        # 9. Acceptance / Rollback Verification
        pre_val = pre_metrics.get("dev_val_loss", float("inf"))
        post_val = post_metrics.get("dev_val_loss", float("inf"))
        pre_reason = pre_metrics.get("dev_reasoning_acc", 0.0)
        post_reason = post_metrics.get("dev_reasoning_acc", 0.0)
        pre_ret = pre_metrics.get("retention_score", 1.0)
        post_ret = post_metrics.get("retention_score", 1.0)

        val_regressed = (
            math.isnan(post_val)
            or math.isinf(post_val)
            or (post_val - pre_val) > self.config.max_val_loss_regression
        )
        forgetting_detected = (pre_ret - post_ret) > self.config.max_retention_drop
        reasoning_improved = (post_reason - pre_reason) > self.config.min_reasoning_gain
        val_improved = post_val < pre_val

        accepted = (not val_regressed) and (not forgetting_detected) and (reasoning_improved or val_improved)
        rolled_back = False

        if not accepted:
            model.load_state_dict({k: v.to(dev) for k, v in pre_state_cpu.items()})
            rolled_back = True
            reasons: list[str] = []
            if val_regressed:
                reasons.append("val_loss_regression")
            if forgetting_detected:
                reasons.append("catastrophic_forgetting")
            if not (reasoning_improved or val_improved):
                reasons.append("no_verified_dev_improvement")
            reason = ",".join(reasons)
        else:
            reason = "verified_dev_improvement_without_forgetting"

        elapsed = time.monotonic() - t0
        report = SelfImproveReport(
            accepted=accepted,
            rolled_back=rolled_back,
            reason=reason,
            wall_clock_sec=elapsed,
            total_exercises=len(all_exercises),
            total_candidates=len(attempts),
            verified_self_solutions=verified_self_count,
            procedural_gold_used=gold_used,
            failure_modes_by_category=failure_by_cat,
            high_confidence_wrong_count=high_conf_wrong,
            mean_candidate_entropy=mean_entropy,
            update_steps_executed=steps_done,
            mean_update_loss=total_loss_acc / max(1, steps_done),
            mean_kl_penalty=total_kl_acc / max(1, steps_done),
            mean_ewc_penalty=total_ewc_acc / max(1, steps_done),
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            deltas=deltas,
        )

        # Record outcome to persistent ResearchMemory if attached
        if self.memory is not None:
            if accepted:
                self.memory.record_accepted_improvement(
                    experiment_id=f"self_improve_r{round_index}",
                    hypothesis_id=f"self_improve_r{round_index}",
                    description="Verified continual self-improvement round (replay+KL+EWC)",
                    category="self_improvement",
                    mutation_spec=self.config.to_dict(),
                    metrics_before=pre_metrics,
                    metrics_after=post_metrics,
                )
            else:
                tags = reason.split(",")
                self.memory.record_rejected_hypothesis(
                    hypothesis_id=f"self_improve_r{round_index}",
                    category="self_improvement",
                    description=f"Self-improvement round {round_index} rolled back",
                    mutation_spec=self.config.to_dict(),
                    root_cause_tags=tags,
                    details=f"Pre={pre_metrics}, Post={post_metrics}",
                )
        return report
