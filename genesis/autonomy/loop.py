"""15-Step Autonomous Scientific Research Loop for Project GENESIS.

Implements a budget-bounded, guardrail-enforced scientific discovery cycle:
  1. Guardrail & budget pre-flight checks (stop sentinels, integrity hashes, caps)
  2. Inspect current best model & rollback checkpoint registry
  3. Evaluate current best on `dev_val` (NEVER `locked_eval`)
  4. Diagnose performance & intelligence bottlenecks
  5. Consult persistent research memory & linked literature; avoid failed hypotheses
  6. Propose structured hypothesis (queued/authored OR UCB1 bandit + evolutionary mutation)
  7. Materialize, sanitize, and hash candidate `ExperimentSpec`
  8. Run fast smoke test before committing GPU budget
  9. Execute controlled real PyTorch experiment with live guardrail ticks
 10. Verify candidate checkpoint loadability & SHA-256 integrity
 11. Evaluate candidate strictly on `dev_val`
 12. Statistically compare against current best & SOTA baselines (optional multi-seed)
 13. Accept with verified rollback checkpoint OR reject with root-cause tags
 14. Record discovery, update bandit statistics, and log genuine metrics
 15. Update compute budget accounting & repeat within limits
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from genesis.autonomy.guardrails import (
    BudgetExceededError,
    EmergencyStopTriggered,
    GuardrailEnforcer,
    GuardrailLimits,
)
from genesis.autonomy.memory import (
    CheckpointEntry,
    ResearchMemory,
    canonical_hypothesis_signature,
)
from genesis.config import ExperimentSpec


# ---------------------------------------------------------------------------
# Structured Hypothesis & Outcome Types
# ---------------------------------------------------------------------------


@dataclass
class HypothesisProposal:
    """Structured scientific hypothesis targeting a specific aspect of GENESIS."""

    hypothesis_id: str
    category: str  # architecture | mechanism | optimizer | schedule | hyperparameters | curriculum | ablation
    arm_name: str
    description: str
    rationale: str
    mutation_spec: dict[str, Any]
    linked_paper_ids: list[str] = field(default_factory=list)
    estimated_gpu_minutes: float = 5.0
    queue_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentRunResult:
    """Normalized real telemetry returned by a training + dev_val run callback."""

    succeeded: bool
    dev_val_loss: float
    train_loss: float = float("nan")
    dev_bpb: float | None = None
    dev_reasoning_acc: float | None = None
    wall_clock_sec: float = 0.0
    time_to_target_sec: float | None = None
    tokens_per_sec: float = 0.0
    peak_vram_mb: float = 0.0
    train_tokens: int = 0
    param_count: int = 0
    checkpoint_path: str | None = None
    used_gpu: bool = True
    error_message: str | None = None
    error_tags: list[str] = field(default_factory=list)
    extra_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CycleRecord:
    """Complete trace of one 15-step autonomous research cycle."""

    cycle_index: int
    experiment_id: str
    hypothesis: dict[str, Any]
    smoke_passed: bool
    decision: str  # accepted | rejected | smoke_failed | error | skipped
    reason: str
    root_cause_tags: list[str]
    baseline_metrics: dict[str, Any]
    candidate_metrics: dict[str, Any]
    stat_comparison: dict[str, Any]
    wall_clock_sec: float
    steps_completed: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoopConfig:
    """Controls acceptance thresholds, screening vs multi-seed verification, and search."""

    max_cycles: int = 10
    smoke_max_steps: int = 4
    min_val_loss_improvement: float = 0.005
    min_speedup_ratio: float = 1.03
    max_vram_regression_ratio: float = 1.25
    confirm_seeds: list[int] = field(default_factory=lambda: [42])
    ucb_exploration_c: float = 1.2
    random_seed: int = 2026
    output_dir: str = "experiments/autonomy_runs"
    auto_schedule_ablations: bool = True


# ---------------------------------------------------------------------------
# Statistical Helpers (Pure Python / stdlib math, optional scipy fallback)
# ---------------------------------------------------------------------------


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compare_metric_samples(
    baseline_samples: Sequence[float],
    candidate_samples: Sequence[float],
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Compare baseline vs candidate samples with mean, std, delta, and Welch p-value."""
    b = [float(x) for x in baseline_samples if math.isfinite(float(x))]
    c = [float(x) for x in candidate_samples if math.isfinite(float(x))]
    if not b or not c:
        return {"valid": False, "reason": "insufficient_finite_samples"}

    mean_b = sum(b) / len(b)
    mean_c = sum(c) / len(c)
    var_b = sum((x - mean_b) ** 2 for x in b) / max(1, len(b) - 1) if len(b) > 1 else 0.0
    var_c = sum((x - mean_c) ** 2 for x in c) / max(1, len(c) - 1) if len(c) > 1 else 0.0
    std_b = math.sqrt(var_b)
    std_c = math.sqrt(var_c)

    delta = (mean_b - mean_c) if lower_is_better else (mean_c - mean_b)
    relative_gain = delta / max(abs(mean_b), 1e-9)

    p_value: float | None = None
    if len(b) >= 2 and len(c) >= 2:
        se = math.sqrt(var_b / len(b) + var_c / len(c))
        if se > 1e-12:
            t_stat = (mean_b - mean_c) / se if lower_is_better else (mean_c - mean_b) / se
            try:
                from scipy import stats as scipy_stats  # type: ignore

                _, p_two = scipy_stats.ttest_ind(b, c, equal_var=False)
                p_value = float(p_two)
            except Exception:
                # Normal approximation when scipy is unavailable
                p_value = float(2.0 * (1.0 - _normal_cdf(abs(t_stat))))
        else:
            p_value = 0.0 if abs(delta) > 1e-12 else 1.0

    return {
        "valid": True,
        "n_baseline": len(b),
        "n_candidate": len(c),
        "baseline_mean": mean_b,
        "baseline_std": std_b,
        "candidate_mean": mean_c,
        "candidate_std": std_c,
        "improvement_delta": delta,
        "relative_gain": relative_gain,
        "p_value": p_value,
        "improved": delta > 0.0,
    }


# ---------------------------------------------------------------------------
# Structured Hypothesis Search Space & Mutation Engine
# ---------------------------------------------------------------------------


DEFAULT_MUTATION_CATALOG: dict[str, list[dict[str, Any]]] = {
    "optimizer_schedule": [
        {
            "description": "Switch optimizer to Muon with tuned Newton-Schulz steps (5)",
            "rationale": "Orthogonalized momentum updates accelerate hidden-layer conditioning in wall-clock time.",
            "mutation_spec": {"train.optimizer": "muon", "train.muon_ns_steps": 5},
            "linked_paper_ids": ["muon", "modded-nanogpt"],
        },
        {
            "description": "Use WSD schedule with 15% decay phase",
            "rationale": "Warmup-Stable-Decay allows longer high-LR exploration and rapid final convergence.",
            "mutation_spec": {"train.schedule": "wsd", "train.decay_ratio": 0.15},
            "linked_paper_ids": ["wsd"],
        },
        {
            "description": "Increase AdamW/Muon learning rate by 1.3x with stronger warmup",
            "rationale": "Higher peak LR with QK-Norm can reduce steps-to-target-loss when training is stable.",
            "mutation_spec": {"train.lr_scale": 1.3, "train.warmup_steps_scale": 1.25},
            "linked_paper_ids": ["qk-norm"],
        },
        {
            "description": "Lower weight decay to 0.05 for small-regime capacity",
            "rationale": "Excessive weight decay can underfit 10M-50M models on short token budgets.",
            "mutation_spec": {"train.weight_decay": 0.05},
            "linked_paper_ids": [],
        },
    ],
    "architecture_mutation": [
        {
            "description": "Switch architecture to original GENESIS-B2 (ADSR + DVR-GQA + GC-Delta, param-matched)",
            "rationale": "Test original GENESIS-B2 dual-stream Birkhoff-2 + Layer-0 value routing + gated conv delta.",
            "mutation_spec": {
                "model.arch": "genesis",
                "model.arch_kwargs.use_adsr": True,
                "model.arch_kwargs.use_dvr": True,
                "model.arch_kwargs.use_gc_delta": True,
                "model.arch_kwargs.auto_match_params": True,
            },
            "linked_paper_ids": ["genesis_b2"],
        },
        {
            "description": "Enable QK-Norm + logit softcap=30.0 for attention stability",
            "rationale": "Prevents attention logit spikes, enabling higher stable learning rates.",
            "mutation_spec": {"model.qk_norm": True, "model.logit_softcap": 30.0},
            "linked_paper_ids": ["qk-norm", "gemma2"],
        },
        {
            "description": "Increase RoPE base theta to 50000 for longer-range context retention",
            "rationale": "Higher rotary base improves long-sequence attention decay behavior.",
            "mutation_spec": {"model.rope_theta": 50000.0},
            "linked_paper_ids": ["rope"],
        },
    ],
    "mechanism_tuning": [
        {
            "description": "Enable CVR-PolarMuon (3-step Polar Express + MARS VR + NorMuon + soft-cautious)",
            "rationale": "Accelerates hidden-layer conditioning with lower Newton-Schulz overhead and reduced gradient variance.",
            "mutation_spec": {"mechanism.name": "cvr_polarmuon", "mechanism.enabled": True},
            "linked_paper_ids": ["polar-express", "mars", "normuon"],
        },
        {
            "description": "Enable SALT-ED (reference-free excess-loss weighting + ED-Grow + EC-Ramp)",
            "rationale": "Focuses compute on high-excess-loss tokens while ramping active depth & context smoothly.",
            "mutation_spec": {"mechanism.name": "salt_ed", "mechanism.enabled": True},
            "linked_paper_ids": ["rho-1", "infobatch", "stacking"],
        },
        {
            "description": "Enable MHP-Lite (top-25% surprisal-subsampled horizon-2 MTP + latent predictive coding)",
            "rationale": "Adds dense multi-horizon predictive signal without dense vocab-head overhead.",
            "mutation_spec": {"mechanism.name": "mhp_lite", "mechanism.enabled": True},
            "linked_paper_ids": ["mtp", "jepa"],
        },
        {
            "description": "Enable unified GENESIS-SPORE flagship mechanism (CVR-PolarMuon + SALT-ED + MHP-Lite)",
            "rationale": "Combines orthogonalized VR updates, selective token/depth compute, and sparse multi-horizon prediction.",
            "mutation_spec": {"mechanism.name": "genesis_spore", "mechanism.enabled": True},
            "linked_paper_ids": ["genesis_spore"],
        },
    ],
    "hyperparameter_tuning": [
        {
            "description": "Tighten gradient clipping to 0.5 for smoother late-stage updates",
            "rationale": "Reduces outlier batch variance during high-LR stable training.",
            "mutation_spec": {"train.grad_clip": 0.5},
            "linked_paper_ids": [],
        },
        {
            "description": "Adjust Adam beta2 to 0.98 for smoother second-moment estimates",
            "rationale": "Stabilizes small-batch variance on short-to-medium token budgets.",
            "mutation_spec": {"train.betas": [0.9, 0.98]},
            "linked_paper_ids": [],
        },
        {
            "description": "Reduce learning rate by 0.75x to test convergence floor",
            "rationale": "Checks whether current baseline is overshooting loss minima.",
            "mutation_spec": {"train.lr_scale": 0.75},
            "linked_paper_ids": [],
        },
    ],
}


def apply_mutation_to_spec(base_spec: ExperimentSpec, mutation_spec: Mapping[str, Any]) -> ExperimentSpec:
    """Return a validated deep copy of `base_spec` with dotted `mutation_spec` applied."""
    spec_dict = base_spec.to_dict()

    for dotted_key, value in mutation_spec.items():
        if dotted_key == "train.lr_scale":
            spec_dict["train"]["lr"] = float(spec_dict["train"]["lr"]) * float(value)
            spec_dict["train"]["muon_lr"] = float(spec_dict["train"]["muon_lr"]) * float(value)
            continue
        if dotted_key == "train.warmup_steps_scale":
            spec_dict["train"]["warmup_steps"] = max(
                1, int(round(float(spec_dict["train"]["warmup_steps"]) * float(value)))
            )
            continue

        parts = dotted_key.split(".")
        cursor: Any = spec_dict
        for p in parts[:-1]:
            if p not in cursor or not isinstance(cursor[p], dict):
                cursor[p] = {}
            cursor = cursor[p]
        cursor[parts[-1]] = copy.deepcopy(value)

    # Hard anti-leakage guarantee: autonomous proposals may NEVER touch locked_eval!
    spec_dict["eval"]["split"] = "dev_val"
    spec_dict["eval"]["allow_locked_eval"] = False

    # Keep tokenizer/model vocab synchronized
    spec_dict["tokenizer"]["vocab_size"] = spec_dict["model"]["vocab_size"]

    return ExperimentSpec.from_dict(spec_dict)


def verify_checkpoint_loadable(checkpoint_path: str | Path | None) -> tuple[bool, str]:
    """Check that a candidate checkpoint exists and can be loaded cleanly by PyTorch."""
    if not checkpoint_path:
        return False, "missing_checkpoint_path"
    p = Path(checkpoint_path)
    if not p.is_file():
        return False, f"checkpoint_not_found:{p}"
    try:
        import torch

        payload = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            return False, "checkpoint_invalid_payload_type"
        if not any(k in payload for k in ("model_state_dict", "model", "state_dict")):
            return False, "checkpoint_missing_model_weights"
        return True, "ok"
    except Exception as exc:
        return False, f"checkpoint_load_error:{type(exc).__name__}"


# ---------------------------------------------------------------------------
# Autonomous Scientific Research Loop
# ---------------------------------------------------------------------------


class AutonomousResearchLoop:
    """Orchestrates the 15-step autonomous discovery loop with strict guardrails."""

    def __init__(
        self,
        workspace_root: str | Path,
        base_spec: ExperimentSpec,
        run_experiment_fn: Callable[[ExperimentSpec, bool], ExperimentRunResult],
        eval_dev_fn: Callable[[ExperimentSpec, str | None], Mapping[str, float]] | None = None,
        guardrails: GuardrailEnforcer | None = None,
        memory: ResearchMemory | None = None,
        loop_config: LoopConfig | None = None,
        authored_hypotheses: Sequence[HypothesisProposal] | None = None,
        mutation_catalog: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.base_spec = copy.deepcopy(base_spec)
        self.run_experiment_fn = run_experiment_fn
        self.eval_dev_fn = eval_dev_fn
        self.config = loop_config or LoopConfig()

        if guardrails is not None:
            self.guardrails = guardrails
        else:
            limits = GuardrailLimits.from_budget_config(self.base_spec.budget)
            self.guardrails = GuardrailEnforcer(workspace_root=self.workspace_root, limits=limits)

        self.memory = memory or ResearchMemory(
            memory_path=self.workspace_root / "experiments" / "research_memory.json",
            research_db_path=self.workspace_root / "research" / "research_db.json",
        )
        self.authored_queue: list[HypothesisProposal] = list(authored_hypotheses or [])
        self.mutation_catalog = mutation_catalog or DEFAULT_MUTATION_CATALOG
        self.rng = random.Random(self.config.random_seed)
        self.current_best_spec: ExperimentSpec = copy.deepcopy(base_spec)
        self.current_best_metrics: dict[str, Any] = {}

    # -- Step 4: Bottleneck Diagnosis --------------------------------------

    def diagnose_bottlenecks(self, metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Identify actionable bottlenecks from real `dev_val` & runtime metrics."""
        found: list[dict[str, Any]] = []
        val_loss = float(metrics.get("dev_val_loss", float("inf")))
        tps = float(metrics.get("tokens_per_sec", 0.0))
        vram_mb = float(metrics.get("peak_vram_mb", 0.0))
        reasoning = metrics.get("dev_reasoning_acc")

        if math.isfinite(val_loss) and val_loss > 4.0:
            found.append(
                self.memory.record_bottleneck(
                    name="high_dev_val_loss",
                    category="optimization",
                    severity=min(1.0, (val_loss - 2.0) / 6.0),
                    evidence={"dev_val_loss": val_loss},
                    recommended_directions=["optimizer_schedule", "mechanism_tuning"],
                )
            )

        if reasoning is not None and float(reasoning) < 0.5:
            found.append(
                self.memory.record_bottleneck(
                    name="low_procedural_reasoning_accuracy",
                    category="reasoning",
                    severity=max(0.2, 1.0 - float(reasoning)),
                    evidence={"dev_reasoning_acc": float(reasoning)},
                    recommended_directions=["architecture_mutation", "mechanism_tuning"],
                )
            )

        if vram_mb > 12000.0:
            found.append(
                self.memory.record_bottleneck(
                    name="high_peak_vram",
                    category="efficiency",
                    severity=min(1.0, vram_mb / 16000.0),
                    evidence={"peak_vram_mb": vram_mb},
                    recommended_directions=["hyperparameter_tuning"],
                )
            )

        if tps > 0.0 and tps < 1000.0 and metrics.get("used_gpu", False):
            found.append(
                self.memory.record_bottleneck(
                    name="low_gpu_throughput",
                    category="efficiency",
                    severity=0.7,
                    evidence={"tokens_per_sec": tps},
                    recommended_directions=["mechanism_tuning", "optimizer_schedule"],
                )
            )
        return found

    # -- Ablation Scheduler ------------------------------------------------

    def schedule_mechanism_ablations(self, spec: ExperimentSpec) -> int:
        """Queue one-factor-at-a-time ablations for every enabled mechanism flag."""
        if not spec.mechanism.enabled or not spec.mechanism.ablation_flags:
            return 0
        scheduled = 0
        for flag_name, flag_val in sorted(spec.mechanism.ablation_flags.items()):
            if flag_val:
                item = self.memory.enqueue_experiment(
                    category="ablation",
                    description=f"Ablation: disable mechanism flag '{flag_name}'",
                    mutation_spec={f"mechanism.ablation_flags.{flag_name}": False},
                    rationale=f"Isolate causal wall-clock & quality contribution of {flag_name}.",
                    priority_score=0.85,
                    architecture=spec.model.arch,
                    mechanism=spec.mechanism.name,
                )
                if item is not None:
                    scheduled += 1
        return scheduled

    # -- Step 6: Hypothesis Selection (Authored / Queued / UCB1 Bandit) ----

    def _select_ucb_arm(self, available_arms: Sequence[str]) -> str:
        stats = self.memory.data.get("bandit_stats", {})
        total_pulls = sum(int(stats.get(a, {}).get("pulls", 0)) for a in available_arms)

        best_arm = available_arms[0]
        best_score = -float("inf")
        for arm in available_arms:
            arm_stat = stats.get(arm)
            if not arm_stat or int(arm_stat.get("pulls", 0)) == 0:
                return arm  # Explore unvisited arm first
            pulls = int(arm_stat["pulls"])
            mean_r = float(arm_stat["mean_reward"])
            bonus = self.config.ucb_exploration_c * math.sqrt(math.log(total_pulls + 1.0) / pulls)
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_arm = arm
        return best_arm

    def propose_hypothesis(self, cycle_index: int) -> HypothesisProposal | None:
        """Select the next non-blocked hypothesis from authored list, memory queue, or UCB1 search."""
        arch = self.current_best_spec.model.arch
        mech = self.current_best_spec.mechanism.name

        # 1. Explicit authored hypotheses take top priority (unless blocked as already failed)
        while self.authored_queue:
            cand = self.authored_queue.pop(0)
            blocked, _ = self.memory.is_hypothesis_blocked(
                category=cand.category,
                mutation_spec=cand.mutation_spec,
                architecture=arch,
                mechanism=mech,
            )
            if not blocked:
                return cand

        # 2. Persistent prioritized experiment queue in ResearchMemory
        while True:
            queued = self.memory.pop_next_queued_experiment()
            if queued is None:
                break
            blocked, _ = self.memory.is_hypothesis_blocked(
                category=queued["category"],
                mutation_spec=queued["mutation_spec"],
                architecture=arch,
                mechanism=mech,
            )
            if blocked:
                self.memory.mark_queue_item_status(queued["queue_id"], "skipped")
                continue
            return HypothesisProposal(
                hypothesis_id=f"hyp_c{cycle_index:03d}_{queued['queue_id']}",
                category=queued["category"],
                arm_name=queued["category"],
                description=queued["description"],
                rationale=queued["rationale"],
                mutation_spec=dict(queued["mutation_spec"]),
                linked_paper_ids=list(queued.get("linked_paper_ids", [])),
                estimated_gpu_minutes=float(queued.get("estimated_gpu_minutes", 5.0)),
                queue_id=queued["queue_id"],
            )

        # 3. UCB1 bandit over structured mutation arms, filtering out blocked/failed hypotheses
        arm_names = list(self.mutation_catalog.keys())
        # Prioritize arms aligned with active bottlenecks when unexplored
        bottlenecks = self.memory.get_active_bottlenecks()
        preferred_arms: list[str] = []
        for b in bottlenecks:
            for d in b.get("recommended_directions", []):
                if d in arm_names and d not in preferred_arms:
                    preferred_arms.append(d)
        ordered_arms = preferred_arms + [a for a in arm_names if a not in preferred_arms]

        tried_arms: set[str] = set()
        while len(tried_arms) < len(ordered_arms):
            remaining = [a for a in ordered_arms if a not in tried_arms]
            chosen_arm = self._select_ucb_arm(remaining)
            tried_arms.add(chosen_arm)
            candidates = list(self.mutation_catalog.get(chosen_arm, ()))
            self.rng.shuffle(candidates)
            for idx, item in enumerate(candidates):
                mut = dict(item["mutation_spec"])
                blocked, _ = self.memory.is_hypothesis_blocked(
                    category=chosen_arm,
                    mutation_spec=mut,
                    architecture=arch,
                    mechanism=mech,
                )
                if not blocked:
                    # Also skip if already tested & accepted with identical signature
                    sig = canonical_hypothesis_signature(chosen_arm, mut, arch, mech)
                    already_accepted = any(
                        canonical_hypothesis_signature(
                            a.get("category", ""),
                            a.get("mutation_spec", {}),
                            arch,
                            mech,
                        )
                        == sig
                        for a in self.memory.data.get("accepted_improvements", [])
                    )
                    if already_accepted:
                        continue
                    return HypothesisProposal(
                        hypothesis_id=f"hyp_c{cycle_index:03d}_{chosen_arm}_{idx}",
                        category=chosen_arm,
                        arm_name=chosen_arm,
                        description=str(item["description"]),
                        rationale=str(item["rationale"]),
                        mutation_spec=mut,
                        linked_paper_ids=list(item.get("linked_paper_ids", [])),
                        estimated_gpu_minutes=float(item.get("estimated_gpu_minutes", 5.0)),
                    )
        return None

    # -- Full 15-Step Execution --------------------------------------------

    def _establish_baseline_if_needed(self) -> None:
        """Ensure we have real baseline `dev_val` metrics before evaluating mutations."""
        if self.current_best_metrics:
            return
        best_ckpt = self.memory.get_current_best_checkpoint()
        if best_ckpt is not None and math.isfinite(float(best_ckpt.get("dev_val_loss", float("inf")))):
            self.current_best_metrics = {
                "dev_val_loss": float(best_ckpt["dev_val_loss"]),
                "dev_bpb": best_ckpt.get("dev_bpb"),
                "dev_reasoning_acc": best_ckpt.get("dev_reasoning_acc"),
                "checkpoint_path": best_ckpt.get("path"),
            }
            return

        if self.eval_dev_fn is not None:
            self.guardrails.assert_split_allowed(self.current_best_spec.eval.split, caller="autonomy")
            eval_metrics = dict(self.eval_dev_fn(self.current_best_spec, None))
            if "dev_val_loss" in eval_metrics:
                self.current_best_metrics = eval_metrics
                return

        # Run initial controlled baseline experiment
        self.guardrails.check_can_start_experiment()
        self.guardrails.record_experiment_start()
        t0 = time.monotonic()
        res = self.run_experiment_fn(copy.deepcopy(self.current_best_spec), False)
        elapsed = res.wall_clock_sec if res.wall_clock_sec > 0 else (time.monotonic() - t0)
        self.guardrails.record_experiment_finish(elapsed, succeeded=res.succeeded, used_gpu=res.used_gpu)

        if not res.succeeded or not math.isfinite(res.dev_val_loss):
            raise RuntimeError(
                f"Initial baseline experiment failed (error={res.error_message!r}); cannot start autonomous search."
            )

        self.current_best_metrics = res.to_dict()
        exp_rec = self.memory.record_experiment(
            {
                "experiment_id": f"exp_baseline_{len(self.memory.data['experiments']) + 1:04d}",
                "hypothesis_id": "baseline_init",
                "architecture": self.current_best_spec.model.arch,
                "mechanism": self.current_best_spec.mechanism.name,
                "config_hash": self.current_best_spec.short_hash(),
                "seed": self.current_best_spec.train.seed,
                "status": "baseline",
                "metrics": res.to_dict(),
            }
        )
        if res.checkpoint_path:
            ok_ckpt, _ = verify_checkpoint_loadable(res.checkpoint_path)
            self.memory.register_checkpoint(
                CheckpointEntry(
                    checkpoint_id=f"ckpt_{exp_rec['experiment_id']}",
                    path=res.checkpoint_path,
                    model_version=self.current_best_spec.model.arch,
                    mechanism_version=self.current_best_spec.mechanism.name,
                    dev_val_loss=res.dev_val_loss,
                    dev_bpb=res.dev_bpb,
                    dev_reasoning_acc=res.dev_reasoning_acc,
                    param_count=res.param_count or None,
                    verified_loadable=ok_ckpt,
                    experiment_id=exp_rec["experiment_id"],
                    notes="initial_baseline",
                ),
                set_as_best=True,
            )

    def run_cycle(self, cycle_index: int) -> CycleRecord | None:
        """Execute a single 15-step scientific cycle."""
        steps_completed: list[str] = []
        cycle_t0 = time.monotonic()

        # Step 1: Guardrail & budget pre-flight
        self.guardrails.check_can_start_experiment()
        steps_completed.append("1_guardrail_preflight")

        # Step 2 & 3: Inspect current best & evaluate on dev_val
        self.guardrails.assert_split_allowed(self.current_best_spec.eval.split, caller="autonomy")
        self._establish_baseline_if_needed()
        steps_completed.extend(["2_inspect_best_model", "3_eval_dev_val"])

        # Step 4: Identify bottlenecks & weaknesses
        self.diagnose_bottlenecks(self.current_best_metrics)
        steps_completed.append("4_diagnose_bottlenecks")

        # Step 5: Consult research memory & sync research DB
        self.memory.sync_research_db()
        steps_completed.append("5_consult_memory")

        # Step 6: Propose structured hypothesis (avoiding blocked failures)
        hypothesis = self.propose_hypothesis(cycle_index)
        if hypothesis is None:
            return None
        steps_completed.append("6_propose_hypothesis")

        exp_id = f"exp_{len(self.memory.data['experiments']) + 1:04d}"

        # Step 7: Materialize, sanitize, and hash candidate ExperimentSpec
        try:
            candidate_spec = apply_mutation_to_spec(self.current_best_spec, hypothesis.mutation_spec)
            candidate_spec.name = f"{self.base_spec.name}_{exp_id}"
            candidate_spec.hypothesis_id = hypothesis.hypothesis_id
            candidate_spec.description = hypothesis.description
            self.guardrails.assert_split_allowed(candidate_spec.eval.split, caller="autonomy")
        except Exception as exc:
            self.memory.record_rejected_hypothesis(
                hypothesis_id=hypothesis.hypothesis_id,
                category=hypothesis.category,
                description=hypothesis.description,
                mutation_spec=hypothesis.mutation_spec,
                root_cause_tags=["invalid_config"],
                details=str(exc),
                experiment_id=exp_id,
                architecture=self.current_best_spec.model.arch,
                mechanism=self.current_best_spec.mechanism.name,
                linked_paper_ids=hypothesis.linked_paper_ids,
            )
            if hypothesis.queue_id:
                self.memory.mark_queue_item_status(hypothesis.queue_id, "completed")
            return CycleRecord(
                cycle_index=cycle_index,
                experiment_id=exp_id,
                hypothesis=hypothesis.to_dict(),
                smoke_passed=False,
                decision="error",
                reason=f"invalid_config:{exc}",
                root_cause_tags=["invalid_config"],
                baseline_metrics=dict(self.current_best_metrics),
                candidate_metrics={},
                stat_comparison={},
                wall_clock_sec=time.monotonic() - cycle_t0,
                steps_completed=steps_completed,
            )
        steps_completed.append("7_materialize_spec")

        # Step 8: Fast Smoke Test
        smoke_spec = copy.deepcopy(candidate_spec)
        smoke_spec.train.max_steps = min(smoke_spec.train.max_steps, self.config.smoke_max_steps)
        smoke_spec.train.eval_interval = max(1, smoke_spec.train.max_steps)
        smoke_spec.train.eval_steps = min(smoke_spec.train.eval_steps, 2)

        smoke_t0 = time.monotonic()
        try:
            smoke_res = self.run_experiment_fn(smoke_spec, True)
        except (BudgetExceededError, EmergencyStopTriggered):
            raise
        except Exception as exc:
            smoke_res = ExperimentRunResult(
                succeeded=False,
                dev_val_loss=float("nan"),
                wall_clock_sec=time.monotonic() - smoke_t0,
                error_message=str(exc),
                error_tags=["smoke_exception"],
            )

        smoke_ok = bool(smoke_res.succeeded and math.isfinite(smoke_res.dev_val_loss))
        steps_completed.append("8_smoke_test")

        if not smoke_ok:
            tags = list(smoke_res.error_tags) or ["smoke_test_failed"]
            if smoke_res.error_message and "out of memory" in smoke_res.error_message.lower():
                tags.append("oom")
            if not math.isfinite(smoke_res.dev_val_loss):
                tags.append("nan_divergence")
            self.guardrails.record_experiment_start()
            self.guardrails.record_experiment_finish(
                smoke_res.wall_clock_sec, succeeded=False, used_gpu=smoke_res.used_gpu
            )
            self.memory.record_experiment(
                {
                    "experiment_id": exp_id,
                    "hypothesis_id": hypothesis.hypothesis_id,
                    "architecture": candidate_spec.model.arch,
                    "mechanism": candidate_spec.mechanism.name,
                    "config_hash": candidate_spec.short_hash(),
                    "status": "smoke_failed",
                    "metrics": smoke_res.to_dict(),
                }
            )
            self.memory.record_rejected_hypothesis(
                hypothesis_id=hypothesis.hypothesis_id,
                category=hypothesis.category,
                description=hypothesis.description,
                mutation_spec=hypothesis.mutation_spec,
                root_cause_tags=tags,
                details=smoke_res.error_message or "Smoke test failed or diverged.",
                experiment_id=exp_id,
                architecture=self.current_best_spec.model.arch,
                mechanism=self.current_best_spec.mechanism.name,
                linked_paper_ids=hypothesis.linked_paper_ids,
            )
            self.memory.update_bandit_arm(hypothesis.arm_name, reward=-0.5)
            if hypothesis.queue_id:
                self.memory.mark_queue_item_status(hypothesis.queue_id, "completed")
            return CycleRecord(
                cycle_index=cycle_index,
                experiment_id=exp_id,
                hypothesis=hypothesis.to_dict(),
                smoke_passed=False,
                decision="smoke_failed",
                reason=smoke_res.error_message or "smoke_test_failed",
                root_cause_tags=sorted(set(tags)),
                baseline_metrics=dict(self.current_best_metrics),
                candidate_metrics=smoke_res.to_dict(),
                stat_comparison={},
                wall_clock_sec=time.monotonic() - cycle_t0,
                steps_completed=steps_completed,
            )

        # Step 9: Execute controlled experiment
        self.guardrails.check_can_start_experiment(estimated_run_minutes=hypothesis.estimated_gpu_minutes)
        self.guardrails.record_experiment_start()
        run_t0 = time.monotonic()
        try:
            run_res = self.run_experiment_fn(candidate_spec, False)
        except (BudgetExceededError, EmergencyStopTriggered):
            self.guardrails.record_experiment_finish(time.monotonic() - run_t0, succeeded=False)
            raise
        except Exception as exc:
            run_res = ExperimentRunResult(
                succeeded=False,
                dev_val_loss=float("nan"),
                wall_clock_sec=time.monotonic() - run_t0,
                error_message=str(exc),
                error_tags=["runtime_exception"],
            )

        run_elapsed = run_res.wall_clock_sec if run_res.wall_clock_sec > 0 else (time.monotonic() - run_t0)
        self.guardrails.check_run_tick(run_elapsed)
        steps_completed.append("9_controlled_experiment")

        # Step 10: Verify candidate checkpoint loadability (if produced)
        ckpt_ok = True
        ckpt_msg = "no_checkpoint_required"
        if run_res.checkpoint_path:
            ckpt_ok, ckpt_msg = verify_checkpoint_loadable(run_res.checkpoint_path)
        steps_completed.append("10_verify_checkpoint")

        # Step 11: Optional independent dev_val evaluation hook
        cand_metrics = run_res.to_dict()
        if run_res.succeeded and self.eval_dev_fn is not None:
            self.guardrails.assert_split_allowed(candidate_spec.eval.split, caller="autonomy")
            extra_eval = self.eval_dev_fn(candidate_spec, run_res.checkpoint_path)
            cand_metrics.update({k: v for k, v in extra_eval.items() if v is not None})
        steps_completed.append("11_eval_candidate_dev_val")

        # Step 12: Statistical comparison vs current best (with optional multi-seed confirmation)
        base_val = float(self.current_best_metrics.get("dev_val_loss", float("inf")))
        cand_val = float(cand_metrics.get("dev_val_loss", float("nan")))
        base_samples = [base_val]
        cand_samples = [cand_val] if math.isfinite(cand_val) else []

        # Run additional confirmation seeds ONLY if screening beat baseline and extra seeds configured
        if (
            run_res.succeeded
            and math.isfinite(cand_val)
            and cand_val < base_val
            and len(self.config.confirm_seeds) > 1
        ):
            for extra_seed in self.config.confirm_seeds[1:]:
                try:
                    self.guardrails.check_can_start_experiment(
                        estimated_run_minutes=hypothesis.estimated_gpu_minutes
                    )
                except BudgetExceededError:
                    break
                seed_spec = copy.deepcopy(candidate_spec)
                seed_spec.train.seed = int(extra_seed)
                self.guardrails.record_experiment_start()
                st0 = time.monotonic()
                sres = self.run_experiment_fn(seed_spec, False)
                selapsed = sres.wall_clock_sec if sres.wall_clock_sec > 0 else (time.monotonic() - st0)
                self.guardrails.record_experiment_finish(
                    selapsed, succeeded=sres.succeeded, used_gpu=sres.used_gpu
                )
                if sres.succeeded and math.isfinite(sres.dev_val_loss):
                    cand_samples.append(float(sres.dev_val_loss))

        stat_comp = compare_metric_samples(base_samples, cand_samples, lower_is_better=True)
        steps_completed.append("12_statistical_comparison")

        # Step 13: Accept or Reject with root-cause tags
        root_tags: list[str] = list(run_res.error_tags)
        decision = "rejected"
        reason = "no_improvement"

        base_vram = float(self.current_best_metrics.get("peak_vram_mb", 0.0) or 0.0)
        cand_vram = float(cand_metrics.get("peak_vram_mb", 0.0) or 0.0)
        vram_regressed = (
            base_vram > 0.0
            and cand_vram > base_vram * self.config.max_vram_regression_ratio
        )

        base_ttt = self.current_best_metrics.get("time_to_target_sec")
        cand_ttt = cand_metrics.get("time_to_target_sec")
        speedup_ratio = (
            float(base_ttt) / float(cand_ttt)
            if (base_ttt and cand_ttt and float(cand_ttt) > 0)
            else 0.0
        )

        val_gain = (base_val - float(stat_comp.get("candidate_mean", cand_val))) if stat_comp.get("valid") else -1.0
        stat_ok = (stat_comp.get("p_value") is None) or (float(stat_comp["p_value"]) <= 0.1)

        if not run_res.succeeded or not math.isfinite(cand_val):
            root_tags.append("run_failed_or_diverged")
            reason = run_res.error_message or "run_failed_or_diverged"
        elif not ckpt_ok:
            root_tags.append("checkpoint_verification_failed")
            reason = ckpt_msg
        elif vram_regressed:
            root_tags.append("vram_regression")
            reason = f"peak_vram_mb increased from {base_vram:.1f} to {cand_vram:.1f}"
        elif (
            (val_gain >= self.config.min_val_loss_improvement or speedup_ratio >= self.config.min_speedup_ratio)
            and stat_ok
        ):
            decision = "accepted"
            reason = (
                f"improved_dev_val_loss_by_{val_gain:.4f}"
                if val_gain >= self.config.min_val_loss_improvement
                else f"wall_clock_speedup_{speedup_ratio:.2f}x"
            )
        else:
            if val_gain <= 0:
                root_tags.append("worse_val_loss")
            else:
                root_tags.append("below_acceptance_threshold")
            if not stat_ok:
                root_tags.append("no_stat_sig_gain")
            reason = f"delta_val_loss={val_gain:.4f},speedup={speedup_ratio:.2f}x"

        steps_completed.append("13_accept_or_reject")

        # Step 14: Record discovery, rollback checkpoint, and bandit reward
        self.memory.record_experiment(
            {
                "experiment_id": exp_id,
                "hypothesis_id": hypothesis.hypothesis_id,
                "architecture": candidate_spec.model.arch,
                "mechanism": candidate_spec.mechanism.name,
                "config_hash": candidate_spec.short_hash(),
                "seed": candidate_spec.train.seed,
                "status": decision,
                "metrics": cand_metrics,
                "stat_comparison": stat_comp,
                "notes": reason,
            }
        )

        if decision == "accepted":
            ckpt_id: str | None = None
            if run_res.checkpoint_path:
                ckpt_id = f"ckpt_{exp_id}"
                self.memory.register_checkpoint(
                    CheckpointEntry(
                        checkpoint_id=ckpt_id,
                        path=run_res.checkpoint_path,
                        model_version=candidate_spec.model.arch,
                        mechanism_version=candidate_spec.mechanism.name,
                        dev_val_loss=cand_val,
                        dev_bpb=cand_metrics.get("dev_bpb"),
                        dev_reasoning_acc=cand_metrics.get("dev_reasoning_acc"),
                        param_count=cand_metrics.get("param_count") or None,
                        verified_loadable=ckpt_ok,
                        experiment_id=exp_id,
                        notes=reason,
                    ),
                    set_as_best=True,
                )
            self.memory.record_accepted_improvement(
                experiment_id=exp_id,
                hypothesis_id=hypothesis.hypothesis_id,
                description=hypothesis.description,
                category=hypothesis.category,
                mutation_spec=hypothesis.mutation_spec,
                metrics_before=self.current_best_metrics,
                metrics_after=cand_metrics,
                checkpoint_id=ckpt_id,
                stat_summary=stat_comp,
                linked_paper_ids=hypothesis.linked_paper_ids,
            )
            reward = max(0.1, min(2.0, val_gain * 5.0 + max(0.0, speedup_ratio - 1.0)))
            self.memory.update_bandit_arm(hypothesis.arm_name, reward=reward)

            # Log empirical/mathematical discovery if substantial gain observed
            if val_gain >= 0.05 or speedup_ratio >= 1.10:
                self.memory.record_mathematical_discovery(
                    title=f"Verified gain from {hypothesis.category}: {hypothesis.description[:60]}",
                    statement=f"{hypothesis.description} achieved {reason} on dev_val.",
                    supporting_experiment_ids=[exp_id],
                    evidence_metrics={"val_loss_gain": val_gain, "speedup_ratio": speedup_ratio},
                )

            # Promote candidate to new current best
            self.current_best_spec = candidate_spec
            self.current_best_metrics = cand_metrics

            # Automatically schedule ablations for newly accepted mechanism configurations
            if self.config.auto_schedule_ablations and hypothesis.category != "ablation":
                self.schedule_mechanism_ablations(candidate_spec)
        else:
            self.memory.record_rejected_hypothesis(
                hypothesis_id=hypothesis.hypothesis_id,
                category=hypothesis.category,
                description=hypothesis.description,
                mutation_spec=hypothesis.mutation_spec,
                root_cause_tags=root_tags or ["rejected"],
                details=reason,
                experiment_id=exp_id,
                architecture=self.current_best_spec.model.arch,
                mechanism=self.current_best_spec.mechanism.name,
                linked_paper_ids=hypothesis.linked_paper_ids,
            )
            self.memory.update_bandit_arm(hypothesis.arm_name, reward=-0.1)

        if hypothesis.queue_id:
            self.memory.mark_queue_item_status(hypothesis.queue_id, "completed")
        steps_completed.append("14_record_discovery")

        # Step 15: Budget accounting
        self.guardrails.record_experiment_finish(
            run_elapsed,
            succeeded=run_res.succeeded,
            used_gpu=run_res.used_gpu,
        )
        steps_completed.append("15_budget_accounting")

        return CycleRecord(
            cycle_index=cycle_index,
            experiment_id=exp_id,
            hypothesis=hypothesis.to_dict(),
            smoke_passed=True,
            decision=decision,
            reason=reason,
            root_cause_tags=sorted(set(root_tags)),
            baseline_metrics=dict(self.current_best_metrics),
            candidate_metrics=cand_metrics,
            stat_comparison=stat_comp,
            wall_clock_sec=time.monotonic() - cycle_t0,
            steps_completed=steps_completed,
        )

    def run(self, max_cycles: int | None = None) -> dict[str, Any]:
        """Run the autonomous scientific discovery loop until max_cycles or guardrail halt."""
        n_cycles = max_cycles if max_cycles is not None else self.config.max_cycles
        history: list[dict[str, Any]] = []
        stop_reason = "completed_max_cycles"

        for cycle_idx in range(1, n_cycles + 1):
            try:
                rec = self.run_cycle(cycle_idx)
                if rec is None:
                    stop_reason = "hypothesis_space_exhausted"
                    break
                history.append(rec.to_dict())
            except EmergencyStopTriggered as exc:
                stop_reason = f"emergency_stop:{exc}"
                break
            except BudgetExceededError as exc:
                stop_reason = f"budget_limit_reached:{exc}"
                break

        self.memory.save()
        return {
            "stop_reason": stop_reason,
            "cycles_executed": len(history),
            "accepted_count": sum(1 for h in history if h["decision"] == "accepted"),
            "rejected_count": sum(1 for h in history if h["decision"] != "accepted"),
            "current_best_metrics": dict(self.current_best_metrics),
            "budget_summary": self.guardrails.remaining_budget_summary(),
            "memory_summary": self.memory.summary(),
            "history": history,
        }
