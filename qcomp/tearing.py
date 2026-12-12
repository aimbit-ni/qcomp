"""Automatic tearing (qcomp M5): all valid (free words, core, residual equations) choices of a design.

For a zero-residual design with F = #unknowns - #equations free words, every F-subset of the unknowns is tried:
matching + Tarjan blocks, exactly one multi-equation block (the last one), explicit pivots for all size-1 blocks
before it, no masked pivot whose condition depends on the target only. Inside the block every core of size d = 1..3
and every residual set of size d is tried (total-pivot elimination of the rest), then couplings, variants, the
ideal model and the modular solver are built exactly as for a hand-forced plan (plan.build_plan).

Each valid choice gets a ``heuristic_score``: a rough log2 of work per expected solution with nominal constants
(documented below). It is only a pre-ranking, never a cost: the choice among the best candidates is made by
measurement (calibrate.py). Candidates are deduplicated by the canonical plan (same outer steps, same core
problem) and sorted by (heuristic_score, canonical text) so the order is deterministic.

Blocks larger than ``max_block`` (default 8) are skipped and counted.

Nominal constants (heuristic, not measured): table size 1024 per variant and guess; a fatal coupling holds with
probability (3/4)^32 = 2^-13.3 per variant; a guess mask passes the weight filter wt <= 5 with probability
2^-14.1 (random 32-bit mask), then ~16 guesses; one candidate costs 4 + (core-dependent IR nodes) units, one outer
instance (walk step + atoms) costs 2 + (outer IR nodes) units.
"""
from __future__ import annotations

import dataclasses
import itertools
import math
import random
from collections import Counter
from dataclasses import dataclass, field

from .design import Design
from .equations import System, build_system
from .idealmod import NonLinearCore
from .modlin import N32, SingularError
from .muxlib import NotInV0
from .plan import Plan, build_plan
from .structure import classify_pivot, decompose

TS_NOMINAL = 1024
P_FATAL_LOG2 = 32 * math.log2(3 / 4)  # -13.28
P_FILTER_LOG2 = -14.1
GUESSES_NOMINAL = 16


@dataclass
class Candidate:
    free: tuple[int, ...]
    core: tuple[int, ...]
    residuals: tuple[str, ...]
    plan: Plan
    heuristic_score: float
    features: dict = field(default_factory=dict)

    def label(self) -> str:
        if not self.core:
            return f"free={','.join(f'Q{r}' for r in self.free)} core=- (all steps explicit)"
        return (f"free={','.join(f'Q{r}' for r in self.free)} core={','.join(f'Q{r}' for r in self.core)} "
                f"res={','.join(self.residuals)}")

    def design(self) -> Design:
        return self.plan.design


def _count_dep_nodes(plan: Plan, roots: list[int]) -> int:
    ctx = plan.ctx
    core = set(plan.core.core)
    return sum(1 for n in ctx.topo(roots)
               if ctx.nodes[n].op not in ("CONST", "REG", "PARAM") and (ctx.regs(n) & core or ctx.params(n)))


def _count_outer_nodes(plan: Plan) -> int:
    ctx = plan.ctx
    roots: list[int] = []
    for s in plan.outer:
        if s.pivot is not None:
            roots += [x for x in (s.pivot.inverse, s.pivot.condition, s.pivot.neutral_mask) if x is not None]
    return sum(1 for n in ctx.topo(roots) if ctx.nodes[n].op not in ("CONST", "REG", "PARAM"))


def features(plan: Plan) -> dict:
    if plan.core is None:
        return {"d": 0, "n_free": len(plan.design.forced_free),
                "n_masked": sum(1 for s in plan.outer if s.kind == "masked"), "n_fatal": 0, "n_guess": 0,
                "n_variants": 0, "singular": [], "chain": 0, "core_ops": 0, "n_post": 0,
                "outer_ops": _count_outer_nodes(plan)}
    nvar = len(plan.variants)
    core_ops = max(_count_dep_nodes(plan, list(v.treated)) for v in plan.variants)
    return {
        "d": len(plan.core.core),
        "n_free": len(plan.design.forced_free),
        "n_masked": sum(1 for s in plan.outer if s.kind == "masked"),
        "n_fatal": len(plan.fatal),
        "n_guess": len(plan.guesses),
        "n_variants": nvar,
        "singular": sorted({p for v in plan.variants for p in v.solver.singular}),
        "chain": len(plan.core.chain),
        "core_ops": core_ops,
        "n_post": len(plan.post),
        "outer_ops": _count_outer_nodes(plan),
    }


def heuristic_score(f: dict) -> float:
    """log2(nominal work per expected solution); see the module docstring. A ranking aid, not a cost.
    Core-free plans: every outer instance is a solution, work = one outer instance."""
    if f["d"] == 0:
        return math.log2(2 + f["outer_ops"])
    w_cand = 4 + f["core_ops"]
    guesses = GUESSES_NOMINAL ** f["n_guess"]
    w_inst = f["n_variants"] * guesses * TS_NOMINAL * w_cand + 2 + f["outer_ops"]
    filt = f["n_guess"] * P_FILTER_LOG2
    w_usable = w_inst + (2 + f["outer_ops"]) * (2.0 ** (-filt) - 1)
    sol_log2 = math.log2(f["n_variants"]) + f["n_fatal"] * P_FATAL_LOG2
    return math.log2(w_usable) - sol_log2


def noise_overlap(plan: Plan, samples: int = 400, seed: int = 1) -> float:
    """Concentration of the carry noise nu = exact treated residual - ideal model (mod N), estimated with random
    register values (not the real outer generator): the share of the second half of the samples whose nu already
    occurred in the first half, averaged over the variants. A ranking aid for choosing what to calibrate.
    Core-free plans have no noise: 1.0."""
    if plan.core is None:
        return 1.0
    ctx = plan.ctx
    rng = random.Random(seed)
    n = plan.design.steps
    params = [str(c.param) for c in plan.guesses]
    seen: list[set[tuple[int, ...]]] = [set() for _ in plan.variants]
    later: list[list[tuple[int, ...]]] = [[] for _ in plan.variants]
    for s in range(samples):
        env: dict[int | str, int] = {r: rng.getrandbits(32) for r in range(-4, n)}
        memo: dict[int, int] = {}
        for c in plan.guesses:
            env[str(c.param)] = ctx.evaluate(c.node, env, memo)
        for vi, v in enumerate(plan.variants):
            nu = []
            for i, (e, f) in enumerate(zip(v.treated, v.model.forms)):
                acc = f.const
                for a, k in f.atoms.items():
                    acc += k * (ctx.evaluate(a, env, memo) % N32)
                for j, q in enumerate(plan.core.core):
                    acc += v.model.lam[i][j] * (env[q] % N32)
                for k, p in enumerate(params):
                    acc += v.model.u[i][k] * (env[p] % N32)
                nu.append((ctx.evaluate(e, env, memo) % N32 - acc) % N32)
            (seen[vi].add if s < samples // 2 else later[vi].append)(tuple(nu))
    shares = [sum(1 for x in later[vi] if x in seen[vi]) / max(1, len(later[vi])) for vi in range(len(seen))]
    return sum(shares) / len(shares)


def _target_only_condition(plan: Plan) -> bool:
    ctx = plan.ctx
    unknown = set(plan.system.unknowns)
    for s in plan.outer:
        if (s.kind == "masked" and s.pivot is not None and s.pivot.condition is not None
                and not (ctx.regs(s.pivot.condition) & unknown)
                and not (ctx.is_const(s.pivot.condition) and ctx.cval(s.pivot.condition) == 0)):
            return True  # a constant-0 condition always holds (e.g. padding byte P13), it is not target-only
    return False


def enumerate_candidates(design: Design, max_d: int = 3, max_block: int = 8, system: System | None = None,
                         stop_at_core_free: bool = True) -> tuple[list[Candidate], Counter]:
    """All valid choices. With ``stop_at_core_free`` a cheap first pass (block decomposition and pivot kinds only, no
    plans) looks for a free-word set whose plan has no multi-equation block — no core work at all, the cheapest class
    — and returns the first one (lexicographic order); only if there is none, cores are enumerated."""
    system = system or build_system(design)
    unknowns = sorted(system.unknowns)
    nfree = len(unknowns) - len(system.equations)
    stats: Counter = Counter()
    if nfree < 0:
        raise ValueError(f"{len(system.equations)} equations for {len(unknowns)} unknowns: over-determined")
    ctx = system.ctx
    pivot_cache: dict[tuple[str, int], str] = {}

    def kind(eqn: str, var: int) -> str:
        key = (eqn, var)
        if key not in pivot_cache:
            eq = system.equation(eqn)
            pivot_cache[key] = classify_pivot(ctx, eq.residual, var, tag=eq.name).kind
        return pivot_cache[key]

    if stop_at_core_free:
        for free in itertools.combinations(unknowns, nfree):
            stats["first_pass_free_sets"] += 1
            try:
                blocks = decompose(system, set(free))
            except ValueError:
                continue
            if any(b.size > 1 for b in blocks) or any(kind(b.equations[0], b.variables[0]) == "none" for b in blocks):
                continue
            dsg = dataclasses.replace(design, forced_free=tuple(free), forced_cores=(), forced_residuals=())
            try:
                plan = build_plan(dsg, system)
            except (NotInV0, ValueError) as e:
                stats[f"rejected:{type(e).__name__}"] += 1
                continue
            if _target_only_condition(plan):
                stats["rejected:target_only_condition"] += 1
                continue
            f = features(plan)
            stats["core_free"] += 1
            stats["valid"] = 1
            return [Candidate(tuple(free), (), (), plan, heuristic_score(f), f)], stats
    seen: set[str] = set()
    out: list[Candidate] = []
    for free in itertools.combinations(unknowns, nfree):
        stats["free_sets"] += 1
        try:
            blocks = decompose(system, set(free))
        except ValueError:
            stats["no_matching"] += 1
            continue
        multi_idx = [i for i, b in enumerate(blocks) if b.size > 1]
        if len(multi_idx) > 1:
            stats["several_blocks"] += 1
            continue
        bi = multi_idx[0] if multi_idx else len(blocks)
        explicit = True
        for i, b in enumerate(blocks):
            if b.size > 1:
                continue
            key = (b.equations[0], b.variables[0])
            if key not in pivot_cache:
                eq = system.equation(b.equations[0])
                pivot_cache[key] = classify_pivot(ctx, eq.residual, b.variables[0], tag=eq.name).kind
            if pivot_cache[key] == "none" or (i > bi and pivot_cache[key] != "total"):
                explicit = False
                break
        if not explicit:
            stats["implicit_pivot"] += 1
            continue
        if not multi_idx:  # core-free: every outer instance determines all registers
            dsg = dataclasses.replace(design, forced_free=tuple(free), forced_cores=(), forced_residuals=())
            try:
                plan = build_plan(dsg, system)
            except (NotInV0, ValueError) as e:
                stats[f"rejected:{type(e).__name__}"] += 1
                continue
            if _target_only_condition(plan):
                stats["rejected:target_only_condition"] += 1
                continue
            f = features(plan)
            out.append(Candidate(tuple(free), (), (), plan, heuristic_score(f), f))
            stats["core_free"] += 1
            if stop_at_core_free:
                break
            continue
        block = blocks[bi]
        if block.size > max_block:
            stats["block_too_large"] += 1
            continue
        stats["free_sets_ok"] += 1
        for d in range(1, min(max_d, block.size) + 1):
            for core in itertools.combinations(block.variables, d):
                for res in itertools.combinations(block.equations, d):
                    stats["tried"] += 1
                    dsg = dataclasses.replace(design, forced_free=tuple(free), forced_cores=(tuple(core),),
                                              forced_residuals=(tuple(res),))
                    try:
                        plan = build_plan(dsg, system)
                    except (NotInV0, SingularError, NonLinearCore, ValueError) as e:
                        stats[f"rejected:{type(e).__name__}"] += 1
                        continue
                    if _target_only_condition(plan):
                        stats["rejected:target_only_condition"] += 1
                        continue
                    key = plan.sha256()
                    if key in seen:
                        stats["duplicate"] += 1
                        continue
                    seen.add(key)
                    f = features(plan)
                    out.append(Candidate(tuple(free), tuple(core), tuple(res), plan, heuristic_score(f), f))
    out.sort(key=lambda c: (round(c.heuristic_score, 6), c.label()))
    stats["valid"] = len(out)
    return out, stats
