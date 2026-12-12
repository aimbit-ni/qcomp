"""Plan assembly (qcomp v0): from a design with forced choices to everything the C emitter needs.

v0 scope: zero-residual designs with exactly one multi-equation block, explicit (total or masked)
pivots for all size-1 blocks before it, forced free words, forced core and residuals. Everything else raises
NotInV0. Scores are named heuristic_score/model_prediction; costs come only from measurements.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .design import Design
from .equations import System, build_system
from .idealmod import IdealModel, ideal_model
from .ir import Ctx
from .modlin import ModSystem
from .muxlib import (
    CoreProblem,
    Coupling,
    NotInV0,
    build_core_problem,
    treated_residuals,
    variant_choices,
)
from .structure import Block, Pivot, classify_pivot, decompose, eliminate

CODEGEN_VERSION = "qcomp-v0.4-dev"


@dataclass
class OuterStep:
    kind: str  # "free" | "total" | "masked"
    var: int
    eq: str = ""
    pivot: Pivot | None = None


@dataclass
class VariantModel:
    choice: dict[int, int]
    label: str
    treated: list[int]
    model: IdealModel
    solver: ModSystem


@dataclass
class Plan:
    design: Design
    system: System
    blocks: list[Block]
    outer: list[OuterStep]
    core: CoreProblem | None  # None: no multi-equation block, every outer instance determines all registers
    guesses: list[Coupling]
    fatal: list[Coupling]
    variants: list[VariantModel]
    post: list[OuterStep] = field(default_factory=list)  # total pivots after the core block (candidate stage)
    notes: list[str] = field(default_factory=list)

    @property
    def ctx(self) -> Ctx:
        return self.system.ctx

    def to_json(self, readable: bool = True) -> dict:
        """Canonical plan description. Expressions are identified by their structural hash (independent of node
        ids); ``readable`` adds a shortened infix text for humans. sha256() hashes the non-readable form."""
        ctx = self.ctx

        def ex(n: int | None) -> dict | None:
            if n is None:
                return None
            d: dict = {"shash": ctx.shash(n)}
            if readable:
                d["text"] = ctx.show(n, 300)
            return d

        return {
            "codegen": CODEGEN_VERSION,
            "design": self.design.canonical_text(),
            "design_sha256": self.design.sha256(),
            "provenance": {k: str(v) for k, v in self.design.provenance.items()},
            "spec": self.design.spec.name,
            "steps": self.design.steps,
            "identities": self.system.identities,
            "preconditions": [e.name for e in self.system.preconditions],
            "outer": [
                {"kind": s.kind, "var": s.var, "eq": s.eq, "rules": (s.pivot.rules if s.pivot else []),
                 "inverse": ex(s.pivot.inverse) if s.pivot else None,
                 "condition": ex(s.pivot.condition) if s.pivot else None,
                 "neutral_mask": ex(s.pivot.neutral_mask) if s.pivot else None}
                for s in self.outer],
            "core": None if self.core is None else {
                "vars": list(self.core.core), "residuals": [r for r, _ in self.core.residuals],
                "residual_exprs": [ex(e) for _, e in self.core.residuals],
                "chain": [{"eq": e, "var": v, "expr": ex(x)} for e, v, x in self.core.chain]},
            "post": [{"var": s.var, "eq": s.eq, "rules": s.pivot.rules if s.pivot else [],
                      "inverse": ex(s.pivot.inverse) if s.pivot else None} for s in self.post],
            "couplings": [] if self.core is None else [
                {"kind": c.kind, "op": c.op, "node": ex(c.node), "active": ex(c.active), "mask": ex(c.mask),
                 "const": ex(c.const), "variants": [lab for lab, _ in c.variants]} for c in self.core.couplings],
            "variants": [{"label": v.label, "treated": [ex(e) for e in v.treated],
                          "lambda": [[hex(x) for x in row] for row in v.model.lam],
                          "U": [[hex(x) for x in row] for row in v.model.u],
                          "det": hex(v.solver.det), "singular_primes": list(v.solver.singular),
                          "reduced_modulus": hex(v.solver.reduced)} for v in self.variants],
            "notes": self.notes,
        }

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(readable=False), sort_keys=True).encode()).hexdigest()


def build_plan(design: Design, system: System | None = None) -> Plan:
    """Plan for a design with explicit free words and, if the design has a multi-equation block, core and residuals
    (chosen by hand in the design file or by ``tearing.enumerate_candidates``). Size-1 blocks before the core block
    are outer steps (total or masked pivots), after it post-core steps (total pivots, candidate stage). Without a
    multi-equation block the plan has no core: every outer instance determines all registers. ``system`` may be
    passed to reuse one equation system for many choices."""
    if system is None:
        system = build_system(design)
    if system.preconditions:
        raise NotInV0(f"target preconditions {[e.name for e in system.preconditions]} (not in v0)")
    free = set(design.forced_free)
    nfree = len(system.unknowns) - len(system.equations)
    if len(free) != nfree:
        raise NotInV0(f"the design needs exactly {nfree} free words, the plan has {len(free)} "
                      "(see tearing.py for the automatic choice)")
    blocks = decompose(system, free)
    multi = [i for i, b in enumerate(blocks) if b.size > 1]
    if len(multi) > 1:
        raise NotInV0(f"more than one multi-equation block ({len(multi)})")
    if multi and not (design.forced_cores and design.forced_residuals):
        raise NotInV0("a multi-equation block needs a core and residuals (see tearing.py for the automatic choice)")
    if not multi and (design.forced_cores or design.forced_residuals):
        raise ValueError("core/residuals given, but the design has no multi-equation block")
    bi = multi[0] if multi else len(blocks)
    ctx = system.ctx
    unknown = set(system.unknowns)
    outer: list[OuterStep] = []
    assigned: set[int] = set()
    for b in blocks[:bi]:
        eq = system.equation(b.equations[0])
        v = b.variables[0]
        p = classify_pivot(ctx, eq.residual, v, tag=eq.name)
        if p.kind == "none":
            raise NotInV0(f"{eq.name}->Q{v} is not an explicit pivot ({p.reason})")
        needed = (ctx.regs(eq.residual) - {v}) & unknown
        for r in sorted(needed & free - assigned):
            outer.append(OuterStep("free", r))
            assigned.add(r)
        outer.append(OuterStep(p.kind, v, eq.name, p))
        assigned.add(v)
    cp: CoreProblem | None = None
    guesses: list[Coupling] = []
    fatal: list[Coupling] = []
    variants: list[VariantModel] = []
    post: list[OuterStep] = []
    if multi:
        block = blocks[bi]
        core_vars = next((c for c in design.forced_cores if set(c) <= set(block.variables)), None)
        if core_vars is None:
            raise NotInV0("forced core does not lie in the multi-equation block")
        ci = design.forced_cores.index(core_vars)
        elim = eliminate(system, block, tuple(core_vars), design.forced_residuals[ci])
        cp = build_core_problem(system, block, elim)
        needed = cp.outer_registers() & unknown
        for r in sorted(needed & free - assigned):  # free words used only by the core
            outer.insert(0, OuterStep("free", r))
            assigned.add(r)
        missing = needed - assigned
        if missing:
            raise ValueError(f"core needs registers never computed: {sorted(missing)}")
        guesses = [c for c in cp.couplings if c.kind == "guess"]
        fatal = [c for c in cp.couplings if c.kind == "fatal"]
        params = tuple(str(c.param) for c in guesses)
        for ch in variant_choices(cp):
            tr = treated_residuals(cp, ch)
            im = ideal_model(ctx, tr, cp.core, params)
            solver = ModSystem.build(im.lam)
            label = "+".join(f"{c.op}:{c.variants[ch[c.node]][0]}" for c in fatal) or "exact"
            variants.append(VariantModel(ch, label, tr, im, solver))
        for b in blocks[bi + 1:]:
            eq = system.equation(b.equations[0])
            v = b.variables[0]
            p = classify_pivot(ctx, eq.residual, v, tag=eq.name)
            if p.kind != "total":
                raise NotInV0(f"post-core step {eq.name}->Q{v} must be a total pivot ({p.kind}: {p.reason})")
            post.append(OuterStep("total", v, eq.name, p))
    for r in sorted(free - assigned):  # every free word is enumerated by the outer walk
        outer.append(OuterStep("free", r))
        assigned.add(r)
    return Plan(design, system, blocks, outer, cp, guesses, fatal, variants, post)
