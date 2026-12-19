"""Pass 0: Deterministic bijective peeling (unit propagation) and Kernel-Free Direct Plan."""
from __future__ import annotations

from dataclasses import dataclass

from .ir import Expr, Sym
from .system import Equation, EquationSystem, try_solve_single_var


@dataclass
class PeelStep:
    var: str
    expr: Expr
    eq_name: str


@dataclass
class PeelResult:
    known: set[str]
    steps: list[PeelStep]
    remaining_eqs: list[Equation]
    check_eqs: list[Equation]  # equations with 0 unknowns remaining
    remaining_vars: list[str]


def run_peel(
    equations: list[Equation],
    known_init: set[str],
    all_vars: list[str],
    inline_const_only: bool = False,
) -> PeelResult:
    """Iteratively peel every equation that has exactly 1 unknown variable
    which can be algebraically isolated (`try_solve_single_var`).

    Note: We keep peeled variable names symbolic (`Sym(var)`) in subsequent equations
    so emitted C code preserves SSA form without exponential expression blowup!
    Wait: for constant-folded expressions (`Const`), we DO substitute them so
    downstream Boolean gates (`F`, `MAJ`, `H`) collapse automatically!
    """
    known = set(known_init)
    steps: list[PeelStep] = []
    active = list(equations)
    const_env: dict[str, Expr] = {}

    changed = True
    while changed:
        changed = False
        next_active: list[Equation] = []
        for eq in active:
            if const_env:
                eq = eq.subst(const_env)
            unk = eq.vars() - known
            if len(unk) == 1:
                v = next(iter(unk))
                sol = try_solve_single_var(eq, v, known)
                if sol is not None:
                    steps.append(PeelStep(var=v, expr=sol, eq_name=eq.name))
                    known.add(v)
                    # Substitute pure constants (or single-symbol aliases) so Boolean gates collapse!
                    from .ir import Const
                    if isinstance(sol, Const) or (not inline_const_only and isinstance(sol, Sym)):
                        const_env[v] = sol
                    changed = True
                    continue
            next_active.append(eq)
        active = next_active

    # Final pass to classify remaining equations into 0-unknown checks vs >=1-unknown residual
    checks: list[Equation] = []
    rem: list[Equation] = []
    for eq in active:
        if const_env:
            eq = eq.subst(const_env)
        unk = eq.vars() - known
        if not unk:
            # Drop trivial `0 == 0` identities
            from .ir import Const
            if eq.expr != Const(0):
                checks.append(eq)
        else:
            rem.append(eq)

    rem_vars = [v for v in all_vars if v not in known]
    return PeelResult(
        known=known,
        steps=steps,
        remaining_eqs=rem,
        check_eqs=checks,
        remaining_vars=rem_vars,
    )


@dataclass
class DirectPeelPlan:
    """Kernel-free direct sweep plan (e.g., MD4 N=44 G44W):
    stage0 (constant/target peel) -> outer_var (peel) -> inner_var (peel) -> checks.
    """

    sys: EquationSystem
    stage0: PeelResult
    outer_var: str | None
    outer_peel: PeelResult | None
    inner_var: str
    inner_peel: PeelResult
    closing_checks: list[Equation]
    modeled_work_bits: float


def try_synthesize_direct(sys: EquationSystem) -> DirectPeelPlan | None:
    """Try to synthesize a kernel-free 1-inner (plus optional 1-outer) direct peel plan."""
    s0 = run_peel(sys.equations, sys.known_syms, sys.unknown_vars)
    # 1. Try 0 outer vars + 1 inner var
    best: DirectPeelPlan | None = None
    for v in s0.remaining_vars:
        p1 = run_peel(s0.remaining_eqs, s0.known | {v}, s0.remaining_vars)
        if not p1.remaining_eqs and all(f"W{k}" in p1.known or f"W{k}" in sys.initial_bindings for k in range(16)):
            n_chk = len(s0.check_eqs) + len(p1.check_eqs)
            work = 32.0 * n_chk
            cand = DirectPeelPlan(
                sys=sys,
                stage0=s0,
                outer_var=None,
                outer_peel=None,
                inner_var=v,
                inner_peel=p1,
                closing_checks=s0.check_eqs + p1.check_eqs,
                modeled_work_bits=work,
            )
            if best is None or cand.modeled_work_bits < best.modeled_work_bits:
                best = cand
    if best is not None and best.modeled_work_bits <= 32.0:
        return best

    # 2. Try 1 outer var + 1 inner var (prefer outer var that peels >=1 eq!)
    outer_cands: list[tuple[int, str, PeelResult]] = []
    for ov in s0.remaining_vars:
        po = run_peel(s0.remaining_eqs, s0.known | {ov}, s0.remaining_vars)
        if po.steps:
            outer_cands.append((-len(po.steps), ov, po))
    outer_cands.sort(key=lambda x: (x[0], x[1]))

    for _, ov, po in outer_cands[:12]:
        for iv in po.remaining_vars:
            pi = run_peel(po.remaining_eqs, po.known | {iv}, po.remaining_vars)
            if not pi.remaining_eqs and all(f"W{k}" in pi.known or f"W{k}" in sys.initial_bindings for k in range(16)):
                n_chk = len(s0.check_eqs) + len(po.check_eqs) + len(pi.check_eqs)
                work = 32.0 * n_chk
                cand = DirectPeelPlan(
                    sys=sys,
                    stage0=s0,
                    outer_var=ov,
                    outer_peel=po,
                    inner_var=iv,
                    inner_peel=pi,
                    closing_checks=s0.check_eqs + po.check_eqs + pi.check_eqs,
                    modeled_work_bits=work,
                )
                if best is None or cand.modeled_work_bits < best.modeled_work_bits:
                    best = cand
    return best
