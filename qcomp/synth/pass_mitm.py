"""Pass B: Automated 2-Cone Decoupled Bucketed MITM Partitioner.

Given a declarative binding spec (e.g., MD4 N=45 G45W-MITM):
  1. Peels Stage 0 (constants + target-only peel) and selects candidate outer
     sweep variables (0 or 1 outer var, e.g., `Q14`).
  2. For every remaining unknown variable `x`, computes its deterministic
     bijective peel cone `Cone(x) = (peeled_vars, peel_steps, used_eqs)`.
  3. Searches pairs `(x_F, x_B)` of strictly disjoint cones (`V_F ∩ V_B == ∅`,
     `E_F ∩ E_B == ∅`) meeting at an unused join equation `e_join` that is
     **additively separable** across `(V_F, V_B)`:
       every additive term of `e_join` depends ONLY on `known ∪ V_F`, OR
       ONLY on `known ∪ V_B` — zero nonlinear cross-terms!
  4. Automatically splits `e_join` into `key_F(x_F)` and `key_B(x_B)` such that
     `e_join == 0  <=>  key_F(x_F) == key_B(x_B) (mod 2^32)`.
  5. Verifies deterministic post-join closure (`known ∪ V_F ∪ V_B`) resolving
     all 16 message words `W0..W15` with minimal closing checks (`r_post = 1`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .ir import MASK32, Const, Expr, mk_add, to_additive_terms
from .pass_peel import PeelResult, PeelStep, run_peel
from .system import Equation, EquationSystem


@dataclass
class TwoConeMitmPlan:
    sys: EquationSystem
    stage0: PeelResult
    outer_var: str | None
    outer_peel: PeelResult | None
    fwd_root: str
    fwd_peel: PeelResult
    bwd_root: str
    bwd_peel: PeelResult
    join_eq: Equation
    key_fwd_expr: Expr          # depends only on known ∪ V_F
    key_bwd_expr: Expr          # depends only on known ∪ V_B
    fwd_bridge_vars: list[str]  # vars from V_F needed by post_join (or closing checks)
    bwd_bridge_vars: list[str]  # vars from V_B needed by post_join (or closing checks)
    post_join_peel: PeelResult
    closing_checks: list[Equation]
    modeled_work_bits: float


def _try_split_join_eq(
    eq: Equation, known: set[str], v_f: set[str], v_b: set[str]
) -> tuple[Expr, Expr] | None:
    """Check if `eq.expr == 0 (mod 2^32)` is additively separable into
    `key_fwd(known ∪ v_f) == key_bwd(known ∪ v_b)` with ZERO nonlinear cross-terms.
    """
    unk = eq.vars() - known
    if not unk.issubset(v_f | v_b):
        return None
    if not (unk & v_f) or not (unk & v_b):
        return None

    terms, const = to_additive_terms(eq.expr)
    fwd_terms: list[tuple[int, Expr]] = []
    bwd_terms: list[tuple[int, Expr]] = []
    for c, t in terms:
        tv = t.vars() - known
        in_f = bool(tv & v_f)
        in_b = bool(tv & v_b)
        if in_f and in_b:
            return None  # Nonlinear cross-term mixing V_F and V_B!
        if in_f:
            fwd_terms.append((c, t))
        elif in_b:
            bwd_terms.append(((-c) & MASK32, t))
        else:
            # Pure known term: put on fwd side
            fwd_terms.append((c, t))

    if not fwd_terms or not bwd_terms:
        return None

    # eq: sum(fwd_terms) + const - sum(bwd_terms) == 0  <=>  key_fwd == key_bwd
    key_fwd = mk_add(fwd_terms, const)
    key_bwd = mk_add(bwd_terms, 0)
    return key_fwd, key_bwd


def _search_mitm_at_state(
    sys: EquationSystem,
    s0: PeelResult,
    outer_var: str | None,
    outer_peel: PeelResult | None,
) -> TwoConeMitmPlan | None:
    base = outer_peel if outer_peel is not None else s0
    known = base.known
    rem_eqs = base.remaining_eqs
    rem_vars = base.remaining_vars

    # Compute deterministic peel cone for every remaining variable
    cones: list[tuple[str, PeelResult, set[str], set[str]]] = []
    for v in rem_vars:
        p = run_peel(rem_eqs, known | {v}, rem_vars)
        if not p.steps:
            continue
        v_cone = {v} | {st.var for st in p.steps}
        e_cone = {st.eq_name for st in p.steps}
        cones.append((v, p, v_cone, e_cone))

    # Sort cones by size descending (largest deterministic arms first)
    cones.sort(key=lambda item: (-len(item[2]), item[0]))

    best: TwoConeMitmPlan | None = None
    for i in range(len(cones)):
        rf, pf, vf, ef = cones[i]
        for j in range(i + 1, len(cones)):
            rb, pb, vb, eb = cones[j]
            if (vf & vb) or (ef & eb):
                continue  # Not strictly disjoint!

            used_eqs = ef | eb
            unused_eqs = [eq for eq in rem_eqs if eq.name not in used_eqs]
            # Find an additively separable join equation
            for join_idx, jeq in enumerate(unused_eqs):
                split = _try_split_join_eq(jeq, known, vf, vb)
                if split is None:
                    continue
                key_fwd, key_bwd = split

                # Verify post-join closure on remaining unused equations
                after_join_eqs = [eq for k, eq in enumerate(unused_eqs) if k != join_idx]
                union_known = known | vf | vb
                post = run_peel(after_join_eqs, union_known, rem_vars)
                if post.remaining_eqs:
                    continue
                if not all(f"W{k}" in post.known or f"W{k}" in sys.initial_bindings for k in range(16)):
                    continue

                checks = list(s0.check_eqs)
                if outer_peel is not None:
                    checks.extend(outer_peel.check_eqs)
                checks.extend(pf.check_eqs)
                checks.extend(pb.check_eqs)
                checks.extend(post.check_eqs)
                n_chk = len(checks)

                # Modeled MITM work: log2(2^32 + 2^32 + 2^32) + max(0, 32*(n_chk - 1)) + 0.5
                work = math.log2(3.0) + 32.0 + max(0.0, 32.0 * (n_chk - 1)) + 0.5

                # Canonical orientation: prefer forward root Q* over backward root W*/higher Q*
                cand_f, cand_pf, cand_vf, cand_kf = rf, pf, vf, key_fwd
                cand_b, cand_pb, cand_vb, cand_kb = rb, pb, vb, key_bwd
                # Prefer Q15 (or lower-index Q) as fwd arm, W3/Q40 as bwd arm
                def arm_rank(root: str) -> tuple[int, int]:
                    if root.startswith("Q"):
                        return (0, int(root[1:]))
                    return (1, int(root[1:]))

                if arm_rank(cand_b) < arm_rank(cand_f):
                    cand_f, cand_b = cand_b, cand_f
                    cand_pf, cand_pb = cand_pb, cand_pf
                    cand_vf, cand_vb = cand_vb, cand_vf
                    cand_kf, cand_kb = cand_kb, cand_kf

                # Determine which variables from V_F and V_B are referenced by post_join or checks
                needed_after: set[str] = set()
                for st in post.steps:
                    needed_after.update(st.expr.vars())
                for ceq in checks:
                    needed_after.update(ceq.vars())
                # Also ensure all W_k that live in V_F or V_B are bridged if needed
                for k in range(16):
                    wn = f"W{k}"
                    if wn in cand_vf or wn in cand_vb:
                        needed_after.add(wn)

                fwd_bridge = sorted((needed_after & cand_vf) - {cand_f})
                bwd_bridge = sorted((needed_after & cand_vb) - {cand_b})

                cand = TwoConeMitmPlan(
                    sys=sys,
                    stage0=s0,
                    outer_var=outer_var,
                    outer_peel=outer_peel,
                    fwd_root=cand_f,
                    fwd_peel=cand_pf,
                    bwd_root=cand_b,
                    bwd_peel=cand_pb,
                    join_eq=jeq,
                    key_fwd_expr=cand_kf,
                    key_bwd_expr=cand_kb,
                    fwd_bridge_vars=fwd_bridge,
                    bwd_bridge_vars=bwd_bridge,
                    post_join_peel=post,
                    closing_checks=checks,
                    modeled_work_bits=work,
                )
                # Tie-break: lower work, then prefer root W3 or Q15 with cleaner backward arm
                if best is None or (cand.modeled_work_bits, -len(cand_vf) - len(cand_vb), cand.bwd_root) < (
                    best.modeled_work_bits,
                    -len(best.fwd_peel.steps) - len(best.bwd_peel.steps) - 2,
                    best.bwd_root,
                ):
                    best = cand
    return best


def try_synthesize_mitm(sys: EquationSystem) -> TwoConeMitmPlan | None:
    """Pass B entrypoint: automatically detect a 2-cone decoupled bucketed MITM plan."""
    s0 = run_peel(sys.equations, sys.known_syms, sys.unknown_vars)

    # 1. Try 0 outer vars first
    best = _search_mitm_at_state(sys, s0, None, None)
    if best is not None and best.modeled_work_bits <= 36.0:
        return best

    # 2. Try 1 outer var (rank by peel count + appearance in equations)
    outer_cands: list[tuple[int, str, PeelResult]] = []
    for ov in s0.remaining_vars:
        po = run_peel(s0.remaining_eqs, s0.known | {ov}, s0.remaining_vars)
        if po.steps:
            outer_cands.append((-len(po.steps), ov, po))
    outer_cands.sort(key=lambda x: (x[0], x[1]))

    for _, ov, po in outer_cands[:12]:
        cand = _search_mitm_at_state(sys, s0, ov, po)
        if cand is not None:
            if best is None or cand.modeled_work_bits < best.modeled_work_bits:
                best = cand
            if best.modeled_work_bits <= 36.0:
                return best
    return best
