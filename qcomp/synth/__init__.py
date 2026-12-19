"""Declarative multi-pass algebraic solver synthesizer (`qcomp.synth`):
  - Pass 0: Kernel-Free Direct Peel + Auto-NEON (`DirectPeelPlan`, e.g. MD4 N=44 G44W)
  - Pass A: Automated Carry/Borrow Bit-DP + Kogge-Stone (`BitDpCarryPlan`, e.g. MD4 N=36..39)
  - Pass B: Automated 2-Cone Decoupled Bucketed MITM (`TwoConeMitmPlan`, e.g. MD4 N=45 G45W-MITM)
  - Pass C: Automated Half-Split mod-65537 CRT Sparse Join (`HalfSplitCrtPlan`)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Union

from .codegen_c import emit_bitdp_c, emit_crt_join_c, emit_direct_c, emit_mitm_c
from .pass_bitdp import BitDpCarryPlan, try_synthesize_bitdp
from .pass_crt_join import HalfSplitCrtPlan, synthesize_halfsplit_crt
from .pass_mitm import TwoConeMitmPlan, try_synthesize_mitm
from .pass_peel import DirectPeelPlan, try_synthesize_direct
from .system import build_md4_system, load_spec

SynthPlan = Union[DirectPeelPlan, BitDpCarryPlan, TwoConeMitmPlan, HalfSplitCrtPlan]


def synthesize_spec(spec_path: Path) -> SynthPlan:
    spec = load_spec(spec_path)
    if spec.kind == "ring_selector":
        return synthesize_halfsplit_crt(spec)

    eq_sys = build_md4_system(spec)

    p_direct = try_synthesize_direct(eq_sys)
    if p_direct is not None and p_direct.modeled_work_bits <= 32.5:
        return p_direct

    p_bitdp = try_synthesize_bitdp(eq_sys)
    if p_bitdp is not None:
        return p_bitdp

    p_mitm = try_synthesize_mitm(eq_sys)
    if p_mitm is not None:
        return p_mitm

    if p_direct is not None:
        return p_direct
    raise RuntimeError(f"No synthesis pass closed spec {spec.name!r}")


def emit_c_for_plan(plan: SynthPlan) -> str:
    if isinstance(plan, DirectPeelPlan):
        return emit_direct_c(plan)
    if isinstance(plan, BitDpCarryPlan):
        return emit_bitdp_c(plan)
    if isinstance(plan, TwoConeMitmPlan):
        return emit_mitm_c(plan)
    if isinstance(plan, HalfSplitCrtPlan):
        return emit_crt_join_c(plan)
    raise TypeError(f"Unknown plan type: {type(plan)}")


def describe_plan(plan: SynthPlan) -> str:
    if isinstance(plan, DirectPeelPlan):
        return (
            f"[PASS 0: DirectPeelPlan] spec={plan.sys.spec.name} (MD4 N={plan.sys.spec.steps})\n"
            f"  stage0 peels : {len(plan.stage0.steps)}\n"
            f"  outer sweep  : {plan.outer_var} ({len(plan.outer_peel.steps) if plan.outer_peel else 0} peels)\n"
            f"  inner sweep  : {plan.inner_var} ({len(plan.inner_peel.steps)} peels)\n"
            f"  closing chks : {[c.name for c in plan.closing_checks]} (work=2^{plan.modeled_work_bits:.2f})"
        )
    if isinstance(plan, BitDpCarryPlan):
        ks = plan.ks
        return (
            f"[PASS A: BitDpCarryPlan] spec={plan.sys.spec.name} (MD4 N={plan.sys.spec.steps})\n"
            f"  stage0 peels : {len(plan.stage0.steps)}\n"
            f"  outer sweep  : {plan.outer_var} ({len(plan.outer_peel.steps)} peels)\n"
            f"  bit-DP core  : {{{plan.core.eq_add.name}, {plan.core.eq_bit.name}}} in {{{plan.core.u_var}, {plan.core.v_var}}}\n"
            f"  inputs       : {ks.input_names} ({ks.num_states}-state carry monoid)\n"
            f"  Kogge-Stone  : G = {ks.g_c}\n"
            f"                 K = {ks.k_c}\n"
            f"                 fail = {ks.fail_c}\n"
            f"                 u_free = {ks.u_free_c}, b_anti = {ks.branch_anti_c}\n"
            f"  verified     : {ks.verified_truth_table_rows}/{ks.verified_truth_table_rows} TT rows + {ks.verified_word_trials}/{ks.verified_word_trials} 32-bit words\n"
            f"  post-core    : {[st.var for st in plan.post_peel.steps]}, checks={[c.name for c in plan.closing_checks]}"
        )
    if isinstance(plan, TwoConeMitmPlan):
        return (
            f"[PASS B: TwoConeMitmPlan] spec={plan.sys.spec.name} (MD4 N={plan.sys.spec.steps})\n"
            f"  stage0 peels : {len(plan.stage0.steps)}\n"
            f"  outer sweep  : {plan.outer_var} ({len(plan.outer_peel.steps) if plan.outer_peel else 0} peels)\n"
            f"  forward arm  : {plan.fwd_root} -> {len(plan.fwd_peel.steps)} peels (bridge={plan.fwd_bridge_vars})\n"
            f"  backward arm : {plan.bwd_root} -> {len(plan.bwd_peel.steps)} peels (bridge={plan.bwd_bridge_vars})\n"
            f"  join eq      : {plan.join_eq.name}: key_F={plan.key_fwd_expr} == key_B={plan.key_bwd_expr}\n"
            f"  post-join    : {[st.var for st in plan.post_join_peel.steps]}, checks={[c.name for c in plan.closing_checks]}\n"
            f"  modeled work : 2^{plan.modeled_work_bits:.2f} (L2-bucketed 2-cone MITM)"
        )
    if isinstance(plan, HalfSplitCrtPlan):
        return (
            f"[PASS C: HalfSplitCrtPlan] spec={plan.spec.name}\n"
            f"  ring coeff   : lambda=0x{plan.ring_lambda:08x} (mod 2^32-1), gcd={plan.ring_gcd}, CRT prime={plan.crt_prime}\n"
            f"  optimal W0   : std={plan.best_w0_std} ({plan.std_total_bits:.2f}b) vs Half-Split CRT={plan.best_w0_crt} ({plan.crt_total_bits:.2f}b)\n"
            f"  gain         : {plan.gain_bits:.2f} bits ({2.0**plan.gain_bits:.1f}x)"
        )
    raise TypeError(type(plan))


def compile_c(c_path: Path, bin_path: Path) -> None:
    cc = os.environ.get("CC", "cc")
    cmd = [cc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-pthread", str(c_path), "-o", str(bin_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"C compilation exit {proc.returncode}:\n{' '.join(cmd)}\n{proc.stderr}")


__all__ = [
    "BitDpCarryPlan",
    "DirectPeelPlan",
    "HalfSplitCrtPlan",
    "SynthPlan",
    "TwoConeMitmPlan",
    "compile_c",
    "describe_plan",
    "emit_c_for_plan",
    "synthesize_spec",
]
