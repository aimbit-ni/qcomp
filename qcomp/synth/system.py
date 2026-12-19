"""Declarative Binding Spec loader and symbolic Q-register equation system builder."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ir import (
    MASK32,
    MD4_CONSTS,
    MD4_FUNCS,
    MD4_IV,
    MD4_SHIFTS,
    MD4_WORD_IDX,
    Add,
    Const,
    Expr,
    Rotl,
    Sym,
    mk_add,
    mk_gate,
    mk_not,
    mk_rotl,
    mk_rotr,
    mk_sub,
    to_additive_terms,
)


@dataclass
class Equation:
    """Symbolic equation `lhs == 0 (mod 2^32)` originating from step `step`."""

    name: str
    step: int
    expr: Expr  # canonical expr == 0 (mod 2^32)

    def vars(self) -> frozenset[str]:
        return self.expr.vars()

    def subst(self, env: dict[str, Expr]) -> Equation:
        return Equation(self.name, self.step, self.expr.subst(env))


@dataclass
class Spec:
    name: str
    hash_name: str
    steps: int
    params: list[str]
    bindings: dict[str, str]
    kind: str = "hash"  # "hash" or "ring_selector"
    raw: dict[str, Any] = field(default_factory=dict)


def load_spec(path: Path) -> Spec:
    data = json.loads(path.read_text())
    return Spec(
        name=data["name"],
        hash_name=data.get("hash", "md4"),
        steps=int(data.get("steps", 0)),
        params=list(data.get("params", [])),
        bindings=dict(data.get("bindings", {})),
        kind=data.get("kind", "hash"),
        raw=data,
    )


def parse_binding_value(val: str, params: set[str], q_env: dict[str, Expr]) -> Expr:
    s = val.strip()
    if s in ("Z", "0", "0x0", "0x00000000"):
        return Const(0)
    if s in ("O", "~0", "0xFFFFFFFF", "0xffffffff"):
        return Const(MASK32)
    if s.startswith("0x") or s.startswith("0X"):
        return Const(int(s, 16) & MASK32)
    if s.isdigit():
        return Const(int(s) & MASK32)
    if s.startswith("~"):
        inner = s[1:].strip()
        return mk_not(parse_binding_value(inner, params, q_env))
    if s in params:
        return Sym(s)
    if s in q_env:
        return q_env[s]
    return Sym(s)


@dataclass
class EquationSystem:
    spec: Spec
    known_syms: set[str]          # runtime-known symbols: IV_*, T_*, params
    unknown_vars: list[str]       # all unknown Q_i and W_k
    initial_bindings: dict[str, Expr]
    equations: list[Equation]     # E_0 .. E_{N-1} after substituting IV, target, bindings
    target_map: dict[int, str]    # Q_idx -> "TQ0" .. "TQ3" (abstracted over physical/rolling!)


def build_md4_system(spec: Spec) -> EquationSystem:
    """Build exact symbolic step equations E_0..E_{N-1} for step-reduced MD4.

    Output registers Q[N-4..N-1] are mapped to abstract runtime symbols
    `TQ0` (= Q_{N-4}), `TQ1` (= Q_{N-3}), `TQ2` (= Q_{N-2}), `TQ3` (= Q_{N-1}).
    At C runtime, a tiny target-unpacker populates TQ0..TQ3 for EITHER
    `physical_no_feedforward` OR `rolling_with_feedforward`, so every synthesized
    solver automatically supports both conventions!
    """
    n = spec.steps
    assert spec.hash_name == "md4" and 16 <= n <= 48

    params_set = set(spec.params)
    # IV registers as exact constants (RFC 1320 standard IV)
    q_env: dict[str, Expr] = {
        "Q-4": Const(MD4_IV[0]),
        "Q-3": Const(MD4_IV[3]),
        "Q-2": Const(MD4_IV[2]),
        "Q-1": Const(MD4_IV[1]),
    }

    # Output registers TQ0..TQ3
    target_map: dict[int, str] = {}
    known_syms: set[str] = set(params_set)
    for off in range(4):
        qi = n - 4 + off
        tname = f"TQ{off}"
        target_map[qi] = tname
        q_env[f"Q{qi}"] = Sym(tname)
        known_syms.add(tname)

    # Apply declarative bindings (in order so TB/NTB referencing earlier Q works too)
    initial_bindings: dict[str, Expr] = {}
    for var, bval in spec.bindings.items():
        expr = parse_binding_value(bval, params_set, q_env)
        q_env[var] = expr
        initial_bindings[var] = expr

    # Collect all remaining unknown Q_i (0..n-1) and W_0..W_15
    unknown_vars: list[str] = []
    for i in range(n):
        qn = f"Q{i}"
        if qn not in q_env:
            q_env[qn] = Sym(qn)
            unknown_vars.append(qn)
    w_env: dict[str, Expr] = {}
    for k in range(16):
        wn = f"W{k}"
        if wn in q_env:
            w_env[wn] = q_env[wn]
        else:
            w_env[wn] = Sym(wn)
            unknown_vars.append(wn)

    # Build step equations:
    # E_t: W_{g(t)} + Q_{t-4} + f_t(Q_{t-1}, Q_{t-2}, Q_{t-3}) + K_t - ROTR(Q_t, s_t) == 0
    equations: list[Equation] = []
    for t in range(n):
        qt = q_env[f"Q{t}"]
        qm1 = q_env[f"Q{t - 1}"]
        qm2 = q_env[f"Q{t - 2}"]
        qm3 = q_env[f"Q{t - 3}"]
        qm4 = q_env[f"Q{t - 4}"]
        wg = w_env[f"W{MD4_WORD_IDX[t]}"]
        kt = Const(MD4_CONSTS[t])
        ft = mk_gate(MD4_FUNCS[t], qm1, qm2, qm3)
        rot_qt = mk_rotr(qt, MD4_SHIFTS[t])
        expr = mk_add([(1, wg), (1, qm4), (1, ft), (1, kt), (MASK32, rot_qt)], 0)
        equations.append(Equation(f"E{t}", t, expr))

    return EquationSystem(
        spec=spec,
        known_syms=known_syms,
        unknown_vars=unknown_vars,
        initial_bindings=initial_bindings,
        equations=equations,
        target_map=target_map,
    )


def try_solve_single_var(eq: Equation, var: str, known_set: set[str]) -> Expr | None:
    """Try to algebraically isolate `var` from `eq.expr == 0 (mod 2^32)` when `var`
    is the ONLY unknown in `eq` (all other symbols are in `known_set`).

    Handles:
      1. Additive linear pivot:  `+var + rest == 0` -> `var = -rest`
                                 `-var + rest == 0` -> `var = rest`
      2. Rotated additive pivot: `+ROTL(var, s) + rest == 0` -> `var = ROTR(-rest, s)`
                                 `-ROTL(var, s) + rest == 0` -> `var = ROTR(rest, s)`
      3. XOR/Gate-linear pivot:  `+XOR(var, k) + rest == 0` -> `var = (-rest) ^ k`
                                 `+H(var, k1, k2) + rest == 0` -> `var = (-rest) ^ k1 ^ k2`
    """
    unk = eq.vars() - known_set
    if unk != {var}:
        return None

    terms, const = to_additive_terms(eq.expr)
    hits: list[tuple[int, Expr]] = []
    others: list[tuple[int, Expr]] = []
    for c, t in terms:
        if var in t.vars():
            hits.append((c, t))
        else:
            others.append((c, t))

    if len(hits) != 1:
        return None

    c, t = hits[0]
    if c not in (1, MASK32):
        return None

    # Compute rhs such that `t == rhs (mod 2^32)`:
    # If c == 1: t + others + const == 0  =>  t = -(others + const)
    # If c == -1: -t + others + const == 0 => t = others + const
    if c == 1:
        rhs = mk_add([((-oc) & MASK32, ot) for oc, ot in others], (-const) & MASK32)
    else:
        rhs = mk_add(others, const)

    # Case 1: direct Sym
    if t == Sym(var):
        return rhs

    # Case 2: Rotl(Sym(var), s)
    if isinstance(t, Rotl) and t.x == Sym(var):
        return mk_rotr(rhs, t.s)

    # Case 3: Not(Sym(var)) -> ~var == rhs => var = ~rhs
    from .ir import BitBin, Gate, Not
    if isinstance(t, Not) and t.x == Sym(var):
        return mk_not(rhs)

    # Case 4: BitBin("XOR", a, b) where var is on one side
    if isinstance(t, BitBin) and t.op == "XOR":
        if t.a == Sym(var) and var not in t.b.vars():
            return mk_gate("H", rhs, t.b, Const(0))
        if t.b == Sym(var) and var not in t.a.vars():
            return mk_gate("H", rhs, t.a, Const(0))

    # Case 5: Gate("H", x, y, z) where var is one of x, y, z
    if isinstance(t, Gate) and t.op == "H":
        args = [t.x, t.y, t.z]
        vpos = [i for i, a in enumerate(args) if var in a.vars()]
        if len(vpos) == 1 and args[vpos[0]] == Sym(var):
            other_args = [a for i, a in enumerate(args) if i != vpos[0]]
            return mk_gate("H", rhs, other_args[0], other_args[1])

    return None
