"""The equation system of a design in the Q-parametrization (qcomp M2).

Registers: Q_{-4..-1} = IV (design-time constants), Q_0..Q_{N-5} unknown (after binding resolution only the
representatives remain), Q_{N-4..N-1} = target (REG nodes whose values are runtime parameters).
Equations: C_t: E_t = W_t - W_{g(t)} = 0 for t = 16..N-1 (the paper's residual convention).
After simplification:
- E_t == 0 identically       -> identity, dropped (recorded);
- E_t constant != 0          -> the design is invalid for every target (DesignError);
- E_t without unknowns       -> target precondition (checked once per target at solver start);
- otherwise                  -> an equation of the system.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .design import Design, DesignError, resolve
from .ir import Ctx
from .spec import iv_registers


@dataclass(frozen=True)
class Equation:
    name: str  # "C<t>"
    t: int
    partner: int  # g(t)
    residual: int  # IR node id of W_t - W_{g(t)}
    unknowns: frozenset[int]


@dataclass
class System:
    design: Design
    ctx: Ctx
    reg_node: dict[int, int]  # register index -> IR node (after bindings)
    unknowns: tuple[int, ...]  # representative unknown registers
    targets: tuple[int, ...]  # Q_{N-4..N-1}
    windows: dict[int, int]
    equations: list[Equation]
    identities: list[str] = field(default_factory=list)
    preconditions: list[Equation] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return self.design.steps

    def equation(self, name: str) -> Equation:
        for e in self.equations:
            if e.name == name:
                return e
        raise KeyError(name)


def _round_function(ctx: Ctx, name: str, x: int, y: int, z: int) -> int:
    if name == "F":
        return ctx.mux(x, y, z)
    if name == "G":  # MD5 round 2: (x & z) | (y & ~z) = mux with selector z
        return ctx.mux(z, x, y)
    if name == "H":
        return ctx.xor(ctx.xor(x, y), z)
    if name == "I":
        return ctx.xor(y, ctx.or_(x, ctx.not_(z)))
    if name == "MAJ":
        return ctx.maj(x, y, z)
    raise ValueError(f"unknown round function {name}")


def build_system(design: Design, ctx: Ctx | None = None) -> System:
    spec, n = design.spec, design.steps
    ctx = ctx or Ctx(32)
    if ctx.w != 32:
        raise ValueError("equations are defined over 32-bit words")
    iv = iv_registers()
    targets = tuple(range(n - 4, n))
    reg_node: dict[int, int] = {}
    for r in range(-4, n):
        if r < 0:
            reg_node[r] = ctx.const(iv[r])
            continue
        if r >= n - 4:
            reg_node[r] = ctx.reg(r)
            continue
        kind, val = resolve(design.bindings, r)
        if kind == "const":
            reg_node[r] = ctx.const(val)
        elif val < 0:
            reg_node[r] = ctx.const(iv[val])
        else:
            reg_node[r] = ctx.reg(val)
    unknowns = tuple(sorted({r for r in range(n - 4) if r not in design.bindings}))
    windows: dict[int, int] = {}
    for t in range(n):
        q = reg_node
        top = ctx.sub(q[t], q[t - 1]) if spec.window_minus_prev else q[t]
        f = _round_function(ctx, spec.funcs[t], q[t - 1], q[t - 2], q[t - 3])
        w = ctx.sub(ctx.sub(ctx.sub(ctx.rotr(top, spec.shifts[t]), q[t - 4]), f), ctx.const(spec.consts[t]))
        windows[t] = w
    system = System(design, ctx, reg_node, unknowns, targets, windows, [])
    unk = set(unknowns)
    for t in range(16, n):
        g = spec.word_index[t]
        e = ctx.normalize_sum(ctx.sub(windows[t], windows[g]))
        regs = ctx.regs(e)
        eq = Equation(f"C{t}", t, g, e, frozenset(regs & unk))
        if not eq.unknowns:
            if ctx.is_const(e):
                if ctx.cval(e) == 0:
                    system.identities.append(eq.name)
                    continue
                raise DesignError(f"{eq.name} is the constant {ctx.cval(e):#010x} != 0 for every target")
            system.preconditions.append(eq)
            continue
        system.equations.append(eq)
    return system
