"""Core problems and the treatment of nonlinear nodes that depend on the core (qcomp M3).

A core problem is one block after elimination: core variables q (tear variables), the chain (eliminated block
variables as explicit expressions of q and outer values) and d residual equations. After substituting the chain,
every nonlinear node (MUX, MAJ, AND, OR, XOR) whose value depends on q is a *coupling* and needs a treatment:

- "fatal" (two or more q-dependent inputs): absorption variants. The node is replaced by one of its inputs
  (MUX: a data input; MAJ/AND/OR: any input). The replacement is exact iff the node equals that input, which is
  checked exactly on every candidate (probability ~ (3/4)^32 for independent random inputs).
- "guess" (exactly one q-dependent input x, all other inputs outer): the node is bitwise affine in x,
  N(x) = C xor (x and M) with M, C outer. v0 treatment (sigma = 0, the z31 selector guess): enumerate the
  submasks g of M, replace the node by the constant f = C xor g (a runtime parameter), and require
  (x and M) = g exactly on every candidate.
Couplings of other shapes raise NotInV0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .equations import System
from .ir import Ctx
from .structure import Block, Elimination


class NotInV0(ValueError):
    """A feature outside the v0 scope was requested (hard stop)."""


@dataclass
class Coupling:
    node: int  # IR node (in the substituted core expressions)
    kind: str  # "fatal" | "guess"
    op: str
    inputs: tuple[int, ...]
    variants: tuple[tuple[str, int], ...] = ()  # fatal: (label, replacement node)
    active: int | None = None  # guess: the q-dependent input x
    mask: int | None = None  # guess: M (outer expression)
    const: int | None = None  # guess: C (outer expression)
    param: str | None = None  # guess: name of the runtime parameter f = C xor g
    origin: int | None = None  # the nonlinear node of the original block equations whose substituted image this is


@dataclass
class CoreProblem:
    system: System
    block: Block
    elimination: Elimination
    core: tuple[int, ...]
    chain: list[tuple[str, int, int]]  # (equation, variable, expression of q + outer), in elimination order
    residuals: list[tuple[str, int]]  # (equation, exact residual expression of q + outer)
    couplings: list[Coupling] = field(default_factory=list)

    def outer_registers(self) -> frozenset[int]:
        ctx = self.system.ctx
        regs: set[int] = set()
        for _, e in self.residuals:
            regs |= ctx.regs(e)
        for _, _, e in self.chain:
            regs |= ctx.regs(e)
        return frozenset(regs - set(self.core))


def build_core_problem(system: System, block: Block, elim: Elimination) -> CoreProblem:
    ctx = system.ctx
    core = tuple(elim.core)
    mapping: dict[int, int] = {}
    memo: dict[int, int] = {}
    chain: list[tuple[str, int, int]] = []
    for ename, var, pivot in elim.steps:
        if pivot.kind != "total" or pivot.inverse is None:
            raise ValueError(f"{ename}: chain step must be a total pivot")
        expr = ctx.substitute(pivot.inverse, mapping, memo={})
        mapping[ctx.reg(var)] = expr
        chain.append((ename, var, expr))
    residuals = []
    for ename in elim.residuals:
        e = system.equation(ename).residual
        residuals.append((ename, ctx.normalize_sum(ctx.substitute(e, mapping, memo))))
    cp = CoreProblem(system, block, elim, core, chain, residuals)
    cp.couplings = find_couplings(ctx, [e for _, e in residuals], set(core))
    origins = _origins(ctx, system, block, mapping)
    for c in cp.couplings:
        c.origin = origins.get(c.node)
    return cp


def _origins(ctx: Ctx, system: System, block: Block, mapping: dict[int, int]) -> dict[int, int]:
    """Substituted image -> original nonlinear node, over the block's equations. The same original node has
    different images under different tearings; its identity (structural hash of the original) is what the
    absorption/guess treatment refers to."""
    out: dict[int, int] = {}
    roots = [system.equation(nm).residual for nm in block.equations]
    for n in ctx.topo(roots):
        if ctx.nodes[n].op in ("MUX", "MAJ", "AND", "OR", "XOR"):
            out.setdefault(ctx.substitute(n, mapping, {}), n)
    return out


def _depends(ctx: Ctx, nid: int, core: set[int]) -> bool:
    return bool(ctx.regs(nid) & core)


def find_couplings(ctx: Ctx, roots: list[int], core: set[int]) -> list[Coupling]:
    out: list[Coupling] = []
    guess_no = 0
    for nid in ctx.topo(roots):
        n = ctx.nodes[nid]
        if n.op not in ("MUX", "MAJ", "AND", "OR", "XOR") or not _depends(ctx, nid, core):
            continue
        dep = [a for a in n.args if _depends(ctx, a, core)]
        if len(dep) >= 2:
            if n.op == "MUX":
                variants = (("d1", n.args[1]), ("d0", n.args[2]))
            elif n.op in ("MAJ", "AND", "OR"):
                variants = tuple((f"in{i}", a) for i, a in enumerate(n.args))
            else:
                raise NotInV0(f"XOR of two core-dependent values (node {ctx.show(nid)[:80]}) is not in v0")
            out.append(Coupling(nid, "fatal", n.op, n.args, variants=variants))
            continue
        x = dep[0]
        idx = n.args.index(x)
        args0 = list(n.args)
        args1 = list(n.args)
        args0[idx] = ctx.zero
        args1[idx] = ctx.ones
        c0 = ctx.rebuild(nid, args0)
        c1 = ctx.rebuild(nid, args1)
        mask = ctx.xor(c0, c1)
        if _depends(ctx, mask, core) or _depends(ctx, c0, core):
            raise NotInV0(f"coupling {ctx.show(nid)[:80]}: mask depends on the core")
        out.append(Coupling(nid, "guess", n.op, n.args, active=x, mask=mask, const=c0,
                            param=f"f{guess_no}"))
        guess_no += 1
    # a fatal node nested inside another coupling's inputs is fine (the outer one is replaced as a whole);
    # guess nodes must not contain fatal nodes in their active input (the active input stays in the model)
    fatal_nodes = {c.node for c in out if c.kind == "fatal"}
    for c in out:
        if c.kind == "guess" and c.active is not None:
            inner = set(ctx.topo([c.active])) & fatal_nodes
            if inner:
                raise NotInV0("guess node whose active input contains an absorbed coupling")
    return out


def variant_count(cp: CoreProblem) -> int:
    k = 1
    for c in cp.couplings:
        if c.kind == "fatal":
            k *= len(c.variants)
    return k


def treated_residuals(cp: CoreProblem, choice: dict[int, int]) -> list[int]:
    """Residual expressions with couplings replaced: fatal node -> chosen input (choice: node -> variant index),
    guess node -> PARAM f. Both the ideal model and the absorbed exact evaluation use these expressions."""
    ctx = cp.system.ctx
    mapping: dict[int, int] = {}
    for c in cp.couplings:
        if c.kind == "fatal":
            mapping[c.node] = c.variants[choice.get(c.node, 0)][1]
        else:
            mapping[c.node] = ctx.param(str(c.param))
    # apply innermost first: substitute repeatedly until stable (replacements may contain other couplings)
    memo: dict[int, int] = {}
    out = [ctx.substitute(e, mapping, memo) for _, e in cp.residuals]
    for _ in range(4):
        again = [ctx.substitute(e, mapping, {}) for e in out]
        if again == out:
            break
        out = again
    return [ctx.normalize_sum(e) for e in out]


def variant_choices(cp: CoreProblem) -> list[dict[int, int]]:
    fatal = [c for c in cp.couplings if c.kind == "fatal"]
    choices: list[dict[int, int]] = [{}]
    for c in fatal:
        choices = [{**ch, c.node: i} for ch in choices for i in range(len(c.variants))]
    return choices
