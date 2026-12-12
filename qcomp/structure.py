"""Structure of a design (qcomp M2): matching, blocks, pivot rules R1-R4, eliminations with a given core.

Pivot rules for an equation E = 0 in one unknown v (all other registers known):
  R1/R2  v occurs exactly once and every node on the path from E down to v is invertible given its siblings:
         ADD, SUB, NEG, NOT, ROTL, XOR, MULC(odd), or a bitwise node that is a bijection in the active child
         (e.g. MUX(v, a, ~a)).                                                          -> kind "total"
  R3     v occurs only in additive positions (ADD/SUB/NEG/MULC chains) with odd total coefficient.
                                                                                        -> kind "total"
  R4     v occurs once; exactly one bitwise-affine node N(x) = C xor (x and M) on the path (MUX/AND/OR/MAJ in
         the active child x) with M != all-ones, total below it. Then ((Y xor C) and not M) = 0 is a
         condition, x and M = (Y xor C) and M is determined and the bits of x under not M are free
         ("neutral bits", enumerated as a runtime parameter).                             -> kind "masked"
Anything else is not an explicit pivot ("none"); such equations belong to a linear core.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .equations import Equation, System
from .ir import Ctx


# ----------------------------------------------------------------------------------------------
# pivots
# ----------------------------------------------------------------------------------------------
@dataclass
class Pivot:
    kind: str  # "total" | "masked" | "none"
    var: int
    reason: str = ""
    inverse: int | None = None  # IR expression for v (may contain PARAM(neutral) for masked pivots)
    condition: int | None = None  # masked: IR expression that must evaluate to 0
    neutral_mask: int | None = None  # masked: bits of the active node input that are free
    neutral_param: str | None = None
    active: int | None = None  # masked: IR node of the masked node's active input (x in N(x) = C xor (x and M))
    rules: list[str] = field(default_factory=list)


def _paths(ctx: Ctx, root: int, target: int) -> int:
    """Number of root-to-target paths in the DAG (occurrence count of the target node)."""
    memo: dict[int, int] = {}

    def rec(n: int) -> int:
        if n == target:
            return 1
        if n in memo:
            return memo[n]
        c = sum(rec(a) for a in ctx.nodes[n].args)
        memo[n] = c
        return c

    return rec(root)


def _linear(ctx: Ctx, e: int, v: int) -> tuple[int, int] | None:
    """(coef, rest) with e = coef*v + rest if v occurs only in additive positions, else None."""
    memo: dict[int, tuple[int, int] | None] = {}
    vnode = ctx.reg(v)

    def rec(n: int) -> tuple[int, int] | None:
        if n in memo:
            return memo[n]
        if n == vnode:
            res: tuple[int, int] | None = (1, ctx.zero)
        elif v not in ctx.regs(n):
            res = (0, n)
        else:
            node = ctx.nodes[n]
            res = None
            if node.op in ("ADD", "SUB"):
                a, b = rec(node.args[0]), rec(node.args[1])
                if a is not None and b is not None:
                    if node.op == "ADD":
                        res = ((a[0] + b[0]) & ctx.mask, ctx.add(a[1], b[1]))
                    else:
                        res = ((a[0] - b[0]) & ctx.mask, ctx.sub(a[1], b[1]))
            elif node.op == "NEG":
                a = rec(node.args[0])
                if a is not None:
                    res = ((-a[0]) & ctx.mask, ctx.neg(a[1]))
            elif node.op == "MULC":
                a = rec(node.args[0])
                if a is not None:
                    k = int(node.imm)  # type: ignore[arg-type]
                    res = ((a[0] * k) & ctx.mask, ctx.mulc(a[1], k))
        memo[n] = res
        return res

    return rec(e)


def _inv_odd(c: int, w: int) -> int:
    return pow(c, -1, 1 << w)


def _rebuild(ctx: Ctx, n: int, idx: int, replacement: int) -> int:
    """Rebuild node n with argument idx replaced (goes through the simplifying constructors)."""
    node = ctx.nodes[n]
    args = list(node.args)
    args[idx] = replacement
    op = node.op
    if op == "MUX":
        return ctx.mux(*args)
    if op == "MAJ":
        return ctx.maj(*args)
    if op == "AND":
        return ctx.and_(*args)
    if op == "OR":
        return ctx.or_(*args)
    raise ValueError(op)


def classify_pivot(ctx: Ctx, e: int, v: int, tag: str = "") -> Pivot:
    """Try to solve E = 0 explicitly for register v (all other registers treated as known). Memoized per
    context (pure function of the expression, the register and the tag)."""
    cache = ctx.__dict__.setdefault("_pivot_cache", {})
    key = (e, v, tag)
    if key not in cache:
        cache[key] = _classify_pivot(ctx, e, v, tag)
    return cache[key]


def _classify_pivot(ctx: Ctx, e: int, v: int, tag: str) -> Pivot:
    vnode = ctx.reg(v)
    count = _paths(ctx, e, vnode)
    if count == 0:
        return Pivot("none", v, f"Q{v} does not occur")
    if count > 1:
        lin = _linear(ctx, e, v)
        if lin is None:
            return Pivot("none", v, f"Q{v} occurs {count} times, not only additively")
        coef, rest = lin
        if coef % 2 == 0:
            return Pivot("none", v, f"Q{v} additive with even coefficient {coef:#x}")
        inv = ctx.mulc(ctx.neg(rest), _inv_odd(coef, ctx.w))
        return Pivot("total", v, inverse=inv, rules=["R3"])
    y = ctx.zero  # value the current node must take
    n = e
    rules: list[str] = []
    masked: Pivot | None = None
    while n != vnode:
        node = ctx.nodes[n]
        idx = next(i for i, a in enumerate(node.args) if v in ctx.regs(a))
        child = node.args[idx]
        others = [a for i, a in enumerate(node.args) if i != idx]
        op = node.op
        if op == "ADD":
            y = ctx.sub(y, others[0])
        elif op == "SUB":
            y = ctx.add(y, node.args[1]) if idx == 0 else ctx.sub(node.args[0], y)
        elif op == "NEG":
            y = ctx.neg(y)
        elif op == "NOT":
            y = ctx.not_(y)
        elif op == "ROTL":
            y = ctx.rotr(y, int(node.imm))  # type: ignore[arg-type]
        elif op == "XOR":
            y = ctx.xor(y, others[0])
        elif op == "MULC":
            k = int(node.imm)  # type: ignore[arg-type]
            if k % 2 == 0:
                return Pivot("none", v, f"multiplication by even constant {k:#x} on the path")
            y = ctx.mulc(y, _inv_odd(k, ctx.w))
        elif op in ("MUX", "AND", "OR", "MAJ"):
            c0 = _rebuild(ctx, n, idx, ctx.zero)
            c1 = _rebuild(ctx, n, idx, ctx.ones)
            mmask = ctx.xor(c0, c1)
            if mmask == ctx.ones:  # bijection in the active input: N(x) = C xor x
                y = ctx.xor(y, c0)
                rules.append(f"{op}-bijective")
            else:
                if masked is not None:
                    return Pivot("none", v, "two masked nodes on the pivot path (nested masks)")
                name = f"nb_{tag or 'p'}_Q{v}"
                cond = ctx.and_(ctx.xor(y, c0), ctx.not_(mmask))
                base = ctx.and_(ctx.xor(y, c0), mmask)
                y = ctx.or_(base, ctx.and_(ctx.param(name), ctx.not_(mmask)))
                masked = Pivot("masked", v, condition=cond, neutral_mask=ctx.not_(mmask), neutral_param=name,
                               active=child)
                rules.append(f"{op}-masked")
        else:
            return Pivot("none", v, f"node {op} on the pivot path is not invertible")
        n = child
    if masked is not None:
        masked.inverse = y
        masked.rules = ["R4", *rules]
        return masked
    return Pivot("total", v, inverse=y, rules=["R1", *rules])


# ----------------------------------------------------------------------------------------------
# matching and blocks
# ----------------------------------------------------------------------------------------------
@dataclass
class Block:
    equations: tuple[str, ...]  # equation names
    variables: tuple[int, ...]  # matched variables (same order as equations)

    @property
    def size(self) -> int:
        return len(self.equations)


def maximum_matching(eqs: list[Equation], variables: set[int]) -> dict[str, int]:
    """Kuhn's augmenting-path matching equation -> variable (sizes here are < 40, O(VE) is fine)."""
    match_var: dict[int, str] = {}
    by_name = {e.name: e for e in eqs}

    def augment(ename: str, seen: set[int]) -> bool:
        for v in sorted(by_name[ename].unknowns & variables):
            if v in seen:
                continue
            seen.add(v)
            if v not in match_var or augment(match_var[v], seen):
                match_var[v] = ename
                return True
        return False

    for e in eqs:
        augment(e.name, set())
    return {ename: v for v, ename in match_var.items()}


def decompose(system: System, free: set[int]) -> list[Block]:
    """Blocks (strongly connected components) in solve order for a zero-residual design with the given
    free words; raises ValueError if the equations cannot be matched perfectly to the non-free unknowns."""
    unknown = set(system.unknowns)
    bad = free - unknown
    if bad:
        raise ValueError(f"free words {sorted(bad)} are not unknown registers")
    variables = unknown - free
    eqs = system.equations
    if len(eqs) != len(variables):
        raise ValueError(f"{len(eqs)} equations but {len(variables)} non-free unknowns (zero-residual "
                         f"designs need equality)")
    match = maximum_matching(eqs, variables)
    if len(match) != len(eqs):
        missing = [e.name for e in eqs if e.name not in match]
        raise ValueError(f"no perfect matching; unmatched equations {missing}")
    var_eq = {v: en for en, v in match.items()}
    # dependency graph: equation a depends on equation b if a contains the variable matched to b
    deps: dict[str, list[str]] = {}
    for e in eqs:
        deps[e.name] = sorted({var_eq[v] for v in e.unknowns & variables if var_eq[v] != e.name})
    order: list[list[str]] = []
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on: set[str] = set()
    counter = [0]

    def strong(u: str) -> None:  # Tarjan; emits SCCs in reverse topological order = solve order
        index[u] = low[u] = counter[0]
        counter[0] += 1
        stack.append(u)
        on.add(u)
        for w in deps[u]:
            if w not in index:
                strong(w)
                low[u] = min(low[u], low[w])
            elif w in on:
                low[u] = min(low[u], index[w])
        if low[u] == index[u]:
            comp = []
            while True:
                x = stack.pop()
                on.discard(x)
                comp.append(x)
                if x == u:
                    break
            order.append(sorted(comp, key=lambda nm: int(nm[1:])))

    for e in eqs:
        if e.name not in index:
            strong(e.name)
    return [Block(tuple(c), tuple(match[nm] for nm in c)) for c in order]


# ----------------------------------------------------------------------------------------------
# elimination inside a block with a given core
# ----------------------------------------------------------------------------------------------
@dataclass
class Elimination:
    core: tuple[int, ...]
    steps: list[tuple[str, int, Pivot]]  # (equation, variable, pivot)
    residuals: tuple[str, ...]


def eliminate(system: System, block: Block, core: tuple[int, ...],
              residuals: tuple[str, ...] | None = None) -> Elimination:
    """Order the non-core block variables so that each is a total pivot of one block equation, given the
    core, the earlier pivots and everything outside the block. The unused equations are the residuals;
    ``residuals`` forces which equations remain (e.g. to reproduce a hand solver)."""
    ctx = system.ctx
    bvars = set(block.variables)
    if not set(core) <= bvars:
        raise ValueError(f"core {core} not inside block {block.variables}")
    todo = bvars - set(core)
    eqs = {nm: system.equation(nm) for nm in block.equations}
    if residuals is not None:
        if not set(residuals) <= set(eqs) or len(residuals) != len(core):
            raise ValueError(f"forced residuals {residuals} do not fit block {block.equations}")
        eqs = {nm: e for nm, e in eqs.items() if nm not in residuals}
    best: list[tuple[str, int, Pivot]] | None = None
    failed: set[frozenset[str]] = set()  # the known registers are fixed by the set of used equations (v0.4)

    def dfs(known: set[int], used: list[str], steps: list[tuple[str, int, Pivot]]) -> bool:
        nonlocal best
        if not (todo - known):
            best = list(steps)
            return True
        key = frozenset(used)
        if key in failed:
            return False
        for nm, eq in eqs.items():
            if nm in used:
                continue
            open_vars = (eq.unknowns & bvars) - known
            if len(open_vars) != 1:
                continue
            (v,) = open_vars
            if v in core:
                continue
            p = classify_pivot(ctx, eq.residual, v, tag=nm)
            if p.kind != "total":
                continue
            if dfs(known | {v}, [*used, nm], [*steps, (nm, v, p)]):
                return True
        failed.add(key)
        return False

    if not dfs(set(core), [], []):
        raise ValueError(f"no total-pivot elimination for block {block.equations} with core {core}")
    assert best is not None
    used = {nm for nm, _, _ in best}
    rest = tuple(nm for nm in block.equations if nm not in used)
    if len(rest) != len(core):
        raise ValueError(f"core size {len(core)} but {len(rest)} residual equations")
    return Elimination(tuple(core), best, rest)
