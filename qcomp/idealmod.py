"""Ideal model of a core modulo N = 2^32 - 1 (qcomp M3).

For treated residual expressions (couplings replaced, see muxlib) every node that depends on the core q or on a
guess parameter must be linear: ADD, SUB, NEG, NOT (~x = -x mod N exactly), ROTL_k (x * 2^k mod N exactly),
MULC_k (k * x, carry noise). Maximal subexpressions without q and without parameters are *outer atoms*: they are
evaluated exactly (mod 2^32) at run time and then reduced mod N. The ideal residual is

    r_i(q) = sum_j Lambda[i][j] q_j + sum_k U[i][k] f_k + sum_a coef[i][a] * value(a) + const_i   (mod N)

and the exact residual differs from it by a small carry-noise term. ``model_free_lambda`` estimates Lambda
without the symbolic model (most frequent finite difference of the exact function, as in D1) and must agree.
"""
from __future__ import annotations

import collections
import random
from dataclasses import dataclass, field

from .ir import Ctx
from .modlin import N32


class NonLinearCore(ValueError):
    """A node that depends on the core is not linear (an untreated coupling)."""


@dataclass
class AffineForm:
    coef: dict[object, int] = field(default_factory=dict)  # core register (int) or parameter name (str)
    atoms: dict[int, int] = field(default_factory=dict)  # outer atom node id -> coefficient
    const: int = 0

    def scaled(self, k: int, n: int) -> AffineForm:
        return AffineForm({v: (c * k) % n for v, c in self.coef.items()},
                          {a: (c * k) % n for a, c in self.atoms.items()}, (self.const * k) % n)

    def plus(self, other: AffineForm, n: int) -> AffineForm:
        coef = dict(self.coef)
        for v, c in other.coef.items():
            coef[v] = (coef.get(v, 0) + c) % n
        atoms = dict(self.atoms)
        for a, c in other.atoms.items():
            atoms[a] = (atoms.get(a, 0) + c) % n
        return AffineForm({v: c for v, c in coef.items() if c}, {a: c for a, c in atoms.items() if c},
                          (self.const + other.const) % n)


def affine(ctx: Ctx, e: int, core: set[int], n: int = N32,
           active_params: set[str] | None = None) -> AffineForm:
    """Affine form of expression e over Z/n in the core registers and parameters."""
    memo: dict[int, AffineForm] = {}
    for nid in ctx.topo([e]):
        node = ctx.nodes[nid]
        parameters = ctx.params(nid)
        dep = bool(ctx.regs(nid) & core) or bool(
            parameters if active_params is None else parameters & active_params)
        if node.op == "CONST":
            memo[nid] = AffineForm(const=int(node.imm) % n)  # type: ignore[arg-type]
            continue
        if not dep:
            memo[nid] = AffineForm(atoms={nid: 1})
            continue
        a = [memo[x] for x in node.args]
        op = node.op
        if op == "REG":
            memo[nid] = AffineForm(coef={int(node.imm): 1})  # type: ignore[arg-type]
        elif op == "PARAM":
            memo[nid] = AffineForm(coef={str(node.imm): 1})
        elif op == "ADD":
            memo[nid] = a[0].plus(a[1], n)
        elif op == "SUB":
            memo[nid] = a[0].plus(a[1].scaled(n - 1, n), n)
        elif op in ("NEG", "NOT"):  # ~x = 2^32 - 1 - x = -x (mod 2^32 - 1)
            memo[nid] = a[0].scaled(n - 1, n)
        elif op == "ROTL":
            memo[nid] = a[0].scaled(pow(2, int(node.imm), n), n)  # type: ignore[arg-type]
        elif op == "MULC":
            memo[nid] = a[0].scaled(int(node.imm) % n, n)  # type: ignore[arg-type]
        else:
            raise NonLinearCore(f"untreated {op} depends on the core: {ctx.show(nid)[:100]}")
    return memo[e]


@dataclass
class IdealModel:
    core: tuple[int, ...]
    params: tuple[str, ...]
    forms: list[AffineForm]
    lam: list[list[int]]  # d x d
    u: list[list[int]]  # d x (#params)

    def constant(self, ctx: Ctx, env: dict[int | str, int], n: int = N32) -> list[int]:
        """c_i for one outer state (exact atom values reduced mod n)."""
        out = []
        for f in self.forms:
            c = f.const
            for a, k in f.atoms.items():
                c += k * (ctx.evaluate(a, env) % n)
            out.append(c % n)
        return out

    def evaluate(self, ctx: Ctx, env: dict[int | str, int], n: int = N32) -> list[int]:
        """Ideal residuals mod n at the core/parameter values in env."""
        c = self.constant(ctx, env, n)
        out = []
        for i in range(len(self.forms)):
            v = c[i]
            for j, q in enumerate(self.core):
                v += self.lam[i][j] * (env[q] % n)
            for k, p in enumerate(self.params):
                v += self.u[i][k] * (env[p] % n)
            out.append(v % n)
        return out


def ideal_model(ctx: Ctx, treated: list[int], core: tuple[int, ...], params: tuple[str, ...],
                n: int = N32) -> IdealModel:
    forms = [affine(ctx, e, set(core), n, set(params)) for e in treated]
    extra = {v for f in forms for v in f.coef} - set(core) - set(params)
    if extra:
        raise NonLinearCore(f"unexpected variables in the core model: {extra}")
    lam = [[f.coef.get(q, 0) for q in core] for f in forms]
    u = [[f.coef.get(p, 0) for p in params] for f in forms]
    return IdealModel(core, params, forms, lam, u)


def model_free_lambda(ctx: Ctx, treated: list[int], core: tuple[int, ...], sample_env,
                      rng: random.Random, samples: int = 1000, n: int = N32) -> tuple[list[list[int]], float]:
    """Lambda[:, j] as the most frequent value of exact(q + e_j) - exact(q) mod n (no symbolic model).
    Returns the matrix and the smallest share of the winning difference over all columns."""
    d = len(core)
    counts = [collections.Counter() for _ in range(d)]
    for _ in range(samples):
        env = sample_env(rng)
        base = [ctx.evaluate(e, env) % n for e in treated]
        for j, q in enumerate(core):
            env2 = dict(env)
            env2[q] = (env[q] + 1) & 0xFFFFFFFF
            val = [ctx.evaluate(e, env2) % n for e in treated]
            counts[j][tuple((val[i] - base[i]) % n for i in range(d))] += 1
    lam = [[0] * d for _ in range(d)]
    share = 1.0
    for j in range(d):
        (col, cnt), = counts[j].most_common(1)
        share = min(share, cnt / samples)
        for i in range(d):
            lam[i][j] = col[i]
    return lam, share
