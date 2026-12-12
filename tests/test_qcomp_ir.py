"""qcomp M1: the expression IR. Every simplification rule is checked exhaustively at small word width against
direct semantics; random expressions are checked against an independent shadow evaluator (no simplifier).
"""
from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.ir import Ctx


def _sem(op: str, args: list[int], k: int, w: int) -> int:
    """Direct semantics of one op (the shadow evaluator; independent of Ctx)."""
    m = (1 << w) - 1
    a = args
    if op == "ADD":
        return (a[0] + a[1]) & m
    if op == "SUB":
        return (a[0] - a[1]) & m
    if op == "NEG":
        return -a[0] & m
    if op == "NOT":
        return ~a[0] & m
    if op == "ROTL":
        k %= w
        return ((a[0] << k) | (a[0] >> (w - k))) & m if k else a[0]
    if op == "ROTR":
        k %= w
        return ((a[0] >> k) | (a[0] << (w - k))) & m if k else a[0]
    if op == "AND":
        return a[0] & a[1]
    if op == "OR":
        return a[0] | a[1]
    if op == "XOR":
        return a[0] ^ a[1]
    if op == "MULC":
        return (a[0] * k) & m
    if op == "MUX":
        return (a[0] & a[1]) | (~a[0] & a[2] & m)
    if op == "MAJ":
        return (a[0] & a[1]) | (a[0] & a[2]) | (a[1] & a[2])
    raise ValueError(op)


def _build(ctx: Ctx, op: str, ids: list[int], k: int) -> int:
    f = {"ADD": ctx.add, "SUB": ctx.sub, "AND": ctx.and_, "OR": ctx.or_, "XOR": ctx.xor,
         "NEG": ctx.neg, "NOT": ctx.not_, "MUX": ctx.mux, "MAJ": ctx.maj}
    if op == "ROTL":
        return ctx.rotl(ids[0], k)
    if op == "ROTR":
        return ctx.rotr(ids[0], k)
    if op == "MULC":
        return ctx.mulc(ids[0], k)
    return f[op](*ids)


ARITY = {"ADD": 2, "SUB": 2, "AND": 2, "OR": 2, "XOR": 2, "NEG": 1, "NOT": 1, "ROTL": 1, "ROTR": 1,
         "MULC": 1, "MUX": 3, "MAJ": 3}


class TestQcompIR(unittest.TestCase):
    def test_every_rule_exhaustively_small_width(self) -> None:
        """All ops over all operand patterns drawn from {x, y, ~x, 0, ~0, c, x+y, rotl(x,1)}."""
        for w in (4, 5):
            ctx = Ctx(w)
            m = ctx.mask
            x, y = ctx.reg(0), ctx.reg(1)
            pool = {"x": x, "y": y, "nx": ctx.not_(x), "0": ctx.zero, "1s": ctx.ones,
                    "c": ctx.const(0b1011 & m), "xy": ctx.add(x, y), "rx": ctx.rotl(x, 1), "negx": ctx.neg(x)}

            def pv(name: str, vx: int, vy: int, m: int = m, w: int = w) -> int:
                return {"x": vx, "y": vy, "nx": ~vx & m, "0": 0, "1s": m, "c": 0b1011 & m,
                        "xy": (vx + vy) & m, "rx": ((vx << 1) | (vx >> (w - 1))) & m, "negx": -vx & m}[name]

            names = list(pool)
            for op, ar in ARITY.items():
                for combo in itertools.product(names, repeat=ar):
                    ks = {"ROTL": (1, 3, w), "ROTR": (1, 3, w), "MULC": (0, 1, 3, m, m - 2)}
                    for k in ks.get(op, (0,)):
                        nid = _build(ctx, op, [pool[c] for c in combo], k)
                        for vx in range(1 << w):
                            for vy in range(1 << w):
                                want = _sem(op, [pv(c, vx, vy) for c in combo], k, w)
                                got = ctx.evaluate(nid, {0: vx, 1: vy})
                                self.assertEqual(got, want, (w, op, combo, k, vx, vy, got, want))

    def test_hash_consing_and_alias_cancellation(self) -> None:
        ctx = Ctx(32)
        a, b = ctx.reg(3), ctx.reg(4)
        self.assertEqual(ctx.add(a, b), ctx.add(b, a))
        self.assertEqual(ctx.maj(a, b, ctx.reg(5)), ctx.maj(ctx.reg(5), b, a))
        self.assertEqual(ctx.sub(ctx.rotr(a, 7), ctx.rotr(a, 7)), ctx.zero)
        self.assertEqual(ctx.rotl(ctx.rotr(a, 5), 5), a)
        self.assertEqual(ctx.not_(ctx.not_(a)), a)
        self.assertEqual(ctx.neg(ctx.neg(a)), a)
        self.assertEqual(ctx.mux(a, ctx.ones, ctx.zero), a)
        self.assertEqual(ctx.mux(a, ctx.zero, ctx.ones), ctx.not_(a))
        self.assertEqual(ctx.regs(ctx.add(a, ctx.mux(b, a, ctx.const(9)))), {3, 4})

    def test_random_expressions_against_shadow(self) -> None:
        rng = random.Random(4711)
        for w in (8, 32):
            ctx = Ctx(w)
            m = ctx.mask
            for _ in range(400):
                leaves = [("reg", r) for r in range(3)] + [("const", rng.getrandbits(w)), ("const", 0),
                                                         ("const", m)]
                exprs: list[tuple[int, object]] = []
                for kind, v in leaves:
                    exprs.append((ctx.reg(v) if kind == "reg" else ctx.const(v), (kind, v)))
                for _ in range(12):
                    op = rng.choice(list(ARITY))
                    picks = [rng.choice(exprs) for _ in range(ARITY[op])]
                    if rng.random() < 0.3 and ARITY[op] >= 2:
                        picks[1] = picks[0]
                    k = rng.randrange(1, w + 1)
                    nid = _build(ctx, op, [p[0] for p in picks], k)
                    exprs.append((nid, (op, k, [p[1] for p in picks])))

                def shadow(t: object, env: dict[int, int], m: int = m, w: int = w) -> int:
                    if t[0] == "reg":  # type: ignore[index]
                        return env[t[1]]  # type: ignore[index]
                    if t[0] == "const":  # type: ignore[index]
                        return t[1] & m  # type: ignore[index]
                    op, k, subs = t  # type: ignore[misc]
                    return _sem(op, [shadow(s, env) for s in subs], k, w)

                for _ in range(8):
                    env = {r: rng.getrandbits(w) for r in range(3)}
                    for nid, tree in exprs:
                        self.assertEqual(ctx.evaluate(nid, env), shadow(tree, env))

    def test_normalize_sum_is_exact_and_cancels(self) -> None:
        rng = random.Random(99)
        for w in (8, 32):
            ctx = Ctx(w)
            x, y, z = ctx.reg(0), ctx.reg(1), ctx.reg(2)
            e = ctx.sub(ctx.add(ctx.rotl(x, 3), ctx.neg(y)), ctx.sub(ctx.rotl(x, 3), ctx.mux(z, x, y)))
            n = ctx.normalize_sum(e)
            self.assertEqual(ctx.regs(n), {0, 1, 2})
            cancel = ctx.normalize_sum(ctx.sub(ctx.add(x, ctx.mulc(y, 3)), ctx.add(ctx.mulc(y, 3), x)))
            self.assertEqual(cancel, ctx.zero)
            only_z = ctx.normalize_sum(ctx.sub(ctx.add(x, z), x))
            self.assertEqual(ctx.regs(only_z), {2})
            for _ in range(200):
                env = {r: rng.getrandbits(w) for r in range(3)}
                self.assertEqual(ctx.evaluate(n, env), ctx.evaluate(e, env))


if __name__ == "__main__":
    unittest.main()
