"""qcomp M2: equation system and structure against padm9 goldens and the hand solvers z29/z30/z31;
pivot rules R1-R4 checked numerically (32 bit) and exhaustively (8 bit).
"""
from __future__ import annotations

import itertools
import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.design import Design, load_design, parse_bindings
from qcomp.equations import build_system
from qcomp.ir import Ctx
from qcomp.spec import get_spec
from qcomp.structure import classify_pivot, decompose, eliminate

GOLD = json.loads((ROOT / "tests/data/padm9_goldens.json").read_text())
DESIGNS = ROOT / "designs"


def _design(n: int, cfg: str) -> Design:
    return Design("x", get_spec("md5"), n, parse_bindings(cfg, n), {"source": "-", "sha256": "-"})


HAND = {
    "n29.toml": ({"C25": 21, "C22": 11, "C18": 17, "C21": 6}, ("C17",)),
    "n30.toml": ({"C25": 14, "C22": 11, "C28": 9, "C21": 8}, ("C18", "C24")),
    "n31.toml": ({"C21": 21, "C24": 24, "C28": 11, "C22": 14}, ("C18", "C25")),
}


def _env(s, rng: random.Random) -> dict[int | str, int]:
    return {r: rng.getrandbits(32) for r in range(-4, s.steps)}


class TestQcompStructure(unittest.TestCase):
    def test_incidence_equals_padm9_for_53_designs(self) -> None:
        compared = 0
        for item in GOLD["designs"] + GOLD["random"]:
            s = build_system(_design(item["steps"], item["cfg"]))
            ours = {e.name: sorted(e.unknowns) for e in s.equations}
            for nm in s.identities + [e.name for e in s.preconditions]:
                ours[nm] = []
            for nm, pv in item["show"].items():
                self.assertEqual(sorted(pv), ours[nm], (item["steps"], item["cfg"], nm))
                compared += 1
        self.assertEqual(compared, 802)

    def test_blocks_equal_padm9_for_the_e289_designs(self) -> None:
        for item in GOLD["designs"]:
            d = load_design(DESIGNS / item["file"])
            blocks = decompose(build_system(d), set(d.forced_free))
            multi = sorted(sorted(b.equations) for b in blocks if b.size > 1)
            singles = sorted(b.equations[0] for b in blocks if b.size == 1)
            self.assertEqual(multi, item["blocks"]["multi"], item["file"])
            self.assertEqual(singles, sorted(item["blocks"]["singles"]), item["file"])

    def test_forced_cores_reproduce_hand_solver_chains(self) -> None:
        for fname, (chain, residuals) in HAND.items():
            d = load_design(DESIGNS / fname)
            s = build_system(d)
            blocks = decompose(s, set(d.forced_free))
            big = [b for b in blocks if b.size > 1]
            self.assertEqual(len(big), 1)
            el = eliminate(s, big[0], d.forced_cores[0], d.forced_residuals[0])
            self.assertEqual({nm: v for nm, v, _ in el.steps}, chain, fname)
            self.assertEqual(sorted(el.residuals), sorted(residuals))

    def test_total_pivots_solve_their_equations_exactly(self) -> None:
        rng = random.Random(31)
        for fname in HAND:
            d = load_design(DESIGNS / fname)
            s = build_system(d)
            for b in decompose(s, set(d.forced_free)):
                if b.size != 1:
                    continue
                e = s.equation(b.equations[0])
                p = classify_pivot(s.ctx, e.residual, b.variables[0], tag=e.name)
                if p.kind != "total":
                    continue
                for _ in range(50):
                    env = _env(s, rng)
                    env[p.var] = s.ctx.evaluate(p.inverse, env)
                    self.assertEqual(s.ctx.evaluate(e.residual, env), 0, (fname, e.name))

    def test_masked_pivots_of_the_designs(self) -> None:
        rng = random.Random(29)
        expect = {"n29.toml": ("C27", 24), "n31.toml": ("C19", 17)}
        for fname, (ename, var) in expect.items():
            d = load_design(DESIGNS / fname)
            s = build_system(d)
            ctx = s.ctx
            e = s.equation(ename)
            p = classify_pivot(ctx, e.residual, var, tag=ename)
            self.assertTrue(p.kind == "masked" and p.rules[0] == "R4" and p.active is not None)
            helper = None
            for u in sorted(ctx.regs(e.residual) - {var}):
                q = classify_pivot(ctx, e.residual, u)
                if q.kind == "total":
                    helper = q
                    break
            self.assertIsNotNone(helper, fname)
            for _ in range(300):
                env = _env(s, rng)
                if fname == "n29.toml":
                    self.assertEqual(ctx.evaluate(p.neutral_mask, env), ~(env[25] ^ env[26]) & 0xFFFFFFFF)
                else:
                    self.assertEqual(ctx.evaluate(p.neutral_mask, env), env[15])
                env[helper.var] = ctx.evaluate(helper.inverse, env)
                self.assertEqual(ctx.evaluate(e.residual, env), 0)
                self.assertEqual(ctx.evaluate(p.condition, env), 0)
                x = ctx.evaluate(p.active, env)
                env2 = dict(env)
                env2[p.neutral_param] = x & ctx.evaluate(p.neutral_mask, env)
                del env2[var]
                self.assertEqual(ctx.evaluate(p.inverse, env2), env[var])
                for _ in range(3):
                    env2[p.neutral_param] = rng.getrandbits(32)
                    env3 = dict(env2)
                    env3[var] = ctx.evaluate(p.inverse, env2)
                    self.assertEqual(ctx.evaluate(e.residual, env3), 0)

    def test_rule_r4_exhaustive_8bit(self) -> None:
        rng = random.Random(5)
        for form in range(4):
            ctx = Ctx(8)
            x, s, a, y = ctx.reg(0), ctx.reg(1), ctx.reg(2), ctx.reg(3)
            rx = ctx.rotl(ctx.add(x, a), 3)
            node = [ctx.mux(s, rx, a), ctx.mux(rx, s, a), ctx.maj(rx, s, a), ctx.or_(rx, s)][form]
            e = ctx.sub(ctx.xor(node, a), y)
            p = classify_pivot(ctx, e, 0)
            self.assertIn(p.kind, ("masked", "total"))
            for _ in range(60):
                env = {1: rng.getrandbits(8), 2: rng.getrandbits(8), 3: rng.getrandbits(8)}
                sols = {v for v in range(256) if ctx.evaluate(e, {**env, 0: v}) == 0}
                if p.kind == "total":
                    self.assertEqual(sols, {ctx.evaluate(p.inverse, env)})
                    continue
                if ctx.evaluate(p.condition, env) != 0:
                    self.assertFalse(sols)
                    continue
                mask = ctx.evaluate(p.neutral_mask, env)
                got = set()
                for pat in range(256):
                    if pat & ~mask & 0xFF:
                        continue
                    got.add(ctx.evaluate(p.inverse, {**env, p.neutral_param: pat}))
                self.assertEqual(got, sols, (form, env))

    def test_rule_r3_odd_additive_coefficient(self) -> None:
        ctx = Ctx(32)
        x, c = ctx.reg(0), ctx.reg(1)
        e = ctx.normalize_sum(ctx.sub(ctx.add(ctx.add(x, x), ctx.add(x, c)), ctx.const(12345)))
        p = classify_pivot(ctx, e, 0)
        self.assertTrue(p.kind == "total" and p.rules == ["R1"])
        raw = ctx.sub(ctx.add(ctx.add(x, x), ctx.add(x, c)), ctx.const(12345))
        self.assertEqual(classify_pivot(ctx, raw, 0).rules, ["R3"])
        rng = random.Random(1)
        for _ in range(100):
            env = {1: rng.getrandbits(32)}
            env[0] = ctx.evaluate(p.inverse, env)
            self.assertEqual(ctx.evaluate(e, env), 0)
        even = ctx.normalize_sum(ctx.sub(ctx.add(x, x), c))
        self.assertEqual(classify_pivot(ctx, even, 0).kind, "none")
        for combo in itertools.product([0, 1], repeat=2):
            self.assertEqual(classify_pivot(ctx, ctx.add(ctx.rotl(x, 5), ctx.const(combo[0])), 0).kind, "total")


if __name__ == "__main__":
    unittest.main()
