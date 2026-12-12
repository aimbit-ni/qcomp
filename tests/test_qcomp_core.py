"""qcomp M3: core problems of the three E289 designs. Anchors of the hand solvers (z29 lambda, z30/z31
determinants and gcd with 2^32-1, up to sign), automatic couplings, model-free cross-check of Lambda and
exactness of the coupling treatments.
"""
from __future__ import annotations

import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.design import load_design
from qcomp.equations import build_system
from qcomp.idealmod import ideal_model, model_free_lambda
from qcomp.modlin import N32, det
from qcomp.muxlib import build_core_problem, treated_residuals, variant_choices
from qcomp.structure import decompose, eliminate

DESIGNS = ROOT / "designs"
ANCHORS = {"n29.toml": ({0x619F7E5F}, 3), "n30.toml": ({0xED80E554, 0xE5805D54}, 3),
           "n31.toml": ({0x3A3B7F06, 0x5B3BFF05}, 5)}


def _core(fname: str):
    d = load_design(DESIGNS / fname)
    s = build_system(d)
    big = next(b for b in decompose(s, set(d.forced_free)) if b.size > 1)
    el = eliminate(s, big, d.forced_cores[0], d.forced_residuals[0])
    return s, build_core_problem(s, big, el)


def _params(cp) -> tuple[str, ...]:
    return tuple(sorted(str(c.param) for c in cp.couplings if c.kind == "guess"))


class TestQcompCore(unittest.TestCase):
    def test_anchor_determinants_and_gcd(self) -> None:
        for fname, (anchors, g) in ANCHORS.items():
            s, cp = _core(fname)
            dets = set()
            for ch in variant_choices(cp):
                im = ideal_model(s.ctx, treated_residuals(cp, ch), cp.core, _params(cp))
                dt = det(im.lam, N32)
                self.assertEqual(math.gcd(dt, N32), g, fname)
                dets.add(min(dt, (-dt) % N32))
            self.assertEqual(dets, {min(a, (-a) % N32) for a in anchors}, (fname, [hex(x) for x in dets]))

    def test_couplings_found_automatically(self) -> None:
        kinds = {}
        for fname in ANCHORS:
            _, cp = _core(fname)
            kinds[fname] = sorted(c.kind for c in cp.couplings)
        self.assertEqual(kinds, {"n29.toml": [], "n30.toml": ["fatal"], "n31.toml": ["fatal", "guess"]})
        s, cp = _core("n31.toml")
        g = next(c for c in cp.couplings if c.kind == "guess")
        ctx = s.ctx
        rng = random.Random(3)
        for _ in range(200):
            env = {r: rng.getrandbits(32) for r in range(-4, s.steps)}
            self.assertEqual(ctx.evaluate(g.mask, env), env[7] ^ env[8])
            self.assertEqual(ctx.evaluate(g.node, env),
                             ctx.evaluate(g.const, env) ^ (ctx.evaluate(g.active, env) & ctx.evaluate(g.mask, env)))

    def test_model_free_lambda_agrees(self) -> None:
        for fname in ANCHORS:
            s, cp = _core(fname)
            params = _params(cp)
            for ch in variant_choices(cp):
                tr = treated_residuals(cp, ch)
                im = ideal_model(s.ctx, tr, cp.core, params)

                def sample(r: random.Random, s=s, params=params) -> dict[int | str, int]:
                    env: dict[int | str, int] = {q: r.getrandbits(32) for q in range(-4, s.steps)}
                    for p in params:
                        env[p] = r.getrandbits(32)
                    return env

                lam, share = model_free_lambda(s.ctx, tr, cp.core, sample, random.Random(7), samples=300)
                self.assertTrue(lam == im.lam and share >= 0.2, (fname, share))

    def test_treatments_are_exact_when_their_assumption_holds(self) -> None:
        s, cp = _core("n31.toml")
        ctx = s.ctx
        fatal = next(c for c in cp.couplings if c.kind == "fatal")
        guess = next(c for c in cp.couplings if c.kind == "guess")
        rng = random.Random(11)
        for i, ch in enumerate(variant_choices(cp)):
            tr = treated_residuals(cp, ch)
            repl = fatal.variants[ch[fatal.node]][1]
            forced = [ctx.substitute(e, {fatal.node: repl}) for _, e in cp.residuals]
            for _ in range(100):
                env: dict[int | str, int] = {r: rng.getrandbits(32) for r in range(-4, s.steps)}
                env[str(guess.param)] = ctx.evaluate(guess.node, env)
                self.assertEqual([ctx.evaluate(e, env) for e in tr], [ctx.evaluate(e, env) for e in forced], i)


if __name__ == "__main__":
    unittest.main()
