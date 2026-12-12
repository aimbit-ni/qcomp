"""qcomp M5: automatic tearing (free words, core, residuals), plan hash independence from construction history,
noise-concentration proxy, Garwood intervals.
"""
from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.design import load_design
from qcomp.equations import build_system
from qcomp.plan import build_plan
from qcomp.stats import garwood
from qcomp.tearing import enumerate_candidates, noise_overlap

DESIGNS = ROOT / "designs"


def _auto(fname: str):
    d = load_design(DESIGNS / fname)
    return d, dataclasses.replace(d, forced_free=(), forced_cores=(), forced_residuals=())


class TestQcompTearing(unittest.TestCase):
    def test_tearing_finds_the_hand_solvers_choices(self) -> None:
        for fname, frees in (("n29.toml", {(2,)}), ("n30.toml", {(0,)}), ("n31.toml", {(0, 18, 26), (15, 18, 26)})):
            hand, auto = _auto(fname)
            cands, stats = enumerate_candidates(auto)
            self.assertEqual({c.free for c in cands}, frees, (fname, {c.free for c in cands}))
            want = (set(hand.forced_free), set(hand.forced_cores[0]), set(hand.forced_residuals[0]))
            self.assertTrue(any((set(c.free), set(c.core), set(c.residuals)) == want for c in cands), fname)
            self.assertEqual(stats["valid"], len(cands))
            self.assertGreater(len(cands), 0)
            self.assertTrue(all(c.features["d"] <= 3 for c in cands))
            scores = [c.heuristic_score for c in cands]
            self.assertEqual(scores, sorted(scores))

    def test_plan_hash_independent_of_history(self) -> None:
        d = load_design(DESIGNS / "n30.toml")
        fresh = build_plan(d).sha256()
        s = build_system(d)
        for core, res in (((9, 8), ("C18", "C24")), ((14, 24), ("C18", "C24")), ((8, 24), ("C18", "C28"))):
            try:
                build_plan(dataclasses.replace(d, forced_cores=(core,), forced_residuals=(res,)), s)
            except ValueError:
                pass
        self.assertEqual(build_plan(d, s).sha256(), fresh)

    def test_noise_overlap_orders_known_cases(self) -> None:
        d = load_design(DESIGNS / "n29.toml")
        plan = build_plan(d)
        a = noise_overlap(plan, samples=200, seed=5)
        b = noise_overlap(plan, samples=200, seed=5)
        self.assertEqual(a, b)
        self.assertTrue(0.3 < a <= 1.0)

    def test_garwood_reference_values(self) -> None:
        for k, lo, hi in ((0, 0.0, 3.6889), (1, 0.0253, 5.5716), (10, 4.7954, 18.3904)):
            a, b = garwood(k)
            self.assertTrue(abs(a - lo) < 1e-3 and abs(b - hi) < 1e-3, (k, a, b))


if __name__ == "__main__":
    unittest.main()
