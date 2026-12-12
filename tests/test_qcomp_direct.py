"""qcomp v0.3: plans without a core (every outer instance determines all registers) and post-core steps.

N22 without bindings: 12 free words, all six equations explicit -> core-free plan; the solver's first hit is verified
in a fresh reference process. N28 (E291 design): core d = 2 with a post-core total pivot.
"""
from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.build import build_design
from qcomp.design import load_design
from qcomp.plan import build_plan
from qcomp.tearing import enumerate_candidates
from qcomp.verify import verify_block

DESIGNS = ROOT / "designs"
MAIN = "569fae40d764447e70ada721c2af1a70"


def _best(n: int):
    d = load_design(DESIGNS / f"n{n}.toml")
    cands, _ = enumerate_candidates(d)
    c = min(cands, key=lambda c: (c.heuristic_score, c.features["d"]))
    return dataclasses.replace(d, forced_free=c.free, forced_cores=((c.core,) if c.core else ()),
                               forced_residuals=((c.residuals,) if c.residuals else ())), c


class TestQcompDirect(unittest.TestCase):
    def _run(self, dsg, n: int) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            build_design(dsg, Path(tmp) / "b")
            res = subprocess.run([str(Path(tmp) / "b/solver"), f"target={MAIN}", "seed=3", "seconds=5", "first=1",
                                  "progress=0"], capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(res.returncode, 0, res.stdout[-2000:])
        recs = [json.loads(x) for x in res.stdout.splitlines() if x.strip()]
        summ = next(x for x in recs if x["type"] == "summary")
        hit = next(x for x in recs if x["type"] == "hit")
        self.assertTrue(summ["bugs"] == 0 and summ["stop"] == "first")
        self.assertTrue(verify_block("md5", n, MAIN, hit["block"])["ok"])
        self.assertFalse(verify_block("md5", n - 1, MAIN, hit["block"])["ok"])
        return summ

    def test_core_free_plan_n22(self) -> None:
        dsg, c = _best(22)
        self.assertTrue(c.features["d"] == 0 and c.free == tuple(range(12)))
        plan = build_plan(dsg)
        self.assertTrue(plan.core is None and not plan.variants)
        self._run(dsg, 22)

    def test_post_core_step_n28(self) -> None:
        dsg, _ = _best(28)
        plan = build_plan(dsg)
        self.assertTrue(plan.core is not None and len(plan.core.core) == 2 and plan.post)
        self.assertTrue(all(s.kind == "total" for s in plan.post))
        self._run(dsg, 28)


if __name__ == "__main__":
    unittest.main()
