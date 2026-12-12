"""qcomp M4: generated C solver for the N29 design. Schedule of the outer walk, a short run on the E138 main target,
fresh reference verification of the hit, strict argument parsing, and the negative control "corrupted ideal model ->
startup abort (exit 4)".
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.build import build, default_cc
from qcomp.codegen_c import RUNTIME_DIR, generate, schedule
from qcomp.design import load_design
from qcomp.modlin import N32
from qcomp.plan import build_plan
from qcomp.verify import verify_block

DESIGN = ROOT / "designs/n29.toml"
MAIN = "569fae40d764447e70ada721c2af1a70"


def _lines(text: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for ln in text.splitlines():
        rec = json.loads(ln)
        out.setdefault(rec["type"], []).append(rec)
    return out


class TestQcompCodegen(unittest.TestCase):
    def test_schedule_n29(self) -> None:
        plan = build_plan(load_design(DESIGN))
        got = [(s.kind, s.var) for s in schedule(plan)]
        self.assertEqual(got, [("total", 0), ("total", 1), ("free", 2), ("total", 3), ("total", 4), ("total", 5),
                               ("masked", 24), ("total", 9), ("total", 10)])

    def test_generated_solver_finds_verified_preimage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "b"
            info = build(DESIGN, out)
            self.assertEqual(info["warnings"], 0)
            res = subprocess.run([str(out / "solver"), f"target={MAIN}", "seed=7", "seconds=5", "first=1"],
                                 capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            rec = _lines(res.stdout)
            tab = rec["table"][0]
            self.assertTrue(tab["lambda_ok"] == 1 and tab["inverse_ok"] == 1)
            self.assertEqual(tab["planted_mismatch"], 0)
            self.assertEqual(tab["planted_recovered"], tab["planted_in_table"])
            self.assertGreater(tab["planted_in_table"], 0)
            self.assertGreater(tab["planted_alias"], 0)
            summ = rec["summary"][0]
            self.assertTrue(summ["bugs"] == 0 and summ["hits"] >= 1 and summ["stop"] == "first")
            hit = rec["hit"][0]
            v = verify_block("md5", 29, MAIN, hit["block"])
            self.assertTrue(v["ok"], v)
            self.assertFalse(verify_block("md5", 28, MAIN, hit["block"])["ok"])
            bad = subprocess.run([str(out / "solver"), f"target={MAIN}", "sedd=1"],
                                 capture_output=True, text=True, check=False)
            self.assertTrue(bad.returncode == 2 and "unknown argument" in bad.stderr)
            bad = subprocess.run([str(out / "solver"), "target=569fae40"],
                                 capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)
            bad = subprocess.run([str(out / "solver"), f"target={MAIN}", "seconds=1x"],
                                 capture_output=True, text=True, check=False)
            self.assertEqual(bad.returncode, 2)

    def test_corrupted_model_aborts_at_startup(self) -> None:
        plan = build_plan(load_design(DESIGN))
        lam = plan.variants[0].model.lam
        lam[0][0] = (lam[0][0] * 2) % N32
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "solver.c"
            src.write_text(generate(plan))
            (Path(tmp) / "qrt.h").write_text((RUNTIME_DIR / "qrt.h").read_text())
            subprocess.run([default_cc(), "-O2", "-o", str(Path(tmp) / "solver"), str(src)],
                           check=True, timeout=300)
            res = subprocess.run([str(Path(tmp) / "solver"), f"target={MAIN}", "seed=1", "seconds=5"],
                                 capture_output=True, text=True, timeout=60, check=False)
            self.assertEqual(res.returncode, 4, res.stdout[-2000:])
            tab = _lines(res.stdout)["table"][0]
            self.assertTrue(tab["cov_holdout"] < 0.01 and tab["lambda_ok"] == 0)
            self.assertNotIn("hit", _lines(res.stdout))


if __name__ == "__main__":
    unittest.main()
