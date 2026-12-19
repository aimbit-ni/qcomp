"""Unit and end-to-end C11 compilation tests for `qcomp.synth` (v0.4):
  - Pass 0: DirectPeelPlan (MD4 N=44 G44W) + live arbitrary-target solve + fresh verify
  - Pass A: BitDpCarryPlan (MD4 N=39 CarryPair) + minimized Kogge-Stone synthesis + C11 self-test
  - Pass B: TwoConeMitmPlan (MD4 N=45 G45W-MITM) + C11 self-test
  - Pass C: HalfSplitCrtPlan (mod 65537 CRT selector join) + 35/35 C11 parity self-test
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.synth import (
    BitDpCarryPlan,
    DirectPeelPlan,
    HalfSplitCrtPlan,
    TwoConeMitmPlan,
    compile_c,
    emit_c_for_plan,
    synthesize_spec,
)
from qcomp.synth.verify import verify_md4_preimage

SPECS_DIR = ROOT / "designs" / "synth"


class TestQcompSynth(unittest.TestCase):
    def test_pass_a_bitdp_kogge_stone_synthesis_and_c_selftest(self) -> None:
        plan = synthesize_spec(SPECS_DIR / "md4_n39_carrypair.json")
        self.assertIsInstance(plan, BitDpCarryPlan)
        assert isinstance(plan, BitDpCarryPlan)
        self.assertEqual(plan.ks.g_c, "((~A) & B)")
        self.assertEqual(plan.ks.k_c, "((~A) | B)")
        self.assertEqual(plan.ks.verified_truth_table_rows, 32)
        self.assertEqual(plan.ks.verified_word_trials, 1000)

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "n39.c"
            bin_path = Path(td) / "n39"
            c_path.write_text(emit_c_for_plan(plan))
            compile_c(c_path, bin_path)
            res = subprocess.run([str(bin_path), "--self-test"], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("self-test OK", res.stdout)

    def test_pass_0_direct_peel_live_solve_and_fresh_verify(self) -> None:
        plan = synthesize_spec(SPECS_DIR / "md4_n44_g44w.json")
        self.assertIsInstance(plan, DirectPeelPlan)

        target_hex = hashlib.sha256(b"op4-synth-md4-n44").hexdigest()[:32]
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "n44.c"
            bin_path = Path(td) / "n44"
            c_path.write_text(emit_c_for_plan(plan))
            compile_c(c_path, bin_path)
            st = subprocess.run([str(bin_path), "--self-test"], capture_output=True, text=True, check=False)
            self.assertEqual(st.returncode, 0, st.stderr)

            run = subprocess.run(
                [str(bin_path), "physical", target_hex, "4", "1"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            m = re.search(r"block_hex=([0-9a-fA-F]{128})", run.stdout)
            self.assertIsNotNone(m, run.stdout)
            assert m is not None
            ok, msg = verify_md4_preimage(m.group(1), 44, target_hex, "physical_no_feedforward")
            self.assertTrue(ok, msg)

    def test_pass_b_two_cone_mitm_synthesis_and_c_selftest(self) -> None:
        plan = synthesize_spec(SPECS_DIR / "md4_n45_g45w_mitm.json")
        self.assertIsInstance(plan, TwoConeMitmPlan)
        assert isinstance(plan, TwoConeMitmPlan)
        self.assertEqual(plan.join_eq.name, "E28")

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "n45.c"
            bin_path = Path(td) / "n45"
            c_path.write_text(emit_c_for_plan(plan))
            compile_c(c_path, bin_path)
            st = subprocess.run([str(bin_path), "--self-test"], capture_output=True, text=True, check=False)
            self.assertEqual(st.returncode, 0, st.stderr)
            self.assertIn("self-test OK", st.stdout)

    def test_pass_c_halfsplit_crt_join_and_cli(self) -> None:
        plan = synthesize_spec(SPECS_DIR / "ring_selector_crt.json")
        self.assertIsInstance(plan, HalfSplitCrtPlan)
        assert isinstance(plan, HalfSplitCrtPlan)
        self.assertGreater(plan.gain_bits, 5.5)

        cli = subprocess.run(
            [sys.executable, "-m", "qcomp", "synth", "analyze", str(SPECS_DIR / "ring_selector_crt.json")],
            capture_output=True,
            text=True,
            cwd=ROOT,
            check=False,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("HalfSplitCrtPlan", cli.stdout)

        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "crt.c"
            bin_path = Path(td) / "crt"
            c_path.write_text(emit_c_for_plan(plan))
            compile_c(c_path, bin_path)
            st = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(st.returncode, 0, st.stderr)
            self.assertIn("35/35", st.stdout)


if __name__ == "__main__":
    unittest.main()
