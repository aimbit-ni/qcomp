"""qcomp M7: language check and claim block (refuses missing fields and banned phrasing), CLI smoke test."""
from __future__ import annotations

import dataclasses
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.report import Claim, language_check

GOOD = Claim(
    hash="MD5 compression function, step-reduced",
    steps="29 (steps 0..28)",
    iv="standard IV",
    block="raw 64-byte block, no padding",
    state="state before feed-forward",
    kind="preimage (any block M with C_N(M) = T)",
    free_bits="512",
    target_provenance="E138 n28-t00, Random(20260830)",
    seed="29901",
    method="qcomp v0.3, automatic",
    budget="1 core, <= 60 s per target",
    evidence="conf_*/n29_conf.jsonl",
)


class TestQcompReport(unittest.TestCase):
    def test_language_check_flags_banned_phrasings(self) -> None:
        bad = "This is impossible. The approach fails. 64 rounds of full MD5. It is unsolvable."
        found = {h["match"].lower() for h in language_check(bad)}
        self.assertTrue({"impossible", "fails", "rounds", "full md5", "unsolvable"} <= found, found)
        ok = "Not reached by approach A up to budget B; approach C remains untested. 29 steps, step-reduced."
        self.assertEqual(language_check(ok), [])

    def test_claim_block_refuses_missing_fields_and_banned_words(self) -> None:
        self.assertIn("Claim", GOOD.text())
        for field in ("seed", "budget", "target_provenance"):
            with self.assertRaises(ValueError) as ctx:
                dataclasses.replace(GOOD, **{field: " "}).text()
            self.assertIn(field, str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            dataclasses.replace(GOOD, hash="full MD5").text()
        self.assertIn("banned", str(ctx.exception))

    def test_cli_plan_and_language(self) -> None:
        res = subprocess.run([sys.executable, "-m", "qcomp", "plan", "--design",
                              str(ROOT / "designs/n29.toml")],
                             capture_output=True, text=True, cwd=ROOT, timeout=120, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('"design_sha256"', res.stdout)
        bad = subprocess.run([sys.executable, "-m", "qcomp", "check-language", str(Path(__file__))],
                             capture_output=True, text=True, cwd=ROOT, timeout=60, check=False)
        self.assertEqual(bad.returncode, 1)  # this file contains the banned examples on purpose


if __name__ == "__main__":
    unittest.main()
