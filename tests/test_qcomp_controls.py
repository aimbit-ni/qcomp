"""qcomp M7: positive and negative controls.

Positive control: verified N29/N30/N31 preimage blocks satisfy the design bindings and all equations of qcomp's
equation system, and their forward state equals the target; one flipped bit breaks this.
Negative controls of verification: a fake reference that prints "match": true but exits with 1 is a failure;
a manipulated block or a wrong step count is a failure.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.design import load_design, resolve
from qcomp.equations import build_system
from qcomp.spec import forward, state_le_hex
from qcomp.verify import verify_block

DESIGNS = ROOT / "designs"
CONTROLS = json.loads((ROOT / "tests/data/positive_controls.json").read_text())


def _check(design, system, q: dict[int, int], target: str) -> tuple[bool, bool, bool]:
    spec, n = design.spec, design.steps
    binds = True
    for r in design.bindings:
        kind, val = resolve(design.bindings, r)
        want = val if kind == "const" else q[val]
        binds = binds and q[r] == want
    env: dict[int | str, int] = dict(q)
    eqs = all(system.ctx.evaluate(e.residual, env) == 0 for e in system.equations + system.preconditions)
    return binds, eqs, state_le_hex(spec, q, n) == target


class TestQcompControls(unittest.TestCase):
    def test_positive_control_known_blocks(self) -> None:
        designs = {n: load_design(DESIGNS / f"n{n}.toml") for n in (29, 30, 31)}
        systems = {n: build_system(d) for n, d in designs.items()}
        self.assertGreaterEqual(len(CONTROLS), 12)
        for idx, row in enumerate(CONTROLS):
            n = row["steps"]
            d, s = designs[n], systems[n]
            words = list(struct.unpack("<16I", bytes.fromhex(row["block_hex"])))
            q = forward(d.spec, words, n)
            self.assertEqual(_check(d, s, q, row["target_state_le_hex"]), (True, True, True), (n, row["run_id"]))
            bit = (idx * 37 + n) % 512
            words[bit // 32] ^= 1 << (bit % 32)
            flipped = _check(d, s, forward(d.spec, words, n), row["target_state_le_hex"])
            self.assertFalse(all(flipped), (n, row["run_id"], bit))

    def test_fake_reference_and_manipulated_blocks_fail(self) -> None:
        row = CONTROLS[0]
        target, block = row["target_state_le_hex"], row["block_hex"]
        self.assertTrue(verify_block("md5", row["steps"], target, block)["ok"])
        self.assertFalse(verify_block("md5", row["steps"] + 1, target, block)["ok"])
        self.assertFalse(verify_block("md5", row["steps"] - 1, target, block)["ok"])
        bad = block[:-2] + ("00" if block[-2:] != "00" else "01")
        self.assertFalse(verify_block("md5", row["steps"], target, bad)["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake_reference.py"
            fake.write_text("import json, sys\n"
                            f"print(json.dumps({{'match': True, 'steps': {row['steps']}, 'state_le_hex': '{target}', "
                            f"'target_state_le_hex': '{target}'}}))\nsys.exit(1)\n")
            rec = verify_block("md5", row["steps"], target, block, reference=fake)
            self.assertTrue(not rec["ok"] and "exit0" in rec["reason"])


if __name__ == "__main__":
    unittest.main()
