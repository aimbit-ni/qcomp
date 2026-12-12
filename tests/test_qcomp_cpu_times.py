"""Check additive CPU accounting and wall-clock time invariants for direct and core solvers."""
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
from qcomp.verify import verify_block

TARGET = "569fae40d764447e70ada721c2af1a70"


class TestQcompCpuTimes(unittest.TestCase):
    def test_search_cpu_partition_is_additive_and_independent_of_wall_field(self) -> None:
        for direct in (False, True):
            design = load_design(ROOT / "designs/n31.toml")
            if direct:
                design = dataclasses.replace(design, steps=16, bindings={},
                                             forced_free=tuple(range(12)), forced_cores=(),
                                             forced_residuals=())
            else:
                design = dataclasses.replace(design, forced_cores=((21, 24),),
                                             forced_residuals=(("C18", "C28"),))
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "build"
                build_design(design, folder)
                command = [str(folder / "solver"), f"target={TARGET}", "seed=7", "seconds=2",
                           "max_inst=1", "first=0", "samples=4096", "holdout=64", "planted=64",
                           "ts=64", "kmax=8", "progress=0", "print_hits=10"]
                completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
            records = [json.loads(line) for line in completed.stdout.splitlines()]
            summary = next(record for record in records if record["type"] == "summary")
            self.assertTrue(summary["cpu_search"] >= 0 and summary["cpu_startup"] >= 0)
            self.assertLessEqual(abs(summary["cpu_search"] + summary["cpu_startup"] - summary["cpu"]), 0.000002)
            self.assertTrue(summary["t_search"] >= 0 and summary["t"] >= summary["t_search"] - 0.001)
            self.assertEqual(summary["bugs"], 0)
            for record in records:
                if record["type"] == "hit":
                    self.assertTrue(verify_block("md5", design.steps, TARGET, record["block"])["ok"])


if __name__ == "__main__":
    unittest.main()
