"""Q6 runtime: partial-coordinate filtering and a fused, order-preserving outer filter."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.build import CFLAGS, build_design, default_cc
from qcomp.codegen_c import RUNTIME_DIR, _outer_walk, _solve_fn
from qcomp.design import load_design
from qcomp.ir import Ctx
from qcomp.modlin import ModSystem
from qcomp.plan import OuterStep
from qcomp.verify import verify_block

MAIN = "569fae40d764447e70ada721c2af1a70"


def _compile(source: str, folder: Path) -> Path:
    source_path = folder / "check.c"
    source_path.write_text(source)
    binary = folder / "check"
    subprocess.run([default_cc(), *CFLAGS, "-I", str(RUNTIME_DIR), str(source_path), "-o", str(binary)],
                   capture_output=True, text=True, check=True, timeout=60)
    return binary


class TestQcompRuntimeQ6(unittest.TestCase):
    def test_partial_coordinates_preserve_random_ir_and_zero_aliases(self) -> None:
        solver = ModSystem.build([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        variant = SimpleNamespace(solver=solver, label="synthetic")
        source = '''#include "qrt.h"
#define DCORE 3
static uint32_t entries[3] = {0, 0, 0}, offsets[2] = {0, 1};
static uint32_t *TX[1] = {entries}, *GOFF[1] = {offsets};
static uint64_t GROUPS, CANDS, GP_TRY, GP_SKIP, CORE_COORDS, checksum, hits;
static int PREFILTER;
static uint32_t active(const uint32_t *coordinates) {
    return (coordinates[0] ^ rotl32(coordinates[1], 11)) + 0x71842039u;
}
static int guess_precheck_0(const uint32_t *coordinates, const uint32_t *guesses) {
    return (active(coordinates) & 0x83010189u) == guesses[0];
}
static void on_candidate(int variant, const uint32_t *coordinates,
                         const uint32_t *values, const uint32_t *guesses) {
    if (!guess_precheck_0(coordinates, guesses)) return;
    hits++;
    for (int coordinate = 0; coordinate < DCORE; coordinate++)
        checksum = (checksum ^ coordinates[coordinate]) * 0x100000001b3ull;
}
static void alias_expand(int variant, const uint32_t *coordinates,
                         const uint32_t *values, const uint32_t *guesses) {
    uint32_t mask = 0, subset = 0;
    for (int coordinate = 0; coordinate < DCORE; coordinate++)
        if (!coordinates[coordinate]) mask |= 1u << coordinate;
    do {
        uint32_t expanded[DCORE];
        for (int coordinate = 0; coordinate < DCORE; coordinate++)
            expanded[coordinate] = ((subset >> coordinate) & 1u) ? 0xffffffffu : coordinates[coordinate];
        on_candidate(variant, expanded, values, guesses);
        subset = (subset - mask) & mask;
    } while (subset);
}
'''
        source += "\n".join(_solve_fn(0, variant, 3, [], {0: (0, 1)}, [1, 0, 2]))
        source += '''
int main(int argc, char **argv) {
    PREFILTER = atoi(argv[1]);
    uint64_t random_state = 6209270;
    for (int sample = 0; sample < 4096; sample++) {
        uint32_t coordinates[DCORE], guesses[1], values[1] = {0};
        uint64_t right_hand[DCORE];
        for (int coordinate = 0; coordinate < DCORE; coordinate++) {
            coordinates[coordinate] = sample < 8 ? ((sample >> coordinate) & 1 ? 0xffffffffu : 0)
                                                : (uint32_t)qrt_sm(&random_state);
            right_hand[coordinate] = qrt_modn(coordinates[coordinate]);
        }
        guesses[0] = sample % 2 ? ((uint32_t)qrt_sm(&random_state) & 0x83010189u)
                               : (active(coordinates) & 0x83010189u);
        solve_0(right_hand, values, guesses);
    }
    printf("%llu %llu %llu %llu %llu\\n", (unsigned long long)hits,
           (unsigned long long)checksum, (unsigned long long)CANDS,
           (unsigned long long)GP_SKIP, (unsigned long long)CORE_COORDS);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            binary = _compile(source, Path(temporary))
            outputs = [subprocess.run([str(binary), str(enabled)], capture_output=True, text=True,
                                      check=True, timeout=10).stdout.split() for enabled in (0, 1)]
        baseline, filtered = [[int(value) for value in output] for output in outputs]
        self.assertEqual(baseline[:3], filtered[:3])
        self.assertTrue(baseline[0] > 0 and filtered[3] > 0)
        self.assertLess(filtered[4], baseline[4])

    def test_fused_filter_preserves_random_ir_outer_sequence(self) -> None:
        context = Ctx()
        inverses = [context.rotl(context.reg(10), 7),
                    context.rotl(context.add(context.reg(11), context.const(0x72613795)), 11),
                    context.xor(context.reg(11), context.const(0x18273940))]
        outer = [OuterStep("free", 10)] + [
            OuterStep("total", register, pivot=SimpleNamespace(inverse=inverse))
            for register, inverse in zip((11, 12, 13), inverses)]
        plan = SimpleNamespace(ctx=context, system=SimpleNamespace(unknowns=(10, 11, 12, 13)),
                               outer=outer, guesses=[SimpleNamespace(mask=context.reg(13))])
        source = '''#include "qrt.h"
static uint32_t registers[32];
#define R(register_index) registers[register_index]
static int STOP, PRECOND_FAIL, GUESS_FILTER = 1;
static uint64_t TICKS, WALK_START, WALK_CTR0, KMAX = 12, GF_TRY, GF_SKIP;
static uint64_t INNER_LIMIT = 0x100000000ull, checksum, instances;
static int tick_stop(void) { return STOP; }
static void on_instance(void) {
    for (int register_index = 10; register_index < 14; register_index++)
        checksum = (checksum ^ R(register_index)) * 0x100000001b3ull;
    if (++instances == 128) STOP = 1;
}
'''
        source += "\n".join(_outer_walk(plan, name="baseline")[0])
        source += "\n".join(_outer_walk(plan, filter_path=True, name="filtered")[0])
        source += '''
int main(int argc, char **argv) {
    if (atoi(argv[1])) filtered(6209270); else baseline(6209270);
    printf("%llu %llu %llu %llu\\n", (unsigned long long)instances,
           (unsigned long long)checksum, (unsigned long long)GF_TRY, (unsigned long long)GF_SKIP);
    return 0;
}
'''
        with tempfile.TemporaryDirectory() as temporary:
            binary = _compile(source, Path(temporary))
            outputs = [subprocess.run([str(binary), str(enabled)], capture_output=True, text=True,
                                      check=True, timeout=10).stdout for enabled in (0, 1)]
        self.assertEqual(outputs[0], outputs[1])
        self.assertGreater(int(outputs[0].split()[3]), 0)

    def test_n31_fixed_instances_and_planted_aliases(self) -> None:
        design = replace(load_design(ROOT / "designs/n31.toml"),
                         forced_cores=((21, 24),), forced_residuals=(("C18", "C28"),))
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "build"
            information = build_design(design, folder)
            self.assertEqual(information["warnings"], 0)
            records = []
            for prefilter, filter_path in ((0, 0), (0, 1), (1, 0), (1, 1)):
                command = [str(folder / "solver"), f"target={MAIN}", "seed=7", "seconds=15",
                           "max_inst=128", "samples=4096", "holdout=64", "planted=64", "kmax=8",
                           "ts=64", "print_hits=10000", "progress=0", f"prefilter={prefilter}",
                           f"filter_path={filter_path}"]
                completed = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True)
                run = [json.loads(line) for line in completed.stdout.splitlines()]
                summary = next(record for record in run if record["type"] == "summary")
                self.assertTrue(summary["stop"] == "max_inst" and summary["inst"] == 128)
                self.assertEqual(summary["bugs"], 0)
                tables = [record for record in run if record["type"] == "table"]
                self.assertTrue(all(table["planted_mismatch"] == 0 for table in tables))
                self.assertGreater(sum(table["planted_alias"] for table in tables), 0)
                records.append(run)
            summaries = [next(record for record in run if record["type"] == "summary") for run in records]
            counters = ("inst", "guesses", "cands", "pre", "abs", "sols", "hits", "gf_try", "gf_skip")
            self.assertTrue(all([summary[key] for key in counters] == [summaries[0][key] for key in counters]
                                for summary in summaries[1:]))
            self.assertGreater(summaries[3]["gp_skip"], 0)
            self.assertLess(summaries[3]["core_coords"], summaries[0]["core_coords"])
            blocks = [[record["block"] for record in run if record["type"] == "hit"] for run in records]
            self.assertTrue(all(sequence == blocks[0] for sequence in blocks[1:]))
            for sequence in blocks:
                for block in sequence:
                    self.assertTrue(verify_block("md5", 31, MAIN, block)["ok"])


if __name__ == "__main__":
    unittest.main()
