"""Exact wide-reference controls for generated inverse-dot-product bounds."""
from __future__ import annotations

import ctypes
import itertools
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp import codegen_c
from qcomp.build import default_cc
from qcomp.modlin import ModSystem


def functions(module, solver, prefix):
    dimension = len(solver.matrix)
    variant = SimpleNamespace(solver=solver, label="generic_bound_validation")
    if module is None:
        lines = []
        for index, row in enumerate(solver.inverse):
            for vector in ("rhs0", "mnu"):
                terms = " + ".join(
                    f"(unsigned __int128)0x{coefficient:x}ull * ({vector}[{column}] % 0x{solver.reduced:x}ull)"
                    for column, coefficient in enumerate(row))
                expression = f"(({terms}) % 0x{solver.reduced:x}ull)" if solver.reduced > 1 else "0"
                lines.append(f"    uint64_t b{index} = {expression};" if vector == "rhs0"
                             else f"    x[{index}] = (uint32_t){expression};")
    else:
        lines = module._solve_fn(0, variant, dimension, [0] * len(solver.singular))
    bases = [line for line in lines if line.startswith("    uint64_t b")]
    tables = [line for line in lines if line.startswith("    x[")]
    return "\n".join([
        f"void {prefix}_rhs(const uint64_t *rhs0, uint64_t *output) {{", *bases,
        *(f"output[{index}] = b{index};" for index in range(dimension)), "}",
        f"void {prefix}_noise(const uint64_t *mnu, uint32_t *x) {{", *tables, "}"])


CASES = [
    (4, [[1]]), (4, [[3]]), (4, [[3, 2], [7, 5]]),
    (8, [[7]]), (8, [[3, 1], [1, 2]]),
    (32, [[0x17654321]]), (32, [[3]]),
    (32, [[3, 2], [7, 5]]), (32, [[3, 1], [1, 2]]),
    (32, [[4, 3], [9, 7]]),
    (32, [[1, 2, 3], [0, 1, 5], [0, 0, 1]]),
]


class TestQcompCodegenInverseBounds(unittest.TestCase):
    def test_rhs_and_noise_against_old_c_and_integer_python(self) -> None:
        cc = default_cc()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for idx, (width, matrix) in enumerate(CASES):
                modulus = (1 << width) - 1
                primes = {4: (3, 5), 8: (3, 5, 17), 32: (3, 5, 17, 257, 65537)}[width]
                solver = ModSystem.build(matrix, modulus, primes)
                source = t / f"dot_{idx}.c"
                source.write_text("#include <stdint.h>\n" + functions(None, solver, "old")
                                  + "\n" + functions(codegen_c, solver, "new") + "\n")
                library_path = t / f"dot_{idx}.so"
                subprocess.run([cc, "-O3", "-std=gnu11", "-shared", "-fPIC", str(source),
                                "-o", str(library_path)], check=True, capture_output=True)
                library = ctypes.CDLL(str(library_path))
                dimension = len(matrix)
                generator = random.Random(202609274741 + width + dimension)
                boundary = (0, 1, solver.reduced - 1, solver.reduced, modulus, (1 << 64) - 1)
                values = list(itertools.product(boundary, repeat=dimension))
                if width == 4:
                    values.extend(itertools.product(range(modulus + 1), repeat=dimension))
                values.extend(tuple(generator.getrandbits(64) for _ in range(dimension)) for _ in range(256))
                for vector in values:
                    input_words = (ctypes.c_uint64 * dimension)(*vector)
                    expected = [sum(coefficient * value for coefficient, value in zip(row, vector))
                                % solver.reduced if solver.reduced > 1 else 0 for row in solver.inverse]
                    for name in ("old_rhs", "new_rhs", "old_noise", "new_noise"):
                        scalar = ctypes.c_uint32 if name.endswith("noise") else ctypes.c_uint64
                        result = (scalar * dimension)()
                        function = getattr(library, name)
                        function.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(scalar)]
                        function.restype = None
                        function(input_words, result)
                        self.assertEqual(list(result), expected, (width, matrix, vector, name))

    def test_mixed_32bit_row_bound_keeps_required_128bit(self) -> None:
        solver = ModSystem.build([[4, 3], [9, 7]])
        self.assertEqual(solver.inverse[0], [7, solver.modulus - 3])
        source = functions(codegen_c, solver, "new")
        first_base = next(line for line in source.splitlines() if "uint64_t b0" in line)
        second_base = next(line for line in source.splitlines() if "uint64_t b1" in line)
        self.assertIn("unsigned __int128", first_base)
        self.assertNotIn("unsigned __int128", second_base)
        self.assertIn("uint64_t", second_base)

    def test_rhs_reduction_proves_tighter_bound_than_word_mask(self) -> None:
        solver = ModSystem.build([[3, 2], [7, 5]])
        self.assertEqual(solver.inverse[0], [5, solver.modulus - 2])
        self.assertEqual(sum(solver.inverse[0]) * (solver.reduced - 1), (1 << 64) - 4)
        self.assertNotIn("unsigned __int128", functions(codegen_c, solver, "new"))

    def test_bound_is_strict_at_uint64_capacity(self) -> None:
        module = codegen_c
        self.assertNotIn("unsigned __int128", module._inverse_product([(1 << 32) + 1], "rhs", 1 << 32))
        self.assertIn("unsigned __int128", module._inverse_product([(1 << 32) + 2], "rhs", 1 << 32))


if __name__ == "__main__":
    unittest.main()
