"""qcomp M1: hash specifications against the bundled independent reference implementations."""
from __future__ import annotations

import random
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp import spec as S
from qcomp.reference import reduced_md4_reference as R4
from qcomp.reference import reduced_md5_reference as R5

REFS = {"md5": R5.reduced_md5_compress, "md4": R4.reduced_md4_compress}


def _blocks(seed: int, n: int) -> list[list[int]]:
    rng = random.Random(seed)
    out = [[0] * 16, [0xFFFFFFFF] * 16]
    out += [[rng.getrandbits(32) for _ in range(16)] for _ in range(n)]
    return out


class TestQcompSpec(unittest.TestCase):
    def test_forward_matches_reference_every_step_count(self) -> None:
        for name, ref in REFS.items():
            sp = S.get_spec(name)
            for words in _blocks(20260926, 6):
                block = struct.pack("<16I", *words)
                q = S.forward(sp, words, sp.max_steps)
                for n in range(sp.max_steps + 1):
                    self.assertEqual(S.state_le_hex(sp, q, n), ref(block, n).hex(), (name, n))

    def test_window_identity_recovers_message_words(self) -> None:
        for name in REFS:
            sp = S.get_spec(name)
            for words in _blocks(7, 4):
                q = S.forward(sp, words, sp.max_steps)
                for t in range(sp.max_steps):
                    self.assertEqual(S.window(sp, q, t), words[sp.word_index[t]], (name, t))
                self.assertEqual(S.block_from_registers(sp, q), words)

    def test_md4_physical_register_map(self) -> None:
        sp = S.get_spec("md4")
        self.assertEqual(S.output_registers(sp, 44), (40, 43, 42, 41))
        self.assertEqual(S.output_registers(sp, 41), (40, 39, 38, 37))
        self.assertEqual(S.output_registers(sp, 42), (40, 39, 38, 41))
        self.assertEqual(S.output_registers(sp, 43), (40, 39, 42, 41))
        md5 = S.get_spec("md5")
        for n in (29, 30, 31, 33):
            self.assertEqual(S.output_registers(md5, n), (n - 4, n - 1, n - 2, n - 3))

    def test_target_registers_roundtrip(self) -> None:
        for name, ref in REFS.items():
            sp = S.get_spec(name)
            words = _blocks(3, 1)[-1]
            q = S.forward(sp, words, sp.max_steps)
            for n in range(16, sp.max_steps + 1):
                le = ref(struct.pack("<16I", *words), n).hex()
                regs = S.target_registers(sp, n, le)
                self.assertTrue(all(q[r] == v for r, v in regs.items()), (name, n))

    def test_bad_inputs_are_rejected(self) -> None:
        sp = S.get_spec("md5")
        for bad in (-1, 65):
            with self.assertRaises(ValueError):
                S.forward(sp, [0] * 16, bad)
        with self.assertRaises(ValueError):
            S.get_spec("sha1")


if __name__ == "__main__":
    unittest.main()
