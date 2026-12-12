"""qcomp M3: linear solve modulo a squarefree modulus, against brute force (moduli 255 and 65535, the small
analogs of 2^32 - 1), with forced singularities; plus consistency checks at the production modulus.
"""
from __future__ import annotations

import itertools
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qcomp.modlin import N32, N32_PRIMES, ModSystem, SingularError, _gauss_mod_p, det


def _brute(mat: list[list[int]], rhs: list[int], mod: int) -> set[tuple[int, ...]]:
    d = len(mat)
    out = set()
    for q in itertools.product(range(mod), repeat=d):
        if all(sum(mat[i][j] * q[j] for j in range(d)) % mod == rhs[i] % mod for i in range(d)):
            out.add(q)
    return out


def _singular_matrix(rng: random.Random, d: int, mod: int, p: int, rank: int) -> list[list[int]]:
    """Random matrix whose reduction mod p has the given rank (other primes random)."""
    while True:
        m = [[rng.randrange(mod) for _ in range(d)] for _ in range(d)]
        for i in range(rank, d):
            coeffs = [rng.randrange(p) for _ in range(rank)]
            for j in range(d):
                want = sum(c * m[k][j] for k, c in enumerate(coeffs)) % p
                m[i][j] = (m[i][j] - m[i][j] % p + want) % mod
                while m[i][j] % p != want:
                    m[i][j] = (m[i][j] + 1) % mod
        _, _, r = _gauss_mod_p(m, p)
        if r == rank:
            return m


class TestQcompModlin(unittest.TestCase):
    def test_against_brute_force_mod_255(self) -> None:
        rng = random.Random(255)
        mod, primes = 255, (3, 5, 17)
        for d in (1, 2):
            cases = [[[rng.randrange(mod) for _ in range(d)] for _ in range(d)] for _ in range(6)]
            for p in primes:
                for rank in range(d):
                    cases.append(_singular_matrix(rng, d, mod, p, rank))
            for mat in cases:
                s = ModSystem.build(mat, mod, primes)
                for _ in range(8):
                    rhs = [rng.randrange(mod) for _ in range(d)]
                    got = set(s.solutions(rhs))
                    self.assertEqual(got, _brute(mat, rhs, mod), (mat, rhs))
                q = [rng.randrange(mod) for _ in range(d)]
                rhs = [sum(mat[i][j] * q[j] for j in range(d)) % mod for i in range(d)]
                self.assertIn(tuple(q), set(s.solutions(rhs)))

    def test_against_brute_force_mod_65535_d1(self) -> None:
        rng = random.Random(65535)
        mod, primes = 65535, (3, 5, 17, 257)
        for a in [rng.randrange(mod) for _ in range(4)] + [3 * 5 * 7, 17 * 257, 257, 0]:
            s = ModSystem.build([[a]], mod, primes)
            for _ in range(3):
                r = rng.randrange(mod)
                want = {(q,) for q in range(mod) if (a * q - r) % mod == 0}
                self.assertEqual(set(s.solutions([r])), want)

    def test_production_modulus_counts_and_validity(self) -> None:
        rng = random.Random(32)
        for d in (1, 2, 3):
            for _ in range(20):
                mat = [[rng.getrandbits(32) % N32 for _ in range(d)] for _ in range(d)]
                if rng.random() < 0.5:
                    p = rng.choice((3, 5))
                    mat = _singular_matrix(rng, d, N32, p, d - 1)
                try:
                    s = ModSystem.build(mat, N32, N32_PRIMES)
                except SingularError:
                    continue
                q = [rng.getrandbits(32) % N32 for _ in range(d)]
                rhs = [sum(mat[i][j] * q[j] for j in range(d)) % N32 for i in range(d)]
                sols = s.solutions(rhs)
                self.assertIn(tuple(q), sols)
                expect = 1
                for p in s.singular:
                    _, _, rank = _gauss_mod_p(mat, p)
                    expect *= p ** (d - rank)
                self.assertEqual(len(set(sols)), expect)
                for x in sols:
                    self.assertTrue(all(sum(mat[i][j] * x[j] for j in range(d)) % N32 == rhs[i] for i in range(d)))

    def test_large_singular_prime_is_rejected(self) -> None:
        mat = [[65537, 0], [0, 1]]
        self.assertEqual(det(mat, N32) % 65537, 0)
        with self.assertRaises(SingularError):
            ModSystem.build(mat)


if __name__ == "__main__":
    unittest.main()
