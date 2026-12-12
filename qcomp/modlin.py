"""Linear algebra modulo a squarefree modulus with known prime factors (qcomp M3).

Production modulus: N = 2^32 - 1 = 3 * 5 * 17 * 257 * 65537. Rotations of 32-bit words are exact
multiplications by powers of two modulo N, so the ideal model of a block core is a d x d linear system
L q = r (mod N). det(L) may share prime factors with N ("singular primes"); then the system is solved
- modulo N' = N / prod(singular primes) with the adjugate inverse, and
- modulo each singular prime p by Gaussian elimination (image test, particular solution, kernel),
and combined by the Chinese remainder theorem. Each consistent right-hand side yields exactly
prod_p p^(d - rank_p) solutions modulo N, enumerated without blind lifting. The modulus is a parameter so that
the tests can compare against brute force with the analogous moduli 255 = 3*5*17 and 65535 = 3*5*17*257.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field


def square_free_factors(modulus: int) -> tuple[int, ...]:
    if type(modulus) is not int or modulus < 1:
        raise ValueError("modular solver needs a positive integer modulus")
    factors, remaining, divisor = [], modulus, 2
    while divisor * divisor <= remaining:
        if remaining % divisor == 0:
            factors.append(divisor)
            remaining //= divisor
            if remaining % divisor == 0:
                raise ValueError("modular solver requires a square-free modulus")
        divisor = divisor + 1 if divisor == 2 else divisor + 2
    if remaining > 1:
        factors.append(remaining)
    return tuple(factors)

N32 = 0xFFFFFFFF
N32_PRIMES = (3, 5, 17, 257, 65537)


class SingularError(ValueError):
    """The system cannot be handled in v0 (singular modulo a large prime)."""


def det(m: list[list[int]], mod: int) -> int:
    d = len(m)
    if d == 1:
        return m[0][0] % mod
    if d == 2:
        return (m[0][0] * m[1][1] - m[0][1] * m[1][0]) % mod
    total = 0
    for j in range(d):
        minor = [row[:j] + row[j + 1:] for row in m[1:]]
        sign = -1 if j % 2 else 1
        total += sign * m[0][j] * det(minor, mod)
    return total % mod


def adjugate(m: list[list[int]], mod: int) -> list[list[int]]:
    d = len(m)
    if d == 1:
        return [[1]]
    adj = [[0] * d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            minor = [row[:j] + row[j + 1:] for k, row in enumerate(m) if k != i]
            sign = -1 if (i + j) % 2 else 1
            adj[j][i] = (sign * det(minor, mod)) % mod
    return adj


def _gauss_mod_p(m: list[list[int]], p: int) -> tuple[list[list[int]], list[int], int]:
    """Reduced row echelon form of m mod p; returns (rref, pivot columns, rank)."""
    a = [[x % p for x in row] for row in m]
    rows, cols = len(a), len(a[0])
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if a[i][c]), None)
        if piv is None:
            continue
        a[r], a[piv] = a[piv], a[r]
        inv = pow(a[r][c], -1, p)
        a[r] = [(x * inv) % p for x in a[r]]
        for i in range(rows):
            if i != r and a[i][c]:
                f = a[i][c]
                a[i] = [(x - f * y) % p for x, y in zip(a[i], a[r])]
        pivots.append(c)
        r += 1
        if r == rows:
            break
    return a, pivots, r


def solve_mod_p(m: list[list[int]], rhs: list[int], p: int) -> list[tuple[int, ...]]:
    """All solutions q of m q = rhs (mod p), q in (Z/p)^d."""
    d = len(m)
    aug = [list(row) + [rhs[i]] for i, row in enumerate(m)]
    red, pivots, _ = _gauss_mod_p(aug, p)
    if any(c == d for c in pivots):
        return []  # inconsistent
    free_cols = [c for c in range(d) if c not in pivots]
    sols = []
    for vals in itertools.product(range(p), repeat=len(free_cols)):
        q = [0] * d
        for c, v in zip(free_cols, vals):
            q[c] = v
        for i, c in enumerate(pivots):
            q[c] = (red[i][d] - sum(red[i][k] * q[k] for k in free_cols)) % p
        sols.append(tuple(q))
    return sols


@dataclass
class ModSystem:
    """Precomputed solver for L q = r (mod N) with fixed L."""

    matrix: list[list[int]]
    modulus: int
    primes: tuple[int, ...]
    det: int = 0
    singular: tuple[int, ...] = ()
    reduced: int = 0  # N' = N / prod(singular)
    inverse: list[list[int]] = field(default_factory=list)  # L^-1 mod N'
    class_tables: dict[int, dict[tuple[int, ...], list[tuple[int, ...]]]] = field(default_factory=dict)

    @classmethod
    def build(cls, matrix: list[list[int]], modulus: int = N32, primes: tuple[int, ...] = N32_PRIMES,
              max_classes: int = 70000) -> ModSystem:
        prod = 1
        for p in primes:
            prod *= p
        if prod != modulus:
            raise ValueError("primes do not multiply to the modulus")
        d = len(matrix)
        if any(len(row) != d for row in matrix):
            raise ValueError("matrix must be square")
        dt = det(matrix, modulus)
        singular = tuple(p for p in primes if dt % p == 0)
        reduced = modulus
        for p in singular:
            reduced //= p
        sysm = cls([[x % modulus for x in row] for row in matrix], modulus, primes, dt, singular, reduced)
        if reduced > 1:
            dinv = pow(dt % reduced, -1, reduced)
            adj = adjugate(sysm.matrix, reduced)
            sysm.inverse = [[(x * dinv) % reduced for x in row] for row in adj]
        else:
            sysm.inverse = [[0] * d for _ in range(d)]
        for p in singular:
            if p ** d > max_classes:
                raise SingularError(f"det shares the prime {p} with the modulus; {p}^{d} residue classes "
                                    f"exceed the v0 limit {max_classes}")
            table: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
            for rhs in itertools.product(range(p), repeat=d):
                table[rhs] = solve_mod_p(sysm.matrix, list(rhs), p)
            sysm.class_tables[p] = table
        return sysm

    def solutions(self, rhs: list[int]) -> list[tuple[int, ...]]:
        """All q in [0, N)^d with L q = rhs (mod N)."""
        d = len(self.matrix)
        n1 = self.reduced
        base = [sum(self.inverse[i][j] * rhs[j] for j in range(d)) % n1 for i in range(d)] if n1 > 1 else [0] * d
        partial = [tuple(base)]
        mod = n1
        for p in self.singular:
            sols_p = self.class_tables[p][tuple(x % p for x in rhs)]
            if not sols_p:
                return []
            inv = pow(mod % p, -1, p)
            nxt = []
            for q0 in partial:
                for sp in sols_p:  # CRT: q = q0 + mod * t, t = (sp - q0) * mod^-1 (mod p)
                    nxt.append(tuple(q0[i] + mod * (((sp[i] - q0[i]) * inv) % p) for i in range(d)))
            partial = nxt
            mod *= p
        return partial
