"""Hash specifications for the Q-parametrization of step-reduced MD5 and MD4 compression.

Q-parametrization: registers Q_{-4..-1} hold the IV (Q_{-4}=A, Q_{-3}=D, Q_{-2}=C, Q_{-1}=B), step t writes
Q_t. The message word used at step t is recovered from the registers by the *window*

    MD5: w_t = ROTR(Q_t - Q_{t-1}, s_t) - Q_{t-4} - f_t(Q_{t-1}, Q_{t-2}, Q_{t-3}) - K_t
    MD4: w_t = ROTR(Q_t, s_t)           - Q_{t-4} - f_t(Q_{t-1}, Q_{t-2}, Q_{t-3}) - K_t

and every step t >= 16 reuses a message word: equation C_t is w_t = w_{g(t)}.

The output map follows the project references exactly:
- ``reduced_md5_reference.py`` returns the rotated tuple (A,B,C,D) = (Q_{N-4}, Q_{N-1}, Q_{N-2}, Q_{N-3})
  for every N;
- ``reduced_md4_reference.py`` returns the *physical* registers: step i writes position i % 4
  (0:A, 1:D, 2:C, 3:B), so position p holds Q_j with j in [N-4, N-1] and j = p (mod 4).
"""
from __future__ import annotations

import math
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

MASK32 = 0xFFFFFFFF
STANDARD_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)  # (A, B, C, D), same for MD4 and MD5
REF_DIR = Path(__file__).resolve().with_name("reference")


def rotl(x: int, s: int, w: int = 32) -> int:
    m = (1 << w) - 1
    s %= w
    x &= m
    return ((x << s) | (x >> (w - s))) & m if s else x


def rotr(x: int, s: int, w: int = 32) -> int:
    return rotl(x, (w - s % w) % w, w)


def f_F(x: int, y: int, z: int, m: int = MASK32) -> int:
    return ((x & y) | (~x & z)) & m


def f_G(x: int, y: int, z: int, m: int = MASK32) -> int:  # MD5 round 2: mux with selector z
    return ((x & z) | (y & ~z)) & m


def f_H(x: int, y: int, z: int, m: int = MASK32) -> int:
    return (x ^ y ^ z) & m


def f_I(x: int, y: int, z: int, m: int = MASK32) -> int:  # MD5 round 4
    return (y ^ (x | (~z & m))) & m


def f_MAJ(x: int, y: int, z: int, m: int = MASK32) -> int:  # MD4 round 2
    return ((x & y) | (x & z) | (y & z)) & m


FUNCS: dict[str, Callable[..., int]] = {"F": f_F, "G": f_G, "H": f_H, "I": f_I, "MAJ": f_MAJ}


@dataclass(frozen=True)
class HashSpec:
    """Per-step parameter table of a step-reduced compression function."""

    name: str
    max_steps: int
    shifts: tuple[int, ...]
    consts: tuple[int, ...]
    word_index: tuple[int, ...]  # g(t): message word used at step t
    funcs: tuple[str, ...]  # boolean function name per step, arguments (Q_{t-1}, Q_{t-2}, Q_{t-3})
    window_minus_prev: bool  # MD5: rotation of Q_t - Q_{t-1}; MD4: rotation of Q_t only
    reference: str  # file name of the independent reference in qcomp/reference

    def check_steps(self, n: int) -> None:
        if not 0 <= n <= self.max_steps:
            raise ValueError(f"{self.name}: steps must be in 0..{self.max_steps}, got {n}")

    def f(self, t: int, x: int, y: int, z: int) -> int:
        return FUNCS[self.funcs[t]](x, y, z)

    def reference_path(self) -> Path:
        return REF_DIR / self.reference


def _md5_spec() -> HashSpec:
    shifts = tuple([7, 12, 17, 22] * 4 + [5, 9, 14, 20] * 4 + [4, 11, 16, 23] * 4 + [6, 10, 15, 21] * 4)
    consts = tuple(int(abs(math.sin(i + 1)) * 2**32) & MASK32 for i in range(64))
    words = tuple([t for t in range(16)] + [(5 * t + 1) % 16 for t in range(16, 32)]
                  + [(3 * t + 5) % 16 for t in range(32, 48)] + [(7 * t) % 16 for t in range(48, 64)])
    funcs = tuple(["F"] * 16 + ["G"] * 16 + ["H"] * 16 + ["I"] * 16)
    return HashSpec("md5", 64, shifts, consts, words, funcs, True, "reduced_md5_reference.py")


def _md4_spec() -> HashSpec:
    shifts = tuple([3, 7, 11, 19] * 4 + [3, 5, 9, 13] * 4 + [3, 9, 11, 15] * 4)
    consts = tuple([0x00000000] * 16 + [0x5A827999] * 16 + [0x6ED9EBA1] * 16)
    words = tuple(list(range(16)) + [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
                  + [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15])
    funcs = tuple(["F"] * 16 + ["MAJ"] * 16 + ["H"] * 16)
    return HashSpec("md4", 48, shifts, consts, words, funcs, False, "reduced_md4_reference.py")


SPECS: dict[str, HashSpec] = {"md5": _md5_spec(), "md4": _md4_spec()}


def get_spec(name: str) -> HashSpec:
    try:
        return SPECS[name]
    except KeyError:
        raise ValueError(f"unknown hash spec {name!r}; known: {sorted(SPECS)}") from None


def iv_registers(iv: Sequence[int] = STANDARD_IV) -> dict[int, int]:
    """Q_{-4..-1} from the IV words (A, B, C, D)."""
    a, b, c, d = iv
    return {-4: a, -3: d, -2: c, -1: b}


def output_registers(spec: HashSpec, n: int) -> tuple[int, int, int, int]:
    """Register indices holding (A, B, C, D) after n steps, as returned by the project reference."""
    spec.check_steps(n)
    if spec.name == "md5":
        return (n - 4, n - 1, n - 2, n - 3)
    # MD4: physical registers; position p in {0:A, 1:D, 2:C, 3:B} holds Q_j, j in [n-4, n-1], j = p mod 4
    pos = {}
    for j in range(n - 4, n):
        pos[j % 4] = j
    return (pos[0], pos[3], pos[2], pos[1])


def target_registers(spec: HashSpec, n: int, state_le_hex: str) -> dict[int, int]:
    """Map a target state (16 bytes little-endian A,B,C,D, as in the references) to Q register values."""
    raw = bytes.fromhex(state_le_hex)
    if len(raw) != 16:
        raise ValueError(f"target must be 16 bytes, got {len(raw)}")
    words = struct.unpack("<4I", raw)
    regs = output_registers(spec, n)
    return {r: v for r, v in zip(regs, words)}


def forward(spec: HashSpec, block_words: Sequence[int], n: int,
            iv: Sequence[int] = STANDARD_IV) -> dict[int, int]:
    """All registers Q_{-4..n-1} for a raw block (16 words) after n steps."""
    spec.check_steps(n)
    if len(block_words) != 16:
        raise ValueError("block must have 16 words")
    q = iv_registers(iv)
    for t in range(n):
        x, y, z = q[t - 1], q[t - 2], q[t - 3]
        inner = (q[t - 4] + spec.f(t, x, y, z) + spec.consts[t] + block_words[spec.word_index[t]]) & MASK32
        rot = rotl(inner, spec.shifts[t])
        q[t] = (rot + q[t - 1]) & MASK32 if spec.window_minus_prev else rot
    return q


def window(spec: HashSpec, q: dict[int, int], t: int) -> int:
    """Message word implied by registers Q_{t-4..t} at step t (exact, mod 2^32)."""
    x, y, z = q[t - 1], q[t - 2], q[t - 3]
    top = (q[t] - q[t - 1]) & MASK32 if spec.window_minus_prev else q[t]
    return (rotr(top, spec.shifts[t]) - q[t - 4] - spec.f(t, x, y, z) - spec.consts[t]) & MASK32


def state_le_hex(spec: HashSpec, q: dict[int, int], n: int) -> str:
    regs = output_registers(spec, n)
    return struct.pack("<4I", *(q[r] for r in regs)).hex()


def block_from_registers(spec: HashSpec, q: dict[int, int]) -> list[int]:
    """Message words M_0..M_15 from the round-1 windows (needs Q_{-4..15})."""
    return [window(spec, q, j) for j in range(16)]
