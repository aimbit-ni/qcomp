"""Symbolic 32-bit Expression IR with exact truth-table gate simplification,
canonical additive form, dependency tracking, and C11 / ARM64-NEON emission.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

MASK32 = 0xFFFFFFFF


def rotl32(x: int, s: int) -> int:
    s &= 31
    x &= MASK32
    return ((x << s) | (x >> (32 - s))) & MASK32 if s else x


def rotr32(x: int, s: int) -> int:
    return rotl32(x, (32 - (s & 31)) & 31)


def f_F(x: int, y: int, z: int) -> int:
    return ((x & y) | ((~x) & z)) & MASK32


def f_G(x: int, y: int, z: int) -> int:
    return ((x & z) | (y & (~z))) & MASK32


def f_MAJ(x: int, y: int, z: int) -> int:
    return ((x & y) | (x & z) | (y & z)) & MASK32


def f_H(x: int, y: int, z: int) -> int:
    return (x ^ y ^ z) & MASK32


GATE_EVAL: dict[str, Callable[[int, int, int], int]] = {
    "F": f_F,
    "G": f_G,
    "MAJ": f_MAJ,
    "H": f_H,
}


class Expr:
    """Immutable hashable 32-bit symbolic expression."""

    def vars(self) -> frozenset[str]:
        raise NotImplementedError

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        raise NotImplementedError

    def subst(self, env: dict[str, Expr]) -> Expr:
        raise NotImplementedError

    def eval_env(self, vals: dict[str, int]) -> int:
        raise NotImplementedError

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        raise NotImplementedError

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Const(Expr):
    val: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "val", self.val & MASK32)

    def vars(self) -> frozenset[str]:
        return frozenset()

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return False

    def subst(self, env: dict[str, Expr]) -> Expr:
        return self

    def eval_env(self, vals: dict[str, int]) -> int:
        return self.val

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        return f"0x{self.val:08x}u"

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        return f"vdupq_n_u32(0x{self.val:08x}u)"

    def __repr__(self) -> str:
        if self.val == 0:
            return "0"
        if self.val == MASK32:
            return "~0"
        return f"0x{self.val:08x}"


@dataclass(frozen=True)
class Sym(Expr):
    name: str

    def vars(self) -> frozenset[str]:
        return frozenset((self.name,))

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return False

    def subst(self, env: dict[str, Expr]) -> Expr:
        return env.get(self.name, self)

    def eval_env(self, vals: dict[str, int]) -> int:
        return vals[self.name] & MASK32

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        if name_map and self.name in name_map:
            return name_map[self.name]
        return self.name

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        if name_map and self.name in name_map:
            return name_map[self.name]
        return f"v_{self.name}"

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Not(Expr):
    x: Expr

    def vars(self) -> frozenset[str]:
        return self.x.vars()

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return self.x.has_rot_on(target_vars)

    def subst(self, env: dict[str, Expr]) -> Expr:
        return mk_not(self.x.subst(env))

    def eval_env(self, vals: dict[str, int]) -> int:
        return (~self.x.eval_env(vals)) & MASK32

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        return f"(~({self.x.to_c(name_map)}))"

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        return f"vmvnq_u32({self.x.to_neon(name_map)})"

    def __repr__(self) -> str:
        return f"~{self.x}"


@dataclass(frozen=True)
class BitBin(Expr):
    op: str  # "AND", "OR", "XOR"
    a: Expr
    b: Expr

    def vars(self) -> frozenset[str]:
        return self.a.vars() | self.b.vars()

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return self.a.has_rot_on(target_vars) or self.b.has_rot_on(target_vars)

    def subst(self, env: dict[str, Expr]) -> Expr:
        return mk_bitbin(self.op, self.a.subst(env), self.b.subst(env))

    def eval_env(self, vals: dict[str, int]) -> int:
        av, bv = self.a.eval_env(vals), self.b.eval_env(vals)
        if self.op == "AND":
            return (av & bv) & MASK32
        if self.op == "OR":
            return (av | bv) & MASK32
        return (av ^ bv) & MASK32

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        sym = {"AND": "&", "OR": "|", "XOR": "^"}[self.op]
        return f"({self.a.to_c(name_map)} {sym} {self.b.to_c(name_map)})"

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        fn = {"AND": "vandq_u32", "OR": "vorrq_u32", "XOR": "veorq_u32"}[self.op]
        return f"{fn}({self.a.to_neon(name_map)}, {self.b.to_neon(name_map)})"

    def __repr__(self) -> str:
        sym = {"AND": "&", "OR": "|", "XOR": "^"}[self.op]
        return f"({self.a} {sym} {self.b})"


@dataclass(frozen=True)
class Gate(Expr):
    op: str  # "F", "G", "MAJ", "H"
    x: Expr
    y: Expr
    z: Expr

    def vars(self) -> frozenset[str]:
        return self.x.vars() | self.y.vars() | self.z.vars()

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return (
            self.x.has_rot_on(target_vars)
            or self.y.has_rot_on(target_vars)
            or self.z.has_rot_on(target_vars)
        )

    def subst(self, env: dict[str, Expr]) -> Expr:
        return mk_gate(self.op, self.x.subst(env), self.y.subst(env), self.z.subst(env))

    def eval_env(self, vals: dict[str, int]) -> int:
        return GATE_EVAL[self.op](
            self.x.eval_env(vals), self.y.eval_env(vals), self.z.eval_env(vals)
        )

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        fn = {"F": "F_fn", "G": "G_fn", "MAJ": "MAJ_fn", "H": "H_fn"}[self.op]
        return f"{fn}({self.x.to_c(name_map)}, {self.y.to_c(name_map)}, {self.z.to_c(name_map)})"

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        fn = {"F": "vF_fn", "G": "vG_fn", "MAJ": "vMAJ_fn", "H": "vH_fn"}[self.op]
        return f"{fn}({self.x.to_neon(name_map)}, {self.y.to_neon(name_map)}, {self.z.to_neon(name_map)})"

    def __repr__(self) -> str:
        return f"{self.op}({self.x}, {self.y}, {self.z})"


@dataclass(frozen=True)
class Rotl(Expr):
    x: Expr
    s: int  # 1..31

    def vars(self) -> frozenset[str]:
        return self.x.vars()

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return bool(self.x.vars() & target_vars)

    def subst(self, env: dict[str, Expr]) -> Expr:
        return mk_rotl(self.x.subst(env), self.s)

    def eval_env(self, vals: dict[str, int]) -> int:
        return rotl32(self.x.eval_env(vals), self.s)

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        return f"rotl32({self.x.to_c(name_map)}, {self.s})"

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        return f"vrotl32({self.x.to_neon(name_map)}, {self.s})"

    def __repr__(self) -> str:
        return f"ROTL({self.x}, {self.s})"


@dataclass(frozen=True)
class Add(Expr):
    """Canonical sum modulo 2^32: const + sum(coeff * term)."""

    terms: tuple[tuple[int, Expr], ...]  # coeff in 1..MASK32 (stored mod 2^32, non-zero)
    const: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "const", self.const & MASK32)

    def vars(self) -> frozenset[str]:
        out: set[str] = set()
        for _, t in self.terms:
            out.update(t.vars())
        return frozenset(out)

    def has_rot_on(self, target_vars: set[str] | frozenset[str]) -> bool:
        return any(t.has_rot_on(target_vars) for _, t in self.terms)

    def subst(self, env: dict[str, Expr]) -> Expr:
        parts: list[tuple[int, Expr]] = [(c, t.subst(env)) for c, t in self.terms]
        return mk_add(parts, self.const)

    def eval_env(self, vals: dict[str, int]) -> int:
        acc = self.const
        for c, t in self.terms:
            acc = (acc + c * t.eval_env(vals)) & MASK32
        return acc

    def to_c(self, name_map: dict[str, str] | None = None) -> str:
        pos: list[str] = []
        neg: list[str] = []
        for c, t in self.terms:
            c &= MASK32
            tc = t.to_c(name_map)
            if c == 1:
                pos.append(tc)
            elif c == MASK32:
                neg.append(tc)
            elif c < 0x80000000:
                pos.append(f"({c}u * ({tc}))")
            else:
                k = (-c) & MASK32
                neg.append(f"({k}u * ({tc}))")
        if self.const != 0:
            if self.const < 0x80000000:
                pos.append(f"0x{self.const:08x}u")
            else:
                neg.append(f"0x{(-self.const) & MASK32:08x}u")
        if not pos and not neg:
            return "0u"
        if not pos:
            expr = f"(0u - {neg[0]})"
            for n in neg[1:]:
                expr = f"({expr} - {n})"
            return expr
        expr = pos[0]
        for p in pos[1:]:
            expr = f"({expr} + {p})"
        for n in neg:
            expr = f"({expr} - {n})"
        return expr

    def to_neon(self, name_map: dict[str, str] | None = None) -> str:
        pos: list[str] = []
        neg: list[str] = []
        for c, t in self.terms:
            c &= MASK32
            tn = t.to_neon(name_map)
            if c == 1:
                pos.append(tn)
            elif c == MASK32:
                neg.append(tn)
            elif c == 2:
                pos.append(f"vaddq_u32({tn}, {tn})")
            elif c == (-2) & MASK32:
                neg.append(f"vaddq_u32({tn}, {tn})")
            else:
                pos.append(f"vmulq_u32(vdupq_n_u32(0x{c:08x}u), {tn})")
        if self.const != 0:
            pos.append(f"vdupq_n_u32(0x{self.const:08x}u)")
        if not pos and not neg:
            return "vdupq_n_u32(0u)"
        if not pos:
            expr = f"vsubq_u32(vdupq_n_u32(0u), {neg[0]})"
            for n in neg[1:]:
                expr = f"vsubq_u32({expr}, {n})"
            return expr
        expr = pos[0]
        for p in pos[1:]:
            expr = f"vaddq_u32({expr}, {p})"
        for n in neg:
            expr = f"vsubq_u32({expr}, {n})"
        return expr

    def __repr__(self) -> str:
        parts: list[str] = []
        for c, t in self.terms:
            c &= MASK32
            if c == 1:
                parts.append(f"+{t}" if parts else f"{t}")
            elif c == MASK32:
                parts.append(f"-{t}")
            elif c < 0x80000000:
                parts.append(f"+{c}*{t}" if parts else f"{c}*{t}")
            else:
                parts.append(f"-{(-c) & MASK32}*{t}")
        if self.const != 0 or not parts:
            s = f"0x{self.const:08x}" if self.const > 15 else str(self.const)
            parts.append(f"+{s}" if parts else s)
        return "(" + " ".join(parts) + ")"


# ---------------------------------------------------------------------------
# Smart constructors & algebraic simplifiers
# ---------------------------------------------------------------------------

def mk_not(x: Expr) -> Expr:
    if isinstance(x, Const):
        return Const((~x.val) & MASK32)
    if isinstance(x, Not):
        return x.x
    return Not(x)


def mk_rotl(x: Expr, s: int) -> Expr:
    s &= 31
    if s == 0:
        return x
    if isinstance(x, Const):
        return Const(rotl32(x.val, s))
    if isinstance(x, Rotl):
        return mk_rotl(x.x, (x.s + s) & 31)
    return Rotl(x, s)


def mk_rotr(x: Expr, s: int) -> Expr:
    return mk_rotl(x, (32 - (s & 31)) & 31)


def mk_bitbin(op: str, a: Expr, b: Expr) -> Expr:
    if isinstance(a, Const) and isinstance(b, Const):
        if op == "AND":
            return Const(a.val & b.val)
        if op == "OR":
            return Const(a.val | b.val)
        return Const(a.val ^ b.val)
    if op == "AND":
        if a == Const(0) or b == Const(0):
            return Const(0)
        if a == Const(MASK32):
            return b
        if b == Const(MASK32):
            return a
        if a == b:
            return a
        if a == mk_not(b):
            return Const(0)
    elif op == "OR":
        if a == Const(MASK32) or b == Const(MASK32):
            return Const(MASK32)
        if a == Const(0):
            return b
        if b == Const(0):
            return a
        if a == b:
            return a
        if a == mk_not(b):
            return Const(MASK32)
    elif op == "XOR":
        if a == Const(0):
            return b
        if b == Const(0):
            return a
        if a == Const(MASK32):
            return mk_not(b)
        if b == Const(MASK32):
            return mk_not(a)
        if a == b:
            return Const(0)
        if a == mk_not(b):
            return Const(MASK32)
    # Canonical ordering for commutative binary ops
    if repr(b) < repr(a):
        a, b = b, a
    return BitBin(op, a, b)


def _strip_not(e: Expr) -> tuple[Expr, bool]:
    if isinstance(e, Not):
        return e.x, True
    return e, False


def mk_gate(op: str, x: Expr, y: Expr, z: Expr) -> Expr:
    """Exact 3-input Boolean truth-table simplification for F, G, MAJ, H."""
    if isinstance(x, Const) and isinstance(y, Const) and isinstance(z, Const):
        return Const(GATE_EVAL[op](x.val, y.val, z.val))

    # Map each input to either uniform bit const (0 / 1) or (atom_index, negated)
    atoms: list[Expr] = []
    specs: list[tuple[str, int, bool]] = []  # ("const", 0|1, False) or ("atom", idx, neg)
    for arg in (x, y, z):
        if isinstance(arg, Const) and arg.val in (0, MASK32):
            specs.append(("const", 1 if arg.val == MASK32 else 0, False))
        else:
            base, neg = _strip_not(arg)
            if base in atoms:
                idx = atoms.index(base)
            else:
                idx = len(atoms)
                atoms.append(base)
            specs.append(("atom", idx, neg))

    k = len(atoms)
    fn = GATE_EVAL[op]
    # Compute exact truth table over k distinct atoms (k <= 3)
    tt: list[int] = []
    for mask in range(1 << k):
        vals = []
        for kind, idx, neg in specs:
            if kind == "const":
                b = idx
            else:
                b = (mask >> idx) & 1
                if neg:
                    b ^= 1
            vals.append(b)
        tt.append(fn(vals[0], vals[1], vals[2]) & 1)

    # Drop irrelevant (don't-care) atoms!
    live_indices: list[int] = []
    for i in range(k):
        bit = 1 << i
        depends = any(tt[m] != tt[m ^ bit] for m in range(1 << k) if not (m & bit))
        if depends:
            live_indices.append(i)

    # Project truth table onto live_indices
    live_atoms = [atoms[i] for i in live_indices]
    m_live = len(live_atoms)
    ptt: list[int] = []
    for lmask in range(1 << m_live):
        full = 0
        for j, orig_i in enumerate(live_indices):
            if (lmask >> j) & 1:
                full |= 1 << orig_i
        ptt.append(tt[full])

    if m_live == 0:
        return Const(MASK32 if ptt[0] else 0)
    if m_live == 1:
        # [0, 1] -> atom; [1, 0] -> ~atom
        return live_atoms[0] if ptt == [0, 1] else mk_not(live_atoms[0])
    if m_live == 2:
        a0, a1 = live_atoms
        code = ptt[0] | (ptt[1] << 1) | (ptt[2] << 2) | (ptt[3] << 3)
        # All 10 non-degenerate 2-variable Boolean functions:
        table2: dict[int, Callable[[Expr, Expr], Expr]] = {
            0x8: lambda u, v: mk_bitbin("AND", u, v),                 # u & v
            0x4: lambda u, v: mk_bitbin("AND", mk_not(u), v),         # ~u & v
            0x2: lambda u, v: mk_bitbin("AND", u, mk_not(v)),         # u & ~v
            0x1: lambda u, v: mk_not(mk_bitbin("OR", u, v)),          # ~(u | v)
            0xE: lambda u, v: mk_bitbin("OR", u, v),                  # u | v
            0xD: lambda u, v: mk_bitbin("OR", mk_not(u), v),          # ~u | v
            0xB: lambda u, v: mk_bitbin("OR", u, mk_not(v)),          # u | ~v
            0x7: lambda u, v: mk_not(mk_bitbin("AND", u, v)),         # ~(u & v)
            0x6: lambda u, v: mk_bitbin("XOR", u, v),                 # u ^ v
            0x9: lambda u, v: mk_not(mk_bitbin("XOR", u, v)),         # ~(u ^ v)
        }
        return table2[code](a0, a1)

    # All 3 atoms are genuinely live -> preserve gate (with canonical order for symmetric ops)
    if op in ("MAJ", "H"):
        sx, sy, sz = sorted((x, y, z), key=repr)
        return Gate(op, sx, sy, sz)
    return Gate(op, x, y, z)


def mk_add(terms: Iterable[tuple[int, Expr]], const: int = 0) -> Expr:
    acc_const = const & MASK32
    buckets: dict[Expr, int] = {}

    def add_one(coeff: int, expr: Expr) -> None:
        nonlocal acc_const
        coeff &= MASK32
        if coeff == 0:
            return
        if isinstance(expr, Const):
            acc_const = (acc_const + coeff * expr.val) & MASK32
        elif isinstance(expr, Add):
            acc_const = (acc_const + coeff * expr.const) & MASK32
            for sc, st in expr.terms:
                add_one((coeff * sc) & MASK32, st)
        else:
            buckets[expr] = (buckets.get(expr, 0) + coeff) & MASK32

    for c, e in terms:
        add_one(c, e)

    clean = tuple(
        sorted(
            ((c, e) for e, c in buckets.items() if (c & MASK32) != 0),
            key=lambda item: repr(item[1]),
        )
    )
    if not clean:
        return Const(acc_const)
    if len(clean) == 1 and clean[0][0] == 1 and acc_const == 0:
        return clean[0][1]
    return Add(clean, acc_const)


def mk_sub(a: Expr, b: Expr) -> Expr:
    return mk_add([(1, a), (MASK32, b)], 0)


def mk_neg(a: Expr) -> Expr:
    return mk_add([(MASK32, a)], 0)


def to_additive_terms(e: Expr) -> tuple[list[tuple[int, Expr]], int]:
    """Decompose any Expr into ([(coeff, atom_expr), ...], const)."""
    if isinstance(e, Const):
        return [], e.val
    if isinstance(e, Add):
        return list(e.terms), e.const
    return [(1, e)], 0


# ---------------------------------------------------------------------------
# MD4 & MD5 Step-Reduced Hash Specifications
# ---------------------------------------------------------------------------

MD4_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)
MD4_WORD_IDX = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
)
MD4_SHIFTS = (
    3, 7, 11, 19, 3, 7, 11, 19, 3, 7, 11, 19, 3, 7, 11, 19,
    3, 5, 9, 13, 3, 5, 9, 13, 3, 5, 9, 13, 3, 5, 9, 13,
    3, 9, 11, 15, 3, 9, 11, 15, 3, 9, 11, 15, 3, 9, 11, 15,
)
MD4_CONSTS = tuple([0x00000000] * 16 + [0x5A827999] * 16 + [0x6ED9EBA1] * 16)
MD4_FUNCS = tuple(["F"] * 16 + ["MAJ"] * 16 + ["H"] * 16)
