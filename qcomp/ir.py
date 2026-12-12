"""Expression IR for qcomp: a hash-consed DAG over w-bit words with exact semantics.

Ops: CONST(imm) REG(imm=register index) PARAM(imm=name) ADD SUB NEG NOT ROTL(imm=k) AND OR XOR
     MULC(imm=k: multiply by a constant)   MUX(s, a, b) = (s & a) | (~s & b)      MAJ(a, b, c)
ROTR is normalized to ROTL(w - k). Every constructor applies semantics-preserving simplifications; each rule is
checked exhaustively at w = 8 in the tests. Nodes are identified by integer ids inside one Ctx; the same
expression built twice yields the same id (hash-consing), which is what makes TB/TF aliases cancel
(SUB(a, a) = 0).
Arguments of commutative nodes are stored in the order of their structural hashes (v0.4), so every traversal order
(topo, substitute) and everything derived from it (coupling order, guess numbering, variant labels) depends only on
the structure, never on the order in which nodes were created.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass

COMMUTATIVE = {"ADD", "AND", "OR", "XOR", "MAJ"}  # argument order irrelevant (MAJ fully symmetric)
OPS = ("CONST", "REG", "PARAM", "ADD", "SUB", "NEG", "NOT", "ROTL", "MULC", "AND", "OR", "XOR", "MUX", "MAJ")


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple[int, ...]
    imm: int | str | None
    id: int


class Ctx:
    """Owns the node table for one word width w."""

    def __init__(self, w: int = 32) -> None:
        if not 1 <= w <= 64:
            raise ValueError("word width must be 1..64")
        self.w = w
        self.mask = (1 << w) - 1
        self.nodes: list[Node] = []
        self._table: dict[tuple[str, tuple[int, ...], int | str | None], int] = {}
        self._regs_cache: dict[int, frozenset[int]] = {}
        self._shash_cache: dict[int, str] = {}
        self.zero = self.const(0)
        self.ones = self.const(self.mask)

    # ----- raw construction -------------------------------------------------------------------
    def _mk(self, op: str, args: tuple[int, ...], imm: int | str | None = None) -> int:
        if op in COMMUTATIVE:  # canonical order by structural hash: independent of node ids and build history (v0.4)
            args = tuple(sorted(args, key=self.shash))
        key = (op, args, imm)
        nid = self._table.get(key)
        if nid is None:
            nid = len(self.nodes)
            self.nodes.append(Node(op, args, imm, nid))
            self._table[key] = nid
        return nid

    def op(self, nid: int) -> str:
        return self.nodes[nid].op

    def is_const(self, nid: int) -> bool:
        return self.nodes[nid].op == "CONST"

    def cval(self, nid: int) -> int:
        n = self.nodes[nid]
        assert n.op == "CONST"
        return int(n.imm)  # type: ignore[arg-type]

    # ----- leaves -----------------------------------------------------------------------------
    def const(self, v: int) -> int:
        return self._mk("CONST", (), int(v) & self.mask)

    def reg(self, r: int) -> int:
        return self._mk("REG", (), int(r))

    def param(self, name: str) -> int:
        return self._mk("PARAM", (), str(name))

    # ----- arithmetic -------------------------------------------------------------------------
    def add(self, a: int, b: int) -> int:
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) + self.cval(b))
        if a == self.zero:
            return b
        if b == self.zero:
            return a
        return self._mk("ADD", (a, b))

    def neg(self, a: int) -> int:
        if self.is_const(a):
            return self.const(-self.cval(a))
        n = self.nodes[a]
        if n.op == "NEG":
            return n.args[0]
        return self._mk("NEG", (a,))

    def sub(self, a: int, b: int) -> int:
        if a == b:
            return self.zero
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) - self.cval(b))
        if b == self.zero:
            return a
        if a == self.zero:
            return self.neg(b)
        return self._mk("SUB", (a, b))

    def rotl(self, a: int, k: int) -> int:
        k %= self.w
        if k == 0:
            return a
        if self.is_const(a):
            v = self.cval(a)
            return self.const(((v << k) | (v >> (self.w - k))) & self.mask)
        n = self.nodes[a]
        if n.op == "ROTL":
            return self.rotl(n.args[0], int(n.imm) + k)  # type: ignore[arg-type]
        return self._mk("ROTL", (a,), k)

    def rotr(self, a: int, k: int) -> int:
        return self.rotl(a, (self.w - k % self.w) % self.w)

    def mulc(self, a: int, k: int) -> int:
        """a * k mod 2^w for a constant k."""
        k &= self.mask
        if k == 0:
            return self.zero
        if k == 1:
            return a
        if k == self.mask:
            return self.neg(a)
        if self.is_const(a):
            return self.const(self.cval(a) * k)
        n = self.nodes[a]
        if n.op == "MULC":
            return self.mulc(n.args[0], int(n.imm) * k)  # type: ignore[arg-type]
        return self._mk("MULC", (a,), k)

    # ----- bitwise ----------------------------------------------------------------------------
    def not_(self, a: int) -> int:
        if self.is_const(a):
            return self.const(~self.cval(a))
        n = self.nodes[a]
        if n.op == "NOT":
            return n.args[0]
        return self._mk("NOT", (a,))

    def and_(self, a: int, b: int) -> int:
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) & self.cval(b))
        if a == self.zero or b == self.zero:
            return self.zero
        if a == self.ones:
            return b
        if b == self.ones:
            return a
        if a == b:
            return a
        if self._is_not_of(a, b):
            return self.zero
        return self._mk("AND", (a, b))

    def or_(self, a: int, b: int) -> int:
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) | self.cval(b))
        if a == self.ones or b == self.ones:
            return self.ones
        if a == self.zero:
            return b
        if b == self.zero:
            return a
        if a == b:
            return a
        if self._is_not_of(a, b):
            return self.ones
        return self._mk("OR", (a, b))

    def xor(self, a: int, b: int) -> int:
        if self.is_const(a) and self.is_const(b):
            return self.const(self.cval(a) ^ self.cval(b))
        if a == b:
            return self.zero
        if a == self.zero:
            return b
        if b == self.zero:
            return a
        if a == self.ones:
            return self.not_(b)
        if b == self.ones:
            return self.not_(a)
        if self._is_not_of(a, b):
            return self.ones
        return self._mk("XOR", (a, b))

    def _is_not_of(self, a: int, b: int) -> bool:
        na, nb = self.nodes[a], self.nodes[b]
        return (na.op == "NOT" and na.args[0] == b) or (nb.op == "NOT" and nb.args[0] == a)

    def mux(self, s: int, a: int, b: int) -> int:
        """(s & a) | (~s & b)"""
        if a == b:
            return a
        if s == self.ones:
            return a
        if s == self.zero:
            return b
        if s == a:
            return self.or_(s, b)
        if s == b:
            return self.and_(s, a)
        if a == self.ones and b == self.zero:
            return s
        if a == self.zero and b == self.ones:
            return self.not_(s)
        if b == self.zero:  # (s & a) | (~s & 0)
            return self.and_(s, a)
        if a == self.zero:  # (s & 0) | (~s & b)
            return self.and_(self.not_(s), b)
        if b == self.ones:  # (s & a) | ~s
            return self.or_(self.not_(s), a)
        if a == self.ones:  # s | (~s & b)
            return self.or_(s, b)
        if self.is_const(s) and self.is_const(a) and self.is_const(b):
            sv = self.cval(s)
            return self.const((sv & self.cval(a)) | (~sv & self.cval(b)))
        return self._mk("MUX", (s, a, b))

    def maj(self, a: int, b: int, c: int) -> int:
        if a == b or a == c:
            return a
        if b == c:
            return b
        if self.is_const(a) and self.is_const(b) and self.is_const(c):
            x, y, z = self.cval(a), self.cval(b), self.cval(c)
            return self.const((x & y) | (x & z) | (y & z))
        for p, q, r in ((a, b, c), (b, a, c), (c, a, b)):
            if p == self.zero:
                return self.and_(q, r)
            if p == self.ones:
                return self.or_(q, r)
        return self._mk("MAJ", (a, b, c))

    # ----- rebuilding --------------------------------------------------------------------------
    def rebuild(self, nid: int, args: list[int]) -> int:
        """Node nid with new arguments, through the simplifying constructors."""
        n = self.nodes[nid]
        op = n.op
        if op in ("CONST", "REG", "PARAM"):
            return nid
        if op == "ADD":
            return self.add(*args)
        if op == "SUB":
            return self.sub(*args)
        if op == "NEG":
            return self.neg(args[0])
        if op == "NOT":
            return self.not_(args[0])
        if op == "ROTL":
            return self.rotl(args[0], int(n.imm))  # type: ignore[arg-type]
        if op == "MULC":
            return self.mulc(args[0], int(n.imm))  # type: ignore[arg-type]
        if op == "AND":
            return self.and_(*args)
        if op == "OR":
            return self.or_(*args)
        if op == "XOR":
            return self.xor(*args)
        if op == "MUX":
            return self.mux(*args)
        if op == "MAJ":
            return self.maj(*args)
        raise ValueError(op)

    def substitute(self, nid: int, mapping: Mapping[int, int], memo: dict[int, int] | None = None) -> int:
        """Replace nodes (keys: node ids, e.g. REG nodes) by other nodes, bottom-up with simplification."""
        if memo is None:
            memo = {}
        stack = [nid]
        while stack:
            cur = stack[-1]
            if cur in memo:
                stack.pop()
                continue
            if cur in mapping:
                memo[cur] = mapping[cur]
                stack.pop()
                continue
            n = self.nodes[cur]
            pending = [x for x in n.args if x not in memo]
            if pending:
                stack.extend(pending)
                continue
            stack.pop()
            memo[cur] = self.rebuild(cur, [memo[x] for x in n.args]) if n.args else cur
        return memo[nid]

    def params(self, nid: int) -> frozenset[str]:
        n = self.nodes[nid]
        if n.op == "PARAM":
            return frozenset((str(n.imm),))
        acc: set[str] = set()
        for x in n.args:
            acc |= self.params(x)
        return frozenset(acc)

    def topo(self, roots: list[int]) -> list[int]:
        """All nodes reachable from roots, children before parents."""
        seen: set[int] = set()
        out: list[int] = []
        for r in roots:
            stack: list[tuple[int, bool]] = [(r, False)]
            while stack:
                cur, done = stack.pop()
                if done:
                    out.append(cur)
                    continue
                if cur in seen:
                    continue
                seen.add(cur)
                stack.append((cur, True))
                for a in self.nodes[cur].args:
                    if a not in seen:
                        stack.append((a, False))
        return out

    # ----- additive normal form ---------------------------------------------------------------
    def linear_terms(self, e: int) -> tuple[dict[int, int], int]:
        """Flatten the additive structure (ADD/SUB/NEG/MULC/CONST) of e into {term: coefficient} + constant."""
        terms: dict[int, int] = {}
        const = 0
        stack = [(e, 1)]
        m = self.mask
        while stack:
            n, c = stack.pop()
            node = self.nodes[n]
            if node.op == "ADD":
                stack.append((node.args[0], c))
                stack.append((node.args[1], c))
            elif node.op == "SUB":
                stack.append((node.args[0], c))
                stack.append((node.args[1], (-c) & m))
            elif node.op == "NEG":
                stack.append((node.args[0], (-c) & m))
            elif node.op == "MULC":
                stack.append((node.args[0], (c * int(node.imm)) & m))  # type: ignore[arg-type]
            elif node.op == "CONST":
                const = (const + c * int(node.imm)) & m  # type: ignore[arg-type]
            else:
                terms[n] = (terms.get(n, 0) + c) & m
        return {t: k for t, k in terms.items() if k}, const

    def normalize_sum(self, e: int) -> int:
        """Canonical sum: terms sorted by structural hash, cancelled terms removed (+Q_r in one window, -Q_r in the other)."""
        terms, const = self.linear_terms(e)
        out = self.const(const)
        for t in sorted(terms, key=self.shash):  # canonical order, independent of node ids
            k = terms[t]
            if k == 1:
                out = self.add(out, t)
            elif k == self.mask:
                out = self.sub(out, t)
            else:
                out = self.add(out, self.mulc(t, k))
        return out

    # ----- queries ----------------------------------------------------------------------------
    def regs(self, nid: int) -> frozenset[int]:
        """Register indices occurring in the expression."""
        cached = self._regs_cache.get(nid)
        if cached is not None:
            return cached
        n = self.nodes[nid]
        if n.op == "REG":
            out = frozenset((int(n.imm),))  # type: ignore[arg-type]
        else:
            acc: set[int] = set()
            for x in n.args:
                acc |= self.regs(x)
            out = frozenset(acc)
        self._regs_cache[nid] = out
        return out

    def evaluate(self, nid: int, env: Mapping[int | str, int], memo: dict[int, int] | None = None) -> int:
        """Exact value; env maps register index -> value and parameter name -> value."""
        if memo is None:
            memo = {}
        stack = [nid]
        m = self.mask
        while stack:
            cur = stack[-1]
            if cur in memo:
                stack.pop()
                continue
            n = self.nodes[cur]
            pending = [x for x in n.args if x not in memo]
            if pending:
                stack.extend(pending)
                continue
            stack.pop()
            a = [memo[x] for x in n.args]
            op = n.op
            if op == "CONST":
                v = int(n.imm)  # type: ignore[arg-type]
            elif op == "REG" or op == "PARAM":
                key = n.imm
                if key not in env:
                    raise KeyError(f"no value for {op} {key}")
                v = env[key] & m  # type: ignore[index]
            elif op == "ADD":
                v = (a[0] + a[1]) & m
            elif op == "SUB":
                v = (a[0] - a[1]) & m
            elif op == "NEG":
                v = (-a[0]) & m
            elif op == "NOT":
                v = ~a[0] & m
            elif op == "ROTL":
                k = int(n.imm)  # type: ignore[arg-type]
                v = ((a[0] << k) | (a[0] >> (self.w - k))) & m
            elif op == "MULC":
                v = (a[0] * int(n.imm)) & m  # type: ignore[arg-type]
            elif op == "AND":
                v = a[0] & a[1]
            elif op == "OR":
                v = a[0] | a[1]
            elif op == "XOR":
                v = a[0] ^ a[1]
            elif op == "MUX":
                v = (a[0] & a[1]) | (~a[0] & a[2] & m)
            elif op == "MAJ":
                v = (a[0] & a[1]) | (a[0] & a[2]) | (a[1] & a[2])
            else:  # pragma: no cover - guarded by OPS
                raise ValueError(f"unknown op {op}")
            memo[cur] = v
        return memo[nid]

    def show(self, nid: int, limit: int = 2000) -> str:
        """Human-readable infix form (for plans and error messages), cut after about ``limit`` characters.
        The budget matters: shared subexpressions are printed once per use, so the full text of a deep DAG can
        be exponentially long."""
        budget = [limit]

        def rec(x: int) -> str:
            if budget[0] <= 0:
                return "..."
            n = self.nodes[x]
            if n.op == "CONST":
                out = f"0x{int(n.imm):0{max(1, self.w // 4)}x}"  # type: ignore[arg-type]
            elif n.op == "REG":
                out = f"Q{n.imm}"
            elif n.op == "PARAM":
                out = f"${n.imm}"
            else:
                budget[0] -= 2
                s = [rec(a) for a in n.args]
                if n.op == "ADD":
                    out = f"({s[0]} + {s[1]})"
                elif n.op == "SUB":
                    out = f"({s[0]} - {s[1]})"
                elif n.op == "NEG":
                    out = f"-{s[0]}"
                elif n.op == "NOT":
                    out = f"~{s[0]}"
                elif n.op == "ROTL":
                    out = f"rotl({s[0]}, {n.imm})"
                elif n.op == "MULC":
                    out = f"({s[0]} * 0x{int(n.imm):x})"  # type: ignore[arg-type]
                elif n.op in ("AND", "OR", "XOR"):
                    sym = {"AND": "&", "OR": "|", "XOR": "^"}[n.op]
                    out = f"({s[0]} {sym} {s[1]})"
                else:
                    out = f"{n.op.lower()}({', '.join(s)})"
                return out
            budget[0] -= len(out)
            return out

        text = rec(nid)
        return text if len(text) <= limit else text[:limit] + "..."

    def shash(self, nid: int) -> str:
        """Structural hash, independent of node ids and construction history (arguments of commutative ops are
        hashed as a sorted multiset). Linear in the DAG size (memoized)."""
        memo = self._shash_cache
        if nid in memo:
            return memo[nid]
        for cur in self.topo([nid]):
            if cur in memo:
                continue
            n = self.nodes[cur]
            kids = [memo[a] for a in n.args]
            if n.op in COMMUTATIVE:
                kids.sort()
            h = hashlib.sha256(f"{n.op}|{n.imm}|{','.join(kids)}".encode()).hexdigest()[:32]
            memo[cur] = h
        return memo[nid]
