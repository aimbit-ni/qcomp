"""C code generation for qcomp v0 plans.

The generated solver is one C file that includes runtime/qrt.h and, at its end, the generic runtime part
runtime/qmain.inc. Layout of the generated part:

- spec code (windows, check of all equations, forward run): generated from the hash specification only, NOT from
  the plan, so the final checks are independent of the model;
- the outer walk: free words over bijective Feistel counters, total pivots, masked pivots as condition + neutral
  loop; steps are scheduled by readiness (total steps as early as possible, conditions before new free loops);
- the core stage: all maximal outer subexpressions of the candidate-stage expressions are computed once per
  instance (``compute_atoms``: OA[] exact u32, A[] mod N for the ideal model); treated residuals, true coupling
  checks, guess evaluation and the chain then read OA[] and only compute the core-dependent part;
- one solver function per variant with its constants inlined: base = Linv * rhs mod N', class-sorted noise
  table, CRT over the singular primes of det(Lambda), alias 0 <-> 0xFFFFFFFF.

Every candidate goes through one acceptance pipeline (qmain.inc, ``on_candidate``):
  (0) guess pre-check (x and M) == g   (1) treated residuals == 0 exactly   (2) true coupling values
  (3) all equations from the full register state   (4) forward run of the recovered block against the target
  (5) unique-block set, JSONL "hit" line. A failure after (2) is reported as a "bug" line, never skipped silently.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .design import resolve
from .ir import Ctx
from .plan import CODEGEN_VERSION, OuterStep, Plan
from .spec import iv_registers, output_registers

RUNTIME_DIR = Path(__file__).with_name("runtime")
RUNTIME_H = "qrt.h"


class CEmitter:
    """Emit u32 C statements for IR roots. Leaves: REG/PARAM via callbacks; ``leaf`` may map any node to a
    precomputed name (then its subtree is not emitted)."""

    def __init__(self, ctx: Ctx, reg: Callable[[int], str], param: Callable[[str], str], prefix: str = "t",
                 leaf: Callable[[int], str | None] | None = None, *, word_type: str = "uint32_t",
                 rotate_function: str = "rotl32", word_mask: int | None = None):
        self.ctx, self.reg, self.param, self.prefix, self.leaf = ctx, reg, param, prefix, leaf
        self.word_type, self.rotate_function, self.word_mask = word_type, rotate_function, word_mask

    def emit(self, roots: list[int]) -> tuple[list[str], list[str]]:
        ctx = self.ctx
        names: dict[int, str] = {}
        order: list[int] = []
        seen: set[int] = set()
        for r in roots:
            stack: list[tuple[int, bool]] = [(r, False)]
            while stack:
                cur, done = stack.pop()
                if done:
                    order.append(cur)
                    continue
                if cur in seen:
                    continue
                seen.add(cur)
                lf = self.leaf(cur) if self.leaf else None
                if lf is not None:
                    names[cur] = lf
                    continue
                stack.append((cur, True))
                for a in ctx.nodes[cur].args:
                    if a not in seen:
                        stack.append((a, False))
        stmts: list[str] = []
        for nid in order:
            n = ctx.nodes[nid]
            if n.op == "CONST":
                names[nid] = f"0x{int(n.imm):08x}u"  # type: ignore[arg-type]
                continue
            if n.op == "REG":
                names[nid] = self.reg(int(n.imm))  # type: ignore[arg-type]
                continue
            if n.op == "PARAM":
                names[nid] = self.param(str(n.imm))
                continue
            a = [names[x] for x in n.args]
            op = n.op
            if op == "ADD":
                e = f"{a[0]} + {a[1]}"
            elif op == "SUB":
                e = f"{a[0]} - {a[1]}"
            elif op == "NEG":
                e = f"0u - {a[0]}"
            elif op == "NOT":
                e = f"~{a[0]}"
            elif op == "ROTL":
                e = f"{self.rotate_function}({a[0]}, {int(n.imm)})"
            elif op == "MULC":
                e = f"{a[0]} * 0x{int(n.imm):08x}u"  # type: ignore[arg-type]
            elif op == "AND":
                e = f"{a[0]} & {a[1]}"
            elif op == "OR":
                e = f"{a[0]} | {a[1]}"
            elif op == "XOR":
                e = f"{a[0]} ^ {a[1]}"
            elif op == "MUX":
                e = f"({a[0]} & {a[1]}) | (~{a[0]} & {a[2]})"
            elif op == "MAJ":
                e = f"({a[0]} & {a[1]}) | ({a[0]} & {a[2]}) | ({a[1]} & {a[2]})"
            else:
                raise ValueError(op)
            name = f"{self.prefix}{nid}"
            stmts.append(f"{self.word_type} {name} = ({self.word_type})({e});")
            if self.word_mask is not None:
                stmts.append(f"{name} &= {self.word_mask}u;")
            names[nid] = name
        return stmts, [names[r] for r in roots]


def _R(r: int) -> str:
    return f"R({r})"


def _no_param(p: str) -> str:
    raise ValueError(f"parameter {p} in an outer expression")


def _ind(lines: list[str], k: int) -> list[str]:
    return [("    " * k) + ln for ln in lines]


def _hexlist(xs: list[int], suffix: str = "ull") -> str:
    return ", ".join(f"0x{x:08x}{suffix}" for x in xs) if xs else "0"


def _cstr(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


# --------------------------------------------------------------------------------------------------------------
# spec code (independent of the plan)
# --------------------------------------------------------------------------------------------------------------
def _spec_code(plan: Plan) -> list[str]:
    sp, n = plan.design.spec, plan.design.steps
    fexpr = {"F": "(x & y) | (~x & z)", "G": "(x & z) | (y & ~z)", "H": "x ^ y ^ z", "I": "y ^ (x | ~z)",
             "MAJ": "(x & y) | (x & z) | (y & z)"}
    out = [f"static const uint32_t SPEC_K[NSTEPS] = {{{_hexlist([sp.consts[t] for t in range(n)], suffix='u')}}};",
           f"static const int SPEC_S[NSTEPS] = {{{', '.join(str(sp.shifts[t]) for t in range(n))}}};",
           f"static const int SPEC_G[NSTEPS] = {{{', '.join(str(sp.word_index[t]) for t in range(n))}}};",
           "static inline uint32_t spec_f(int t, uint32_t x, uint32_t y, uint32_t z) {",
           "    switch (t) {"]
    for t in range(n):
        out.append(f"    case {t}: return {fexpr[sp.funcs[t]]};")
    out += ["    }", "    return 0;", "}"]
    top = "R(t) - R(t - 1)" if sp.window_minus_prev else "R(t)"
    out += ["static inline uint32_t window(int t) {",
            f"    return rotr32({top}, SPEC_S[t]) - R(t - 4) - spec_f(t, R(t - 1), R(t - 2), R(t - 3)) - SPEC_K[t];",
            "}",
            "static int check_all(void) {",
            "    for (int t = 16; t < NSTEPS; t++) if (window(t) != window(SPEC_G[t])) return 0;",
            "    return 1;",
            "}"]
    regs = output_registers(sp, n)
    step = "QF(t - 1) + v" if sp.window_minus_prev else "v"
    out += ["static int forward_ok(const uint32_t M[16]) {",
            "    uint32_t q[NSTEPS + 4];",
            "    q[0] = IV_Q[0]; q[1] = IV_Q[1]; q[2] = IV_Q[2]; q[3] = IV_Q[3];",
            "#define QF(r) q[(r) + 4]",
            "    for (int t = 0; t < NSTEPS; t++) {",
            ("        uint32_t v = rotl32(QF(t - 4) + spec_f(t, QF(t - 1), QF(t - 2), QF(t - 3)) + SPEC_K[t] "
             "+ M[SPEC_G[t]], SPEC_S[t]);"),
            f"        QF(t) = {step};",
            "    }",
            (f"    int ok = QF({regs[0]}) == TGT[0] && QF({regs[1]}) == TGT[1] && QF({regs[2]}) == TGT[2] "
             f"&& QF({regs[3]}) == TGT[3];"),
            "#undef QF",
            "    return ok;",
            "}"]
    return out


# --------------------------------------------------------------------------------------------------------------
# outer walk
# --------------------------------------------------------------------------------------------------------------
def schedule(plan: Plan) -> list[OuterStep]:
    """Readiness order: all total steps whose inputs are known, then a ready masked step (its condition prunes
    early), otherwise the next free word in plan order."""
    ctx = plan.ctx
    unknown = set(plan.system.unknowns)

    def needs(s: OuterStep) -> set[int]:
        if s.kind == "free":
            return set()
        p = s.pivot
        assert p is not None and p.inverse is not None
        roots = [p.inverse]
        if s.kind == "masked":
            assert p.condition is not None and p.neutral_mask is not None
            roots += [p.condition, p.neutral_mask]
        acc: set[int] = set()
        for r in roots:
            acc |= ctx.regs(r)
        return (acc & unknown) - {s.var}

    pending = list(plan.outer)
    assigned: set[int] = set()
    order: list[OuterStep] = []
    while pending:
        moved = True
        while moved:
            moved = False
            for s in list(pending):
                if s.kind == "total" and needs(s) <= assigned:
                    order.append(s)
                    pending.remove(s)
                    assigned.add(s.var)
                    moved = True
        if not pending:
            break
        nxt = next((s for s in pending if s.kind == "masked" and needs(s) <= assigned), None)
        if nxt is None:
            nxt = next((s for s in pending if s.kind == "free"), None)
        if nxt is None:
            raise ValueError(f"outer steps with unsatisfiable inputs: {[(s.eq, s.var) for s in pending]}")
        order.append(nxt)
        pending.remove(nxt)
        assigned.add(nxt.var)
    return order


def _outer_walk(plan: Plan, *, filter_path: bool = False,
                name: str = "outer_walk") -> tuple[list[str], list[dict]]:
    ctx = plan.ctx
    lines = [f"static void {name}(uint64_t key) {{"]
    depth, level = 1, 0
    closers: list[str] = []
    pnames: dict[str, str] = {}
    levels: list[dict] = []
    tick = "if (STOP || (!(++TICKS & 0x3FFu) && tick_stop())) return;"
    unknown = set(plan.system.unknowns)
    assigned: set[int] = set()
    gpending = list(range(len(plan.guesses)))

    def place_guess_filters() -> None:
        """Weight filter wt(M_k) <= KMAX of guess k as early as its mask is known (search phase only)."""
        for k in list(gpending):
            mask = plan.guesses[k].mask
            assert mask is not None
            if not (ctx.regs(mask) & unknown) <= assigned:
                continue
            gpending.remove(k)
            pad = "    " * depth
            st, ex = CEmitter(ctx, _R, _no_param, prefix=f"gf{k}_").emit([mask])
            fail = "continue;" if level > 0 else "{ PRECOND_FAIL = 1; return; }"
            lines.extend([f"{pad}if (GUESS_FILTER) {{", *_ind(st, depth + 1), f"{pad}    GF_TRY++;",
                          f"{pad}    if ((uint64_t)__builtin_popcount({ex[0]}) > KMAX) {{ GF_SKIP++; {fail} }}",
                          f"{pad}}}"])
            levels.append({"level": level, "kind": "guess_filter", "var": k})

    place_guess_filters()
    ordered = schedule(plan)
    batched: set[int] = set()
    for step_index, step in enumerate(ordered):
        if step_index in batched:
            continue
        pad = "    " * depth
        if filter_path and step.kind == "total" and gpending:
            batch: list[OuterStep] = []
            substitutions: dict[int, int] = {}
            for batch_index in range(step_index, len(ordered)):
                member = ordered[batch_index]
                if member.kind != "total":
                    break
                assert member.pivot is not None and member.pivot.inverse is not None
                substitutions[ctx.reg(member.var)] = ctx.substitute(member.pivot.inverse, substitutions)
                batch.append(member)
                batched.add(batch_index)
            pending_masks: list[tuple[int, int]] = []
            available = set(assigned)
            for member in batch:
                available.add(member.var)
                for guess_index in list(gpending):
                    mask = plan.guesses[guess_index].mask
                    assert mask is not None
                    if (ctx.regs(mask) & unknown) <= available:
                        pending_masks.append((guess_index, ctx.substitute(mask, substitutions)))
                        gpending.remove(guess_index)
            cached: dict[int, str] = {}
            prefix = f"filter_{step_index}_"

            def emit_cached(roots: list[int], *, names: dict[int, str] = cached,
                            node_prefix: str = prefix) -> tuple[list[str], list[str]]:
                statements, expressions = CEmitter(ctx, _R, _no_param, prefix=node_prefix,
                                                  leaf=names.get).emit(roots)
                for node_index in ctx.topo(roots):
                    if ctx.nodes[node_index].op not in ("CONST", "REG", "PARAM"):
                        names[node_index] = f"{node_prefix}{node_index}"
                return statements, expressions

            lines.append(f"{pad}{{")
            for guess_index, mask in pending_masks:
                statements, expressions = emit_cached([mask])
                fail = "continue;" if level > 0 else "{ PRECOND_FAIL = 1; return; }"
                lines += [*_ind(statements, depth + 1), f"{pad}    if (GUESS_FILTER) {{",
                          f"{pad}        GF_TRY++;",
                          (f"{pad}        if ((uint64_t)__builtin_popcount({expressions[0]}) > KMAX) "
                           f"{{ GF_SKIP++; {fail} }}"), f"{pad}    }}"]
                levels.append({"level": level, "kind": "guess_filter", "var": guess_index})
            statements, expressions = emit_cached([substitutions[ctx.reg(member.var)] for member in batch])
            lines += _ind(statements, depth + 1)
            lines += [f"{pad}    R({member.var}) = {expression};"
                      for member, expression in zip(batch, expressions)]
            lines.append(f"{pad}}}")
            assigned.update(member.var for member in batch)
            continue
        if step.kind == "free":
            lim = "0x100000000ull" if level == 0 else "INNER_LIMIT"
            start = "WALK_START" if level == 0 else "0"
            lines += [f"{pad}for (uint64_t c{level} = {start}; c{level} < {lim}; c{level}++) {{",
                      f"{pad}    {tick}",
                      (f"{pad}    R({step.var}) = qrt_feistel32((uint32_t)c{level}, key + {level + 1}ull * "
                       f"0x9E3779B97F4A7C15ull);")]
            if level == 0:
                lines.append(f"{pad}    WALK_CTR0 = c0;")
            closers.append(f"{pad}}}")
            levels.append({"level": level, "kind": "free", "var": step.var})
            depth += 1
            level += 1
            assigned.add(step.var)
            place_guess_filters()
            continue
        p = step.pivot
        assert p is not None and p.inverse is not None
        if step.kind == "total":
            st, ex = CEmitter(ctx, _R, lambda s: pnames[s], prefix=f"s{step.var}_").emit([p.inverse])
            lines += [f"{pad}{{", *_ind(st, depth + 1), f"{pad}    R({step.var}) = {ex[0]};", f"{pad}}}"]
            assigned.add(step.var)
            place_guess_filters()
            continue
        assert p.condition is not None and p.neutral_mask is not None
        st, ex = CEmitter(ctx, _R, _no_param, prefix=f"m{step.var}_").emit([p.condition, p.neutral_mask])
        lv = level
        fail = "continue;" if level > 0 else "{ PRECOND_FAIL = 1; return; }"
        lines += [f"{pad}uint32_t nm{lv};",
                  f"{pad}{{", *_ind(st, depth + 1),
                  f"{pad}    COND_TRY++;",
                  f"{pad}    if (!RELAX && ({ex[0]}) != 0u) {fail}",
                  f"{pad}    COND_HIT++;",
                  f"{pad}    nm{lv} = {ex[1]};",
                  f"{pad}}}",
                  f"{pad}uint64_t lim{lv} = neutral_limit(nm{lv});",
                  f"{pad}uint32_t base{lv} = (uint32_t)qrt_sm(&WALK_RNG) & nm{lv}, seq{lv} = 0;",
                  f"{pad}for (uint64_t it{lv} = 0; it{lv} < lim{lv}; it{lv}++, seq{lv} = (seq{lv} - nm{lv}) & nm{lv}) {{",
                  f"{pad}    {tick}",
                  f"{pad}    uint32_t pat{lv} = RANDPAT ? ((uint32_t)qrt_sm(&WALK_RNG) & nm{lv}) : (seq{lv} ^ base{lv});"]
        pnames[str(p.neutral_param)] = f"pat{lv}"
        st, ex = CEmitter(ctx, _R, lambda s: pnames[s], prefix=f"n{step.var}_").emit([p.inverse])
        lines += [f"{pad}    {{", *_ind(st, depth + 2), f"{pad}        R({step.var}) = {ex[0]};", f"{pad}    }}"]
        closers.append(f"{pad}}}")
        levels.append({"level": level, "kind": "masked", "var": step.var, "eq": step.eq})
        depth += 1
        level += 1
        assigned.add(step.var)
        place_guess_filters()
    if gpending:
        raise ValueError(f"guess masks {gpending} depend on registers the outer walk never assigns")
    lines.append(("    " * depth) + "on_instance();")
    lines += list(reversed(closers))
    lines.append("}")
    return lines, levels


def _outer_walks(plan: Plan) -> tuple[list[str], list[dict]]:
    if not plan.guesses:
        return _outer_walk(plan)
    legacy, levels = _outer_walk(plan, name="outer_walk_legacy")
    filtered, _ = _outer_walk(plan, filter_path=True, name="outer_walk_filtered")
    return [*legacy, *filtered, "static void outer_walk(uint64_t key) {",
            "    if (FILTER_PATH) outer_walk_filtered(key); else outer_walk_legacy(key);", "}"], levels


# --------------------------------------------------------------------------------------------------------------
# core stage
# --------------------------------------------------------------------------------------------------------------
def _outer_leaves(ctx: Ctx, roots: list[int], core: set[int]) -> list[int]:
    """Maximal non-constant, non-register subexpressions without core registers and parameters."""
    seen: set[int] = set()
    out: list[int] = []
    stack = list(roots)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        node = ctx.nodes[n]
        if node.op in ("CONST", "REG", "PARAM"):
            continue
        if not (ctx.regs(n) & core) and not ctx.params(n):
            out.append(n)
            continue
        stack.extend(node.args)
    return sorted(out)


def _inverse_product(row: list[int], vector: str, modulus: int) -> str:
    scalar = "uint64_t" if sum(row) * (modulus - 1) < 1 << 64 else "unsigned __int128"
    return " + ".join(f"({scalar})0x{coefficient:x}ull * ({vector}[{column}] % 0x{modulus:x}ull)"
                      for column, coefficient in enumerate(row))


def _solve_fn(vi: int, v, d: int, ct_base: list[int],
              prechecks: dict[int, tuple[int, ...]] | None = None,
              coordinate_order: list[int] | None = None, *, guess_lanes: int = 1) -> list[str]:
    if guess_lanes != 1 and (guess_lanes != 4 or d != 1 or prechecks):
        raise ValueError("vector guess packets require one coordinate and no partial prechecks")
    s = v.solver
    np_ = s.reduced
    primes = list(s.singular)
    linv = s.inverse
    nj = 1
    for p in primes:
        nj *= p ** d
    L = [f"static void solve_{vi}(const uint64_t *rhs0, const uint32_t *f, const uint32_t *g) {{",
         f"    /* variant {vi} ({v.label}): N' = {np_:#x}, singular primes {primes or 'none'}, {nj} classes */",
         f"    const uint32_t *tx = TX[{vi}], *go = GOFF[{vi}];",
         "    uint32_t q[DCORE];"]
    for i in range(d):
        if np_ > 1:
            terms = _inverse_product(linv[i], "rhs0", np_)
            L.append(f"    uint64_t b{i} = (uint64_t)(({terms}) % 0x{np_:x}ull);")
        else:
            L.append(f"    uint64_t b{i} = 0;")
    for pj, p in enumerate(primes):
        for i in range(d):
            L.append(f"    uint32_t r{pj}_{i} = (uint32_t)(rhs0[{i}] % {p}u);")
    L += [f"    for (uint32_t J = 0; J < {nj}u; J++) {{",
          "        uint32_t lo = go[J], hi = go[J + 1];",
          "        if (lo == hi) continue;"]
    if primes:
        L.append(f"        const uint16_t *kap = KAPPA_{vi}[J];")
    for pj, p in enumerate(primes):
        idx_terms = []
        for i in range(d):
            L.append(f"        uint32_t c{pj}_{i} = r{pj}_{i} + kap[{pj * d + i}]; "
                     f"if (c{pj}_{i} >= {p}u) c{pj}_{i} -= {p}u;")
            idx_terms.append(f"c{pj}_{i}" + (f" * {p ** i}u" if i else ""))
        L += [f"        uint32_t i{pj} = {' + '.join(idx_terms)};",
              f"        uint32_t n{pj} = CT_CNT[{ct_base[pj]}u + i{pj}];",
              f"        if (!n{pj}) continue;",
              f"        const uint16_t *s{pj} = CT_SOL + (size_t)CT_OFF[{ct_base[pj]}u + i{pj}] * DCORE;"]
    L += ["        GROUPS++;"]
    if guess_lanes == 4:
        L += ["        uint32_t packet[4]; unsigned packet_size=0;"]
    L += ["        for (uint32_t e = lo; e < hi; e++) {",
          "            const uint32_t *xe = tx + (size_t)e * DCORE;"]
    order = coordinate_order if coordinate_order is not None else list(range(d))
    completed: set[int] = set()
    placed: set[int] = set()

    def final_coordinate(index: int, value: str, indentation: str) -> list[str]:
        statements = [f"{indentation}q[{index}] = (uint32_t){value};"]
        if prechecks is not None and guess_lanes == 1:
            statements.append(f"{indentation}CORE_COORDS++;")
        completed.add(index)
        for guess_index, dependencies in (prechecks or {}).items():
            if guess_index in placed or not set(dependencies) <= completed:
                continue
            placed.add(guess_index)
            guard = " && ".join(f"q[{coordinate}] != 0u" for coordinate in dependencies) or "1"
            statements += [f"{indentation}if (PREFILTER && {guard}) {{",
                           f"{indentation}    GP_TRY++;",
                           (f"{indentation}    if (!guess_precheck_{guess_index}(q, g)) "
                            "{ GP_SKIP++; continue; }"), f"{indentation}}}"]
        return statements

    if not primes and guess_lanes == 1:
        L.append("            CANDS++;")
    for i in order:
        L.append(f"            uint64_t x{i} = b{i} + xe[{i}]; if (x{i} >= 0x{np_:x}ull) x{i} -= 0x{np_:x}ull;")
        if not primes:
            L += final_coordinate(i, f"x{i}", "            ")
    depth = 3
    prev = "x"
    mod = np_
    for pj, p in enumerate(primes):
        pad = "    " * depth
        inv = pow(mod % p, -1, p)
        L += [f"{pad}for (uint32_t k{pj} = 0; k{pj} < n{pj}; k{pj}++) {{",
              f"{pad}    const uint16_t *sv{pj} = s{pj} + (size_t)k{pj} * DCORE;"]
        cur = f"y{pj}_"
        if pj == len(primes) - 1 and guess_lanes == 1:
            L.append(f"{pad}    CANDS++;")
        for i in order:
            L.append(f"{pad}    uint64_t {cur}{i} = {prev}{i} + 0x{mod:x}ull * (((uint64_t)sv{pj}[{i}] + {p}u - "
                     f"{prev}{i} % {p}u) * {inv}u % {p}u);")
            if pj == len(primes) - 1:
                L += final_coordinate(i, f"{cur}{i}", pad + "    ")
        prev = cur
        mod *= p
        depth += 1
    pad = "    " * depth
    zero = " || ".join(f"!q[{i}]" for i in range(d))
    if guess_lanes == 4:
        L += [f"{pad}packet[packet_size++] = q[0];", f"{pad}if (packet_size==4) {{",
              f"{pad}    vector_guess_packet({vi},packet,4,f,g); packet_size=0;", f"{pad}}}"]
    else:
        L.append(f"{pad}if ({zero}) alias_expand({vi}, q, f, g); else on_candidate({vi}, q, f, g);")
    for _ in primes:
        depth -= 1
        L.append(("    " * depth) + "}")
    L += ["        }"]
    if guess_lanes == 4:
        L += [f"        if (packet_size) vector_guess_packet({vi},packet,packet_size,f,g);"]
    L += ["    }", "}"]
    # table entry: x = Linv * mnu mod N', joint class J of mnu
    T = [f"static void table_entry_{vi}(const uint64_t *mnu, uint32_t *x, uint32_t *J) {{"]
    for i in range(d):
        if np_ > 1:
            terms = _inverse_product(linv[i], "mnu", np_)
            T.append(f"    x[{i}] = (uint32_t)(({terms}) % 0x{np_:x}ull);")
        else:
            T.append(f"    x[{i}] = 0;")
    jexpr = "0u"
    for p in reversed(primes):
        idx = " + ".join(f"(uint32_t)(mnu[{i}] % {p}u)" + (f" * {p ** i}u" if i else "") for i in range(d))
        jexpr = f"({idx}) + {p ** d}u * ({jexpr})"
    T += [f"    *J = {jexpr};", "}"]
    # class digits per joint class (same mixed radix as table_entry)
    K: list[str] = []
    if primes:
        rows = []
        for J in range(nj):
            rem = J
            digits: list[int] = []
            for p in primes:
                idx = rem % (p ** d)
                rem //= p ** d
                digits += [(idx // p ** i) % p for i in range(d)]
            rows.append("{" + ", ".join(map(str, digits)) + "}")
        K = [f"static const uint16_t KAPPA_{vi}[{nj}][{len(primes) * d}] = {{{', '.join(rows)}}};"]
    return K + L + T


def _walk_header(plan: Plan, levels: list[dict]) -> list[str]:
    """Declarations shared by core and core-free solvers (spec constants, registers, walk state)."""
    d_ = plan.design
    n = d_.steps
    sp = d_.spec
    ivq = iv_registers()
    return [
        f"/* generated by {CODEGEN_VERSION}: design {d_.name} (sha256 {d_.sha256()}), plan sha256 {plan.sha256()}",
        f" * spec {sp.name}, {n} steps, raw block, standard IV, state before feed-forward. DO NOT EDIT. */",
        f'#include "{RUNTIME_H}"',
        f"#define NSTEPS {n}",
        f"#define NLEVELS {len(levels)}",
        f"static const char *CODEGEN = {_cstr(CODEGEN_VERSION)};",
        f"static const char *DESIGN_NAME = {_cstr(d_.name)};",
        f"static const char *DESIGN_SHA = {_cstr(d_.sha256())};",
        f"static const char *PLAN_SHA = {_cstr(plan.sha256())};",
        f"static const char *SPEC_NAME = {_cstr(sp.name)};",
        "static uint32_t Qarr[NSTEPS + 8];",
        "#define R(r) Qarr[(r) + 4]",
        f"static const uint32_t IV_Q[4] = {{{_hexlist([ivq[-4], ivq[-3], ivq[-2], ivq[-1]], suffix='u')}}};",
        "static uint32_t TGT[4]; /* A, B, C, D as in the reference output */",
        f"static const int TGT_REGS[4] = {{{', '.join(str(r) for r in output_registers(sp, n))}}};",
        "static volatile int STOP = 0;",
        "static int PRECOND_FAIL = 0, RELAX = 0, RANDPAT = 0;",
        "static uint64_t TICKS = 0, WALK_START = 0, WALK_CTR0 = 0, WALK_RNG = 0, INNER_LIMIT = 0x100000000ull;",
        "static uint64_t NEUTRAL_CAP = 0, COND_TRY = 0, COND_HIT = 0, GROUPS = 0, CANDS = 0;",
        "static uint64_t KMAX = 5, GF_TRY = 0, GF_SKIP = 0;",
        "static int GUESS_FILTER = 0;",
        "static int PREFILTER = 1, FILTER_PATH = 1;",
        "static inline uint64_t neutral_limit(uint32_t nm) {",
        "    uint64_t all = 1ull << __builtin_popcount(nm);",
        "    return (NEUTRAL_CAP && NEUTRAL_CAP < all) ? NEUTRAL_CAP : all;",
        "}",
        "static int tick_stop(void);",
        "static void on_instance(void);",
    ]


def _fill_bound(plan: Plan) -> list[str]:
    fill = []
    for r in sorted(plan.design.bindings):
        kind, val = resolve(plan.design.bindings, r)
        fill.append(f"    R({r}) = {f'0x{val:08x}u' if kind == 'const' else _R(val)};")
    return ["static inline void fill_bound(void) {", *fill, "}"]


def _generate_direct(plan: Plan) -> str:
    """Solver for a plan without a core: every outer instance determines all registers; the runtime
    (runtime/qdirect.inc) checks all equations from the spec code and runs the block forward against the target."""
    walk, levels = _outer_walks(plan)
    L = _walk_header(plan, levels)
    L += _spec_code(plan)
    L += _fill_bound(plan)
    L += walk
    lv_txt = " ".join(f"{x['kind']}:{'f' if x['kind'] == 'guess_filter' else 'Q'}{x['var']}" for x in levels)
    L.append(f"static const char *LEVELS_TXT = {_cstr(lv_txt)};")
    L.append((RUNTIME_DIR / "qdirect.inc").read_text())
    return "\n".join(L) + "\n"


def generate(plan: Plan, *, guess_lanes: int = 1) -> str:
    if type(guess_lanes) is not int or guess_lanes not in (1, 4):
        raise ValueError("guess_lanes must be 1 or 4")
    if plan.core is None:
        return _generate_direct(plan)
    ctx = plan.ctx
    d_ = plan.design
    n = d_.steps
    sp = d_.spec
    core = plan.core
    dcore = len(core.core)
    nvar = len(plan.variants)
    nguess = len(plan.guesses)
    if nguess > 2:
        raise ValueError("v0 codegen supports at most 2 guessed couplings")
    if dcore > 8:
        raise ValueError("v0 codegen supports cores up to dimension 8")
    qidx = {q: i for i, q in enumerate(core.core)}
    gidx = {str(c.param): i for i, c in enumerate(plan.guesses)}
    coreset = set(core.core)

    def reg_core(r: int) -> str:
        return f"q[{qidx[r]}]" if r in qidx else _R(r)

    def param_f(p: str) -> str:
        return f"f[{gidx[p]}]"

    # ---- candidate-stage roots and their outer leaves
    fatal_roots: list[list[int]] = []
    for v in plan.variants:
        rr: list[int] = []
        for c in plan.fatal:
            rr += [c.node, c.variants[v.choice[c.node]][1]]
        fatal_roots.append(rr)
    guess_roots: list[list[int]] = [[int(c.active), c.node] for c in plan.guesses]  # type: ignore[arg-type]
    chain_roots = [e for _, _, e in core.chain]
    all_roots = [x for v in plan.variants for x in v.treated] + [x for rr in fatal_roots for x in rr]
    all_roots += [x for rr in guess_roots for x in rr] + chain_roots
    all_roots += [int(c.mask) for c in plan.guesses] + [int(c.const) for c in plan.guesses]  # type: ignore[arg-type]
    leaves = _outer_leaves(ctx, all_roots, coreset)
    lidx = {x: i for i, x in enumerate(leaves)}

    def leaf(nid: int) -> str | None:
        return f"OA[{lidx[nid]}]" if nid in lidx else None

    def outer_value(nid: int) -> str:
        node = ctx.nodes[nid]
        if node.op == "CONST":
            return f"0x{int(node.imm):08x}u"  # type: ignore[arg-type]
        if node.op == "REG":
            return _R(int(node.imm))  # type: ignore[arg-type]
        return f"OA[{lidx[nid]}]"

    ivq = iv_registers()
    walk, levels = _outer_walks(plan)
    L: list[str] = [
        f"/* generated by {CODEGEN_VERSION}: design {d_.name} (sha256 {d_.sha256()}), plan sha256 {plan.sha256()}",
        f" * spec {sp.name}, {n} steps, raw block, standard IV, state before feed-forward. DO NOT EDIT. */",
        f'#include "{RUNTIME_H}"',
        f"#define NSTEPS {n}", f"#define DCORE {dcore}", f"#define NVAR {nvar}", f"#define NGUESS {nguess}",
        "#define NGUESS_A (NGUESS ? NGUESS : 1)",
        f"#define NLEVELS {len(levels)}",
        f"static const char *CODEGEN = {_cstr(CODEGEN_VERSION)};",
        f"static const char *DESIGN_NAME = {_cstr(d_.name)};",
        f"static const char *DESIGN_SHA = {_cstr(d_.sha256())};",
        f"static const char *PLAN_SHA = {_cstr(plan.sha256())};",
        f"static const char *SPEC_NAME = {_cstr(sp.name)};",
        f"static const char *VARIANT_LABEL[NVAR] = {{{', '.join(_cstr(v.label) for v in plan.variants)}}};",
        "static uint32_t Qarr[NSTEPS + 8];",
        "#define R(r) Qarr[(r) + 4]",
        f"static const uint32_t IV_Q[4] = {{{_hexlist([ivq[-4], ivq[-3], ivq[-2], ivq[-1]], suffix='u')}}};",
        "static uint32_t TGT[4]; /* A, B, C, D as in the reference output */",
        f"static const int TGT_REGS[4] = {{{', '.join(str(r) for r in output_registers(sp, n))}}};",
        "static volatile int STOP = 0;",
        "static int PRECOND_FAIL = 0, RELAX = 0, RANDPAT = 0;",
        "static uint64_t TICKS = 0, WALK_START = 0, WALK_CTR0 = 0, WALK_RNG = 0, INNER_LIMIT = 0x100000000ull;",
        "static uint64_t NEUTRAL_CAP = 0, COND_TRY = 0, COND_HIT = 0, GROUPS = 0, CANDS = 0;",
        "static uint64_t KMAX = 5, GF_TRY = 0, GF_SKIP = 0;",
        "static int GUESS_FILTER = 0;",
        "static int PREFILTER = 1, FILTER_PATH = 1;",
        "static uint64_t GP_TRY = 0, GP_SKIP = 0, CORE_COORDS = 0;",
        "static inline uint64_t neutral_limit(uint32_t nm) {",
        "    uint64_t all = 1ull << __builtin_popcount(nm);",
        "    return (NEUTRAL_CAP && NEUTRAL_CAP < all) ? NEUTRAL_CAP : all;",
        "}",
        "static int tick_stop(void);",
        "static void on_instance(void);",
        "static void on_candidate(int v, const uint32_t *q, const uint32_t *f, const uint32_t *g);",
        "static void alias_expand(int v, const uint32_t *q, const uint32_t *f, const uint32_t *g);",
        "static uint32_t *TX[NVAR], *GOFF[NVAR];",
    ]
    L += _spec_code(plan)
    fill = []
    for r in sorted(d_.bindings):
        kind, val = resolve(d_.bindings, r)
        fill.append(f"    R({r}) = {f'0x{val:08x}u' if kind == 'const' else _R(val)};")
    L += ["static inline void fill_bound(void) {", *fill, "}"]
    # ---- outer atoms
    atoms: list[int] = []
    for v in plan.variants:
        for f in v.model.forms:
            for a in f.atoms:
                if a not in atoms:
                    atoms.append(a)
    st, ex = CEmitter(ctx, _R, _no_param, prefix="o").emit(leaves) if leaves else ([], [])
    L += [f"#define NOA {max(1, len(leaves))}", f"#define NATOM {max(1, len(atoms))}",
          "static uint32_t OA[NOA]; static uint64_t A[NATOM]; static uint32_t GM[NGUESS_A], GC[NGUESS_A];",
          "static inline void compute_atoms(void) {", *_ind(st, 1),
          *[f"    OA[{i}] = {e};" for i, e in enumerate(ex)],
          *[f"    A[{i}] = qrt_modn({outer_value(a)});" for i, a in enumerate(atoms)],
          *[f"    GM[{k}] = {outer_value(int(c.mask))}; GC[{k}] = {outer_value(int(c.const))};"  # type: ignore[arg-type]
            for k, c in enumerate(plan.guesses)],
          "}"]
    L += ["static inline void ideal_const(int v, uint64_t *c) {", "    switch (v) {"]
    for vi, v in enumerate(plan.variants):
        L.append(f"    case {vi}:")
        for i, f in enumerate(v.model.forms):
            expr = f"0x{f.const:08x}ull"
            for a, coef in f.atoms.items():
                expr = f"qrt_addn({expr}, qrt_muln(0x{coef:08x}ull, A[{atoms.index(a)}]))"
            L.append(f"        c[{i}] = {expr};")
        L.append("        break;")
    L += ["    }", "}"]

    def mat(rows: list[list[int]]) -> str:
        return "{" + ", ".join("{" + _hexlist(r) + "}" for r in rows) + "}"
    ucols = max(1, nguess)
    L += [f"static const uint64_t LAM[NVAR][DCORE][DCORE] = {{{', '.join(mat(v.model.lam) for v in plan.variants)}}};",
          f"static const uint64_t UMAT[NVAR][DCORE][{ucols}] = {{"
          + ", ".join("{" + ", ".join("{" + (_hexlist(row) if row else "0") + "}" for row in v.model.u) + "}"
                      for v in plan.variants) + "};",
          (f"static const uint64_t LINV[NVAR][DCORE][DCORE] = "
           f"{{{', '.join(mat(v.solver.inverse) for v in plan.variants)}}};"),
          f"static const uint64_t NPRIME[NVAR] = {{{_hexlist([v.solver.reduced for v in plan.variants])}}};"]
    nj = []
    for v in plan.variants:
        k = 1
        for p in v.solver.singular:
            k *= p ** dcore
        nj.append(k)
    L.append(f"static const uint32_t NJ[NVAR] = {{{', '.join(map(str, nj))}}};")
    L.append(f"static const char *SING_TXT[NVAR] = "
             f"{{{', '.join(_cstr(','.join(map(str, v.solver.singular))) for v in plan.variants)}}};")
    # class tables of all variants and singular primes
    ct_sol: list[int] = []
    ct_off: list[int] = []
    ct_cnt: list[int] = []
    ct_bases: list[list[int]] = []
    for v in plan.variants:
        s = v.solver
        bases = []
        for p in s.singular:
            bases.append(len(ct_off))
            for idx in range(p ** dcore):
                rhs = tuple((idx // p ** j) % p for j in range(dcore))
                sols = s.class_tables[p][rhs]
                ct_off.append(len(ct_sol) // dcore)
                ct_cnt.append(len(sols))
                for sol in sols:
                    ct_sol.extend(sol)
        ct_bases.append(bases)
    L += [f"static const uint32_t CT_OFF[{max(1, len(ct_off))}] = {{{', '.join(map(str, ct_off)) or '0'}}};",
          f"static const uint32_t CT_CNT[{max(1, len(ct_cnt))}] = {{{', '.join(map(str, ct_cnt)) or '0'}}};",
          f"static const uint16_t CT_SOL[{max(1, len(ct_sol))}] = {{{', '.join(map(str, ct_sol)) or '0'}}};"]
    # ---- candidate-stage functions
    for vi, v in enumerate(plan.variants):
        st, ex = CEmitter(ctx, reg_core, param_f, prefix="r", leaf=leaf).emit(list(v.treated))
        L += [f"static inline void treated_{vi}(const uint32_t *q, const uint32_t *f, uint32_t *out) {{",
              "    (void)q; (void)f;", *_ind(st, 1), *[f"    out[{i}] = {e};" for i, e in enumerate(ex)], "}"]
        rr = fatal_roots[vi]
        st, ex = CEmitter(ctx, reg_core, param_f, prefix="k", leaf=leaf).emit(rr) if rr else ([], [])
        checks = [f"({ex[j]} == {ex[j + 1]})" for j in range(0, len(ex), 2)]
        L += [f"static inline int fatal_ok_{vi}(const uint32_t *q) {{", "    (void)q;", *_ind(st, 1),
              f"    return {' && '.join(checks) if checks else '1'};", "}"]
    for k, rr in enumerate(guess_roots):
        st, ex = CEmitter(ctx, reg_core, param_f, prefix="g", leaf=leaf).emit(rr)
        L += [f"static inline void guess_eval_{k}(const uint32_t *q, uint32_t *act, uint32_t *node) {{",
              *_ind(st, 1), f"    *act = {ex[0]}; *node = {ex[1]};", "}"]
    prechecks: dict[int, tuple[int, ...]] = {}
    coordinate_order: list[int] = []
    for guess_index, coupling in sorted(enumerate(plan.guesses),
                                        key=lambda pair: len(ctx.regs(int(pair[1].active)) & coreset)):
        dependencies = tuple(sorted(qidx[register] for register in ctx.regs(int(coupling.active)) & coreset))
        if len(dependencies) >= dcore:
            continue
        prechecks[guess_index] = dependencies
        coordinate_order.extend(index for index in dependencies if index not in coordinate_order)
        statements, expressions = CEmitter(ctx, reg_core, param_f, prefix="gp", leaf=leaf).emit(
            [int(coupling.active)])
        L += [f"static inline int guess_precheck_{guess_index}(const uint32_t *q, const uint32_t *g) {{",
              *_ind(statements, 1), f"    return ({expressions[0]} & GM[{guess_index}]) == g[{guess_index}];", "}"]
    coordinate_order.extend(index for index in range(dcore) if index not in coordinate_order)
    st, ex = CEmitter(ctx, reg_core, param_f, prefix="c", leaf=leaf).emit(chain_roots) if chain_roots else ([], [])
    post: list[str] = []
    for step in plan.post:  # post-core total pivots, in solve order, from the full register state
        assert step.pivot is not None and step.pivot.inverse is not None
        pst, pex = CEmitter(ctx, _R, _no_param, prefix=f"p{step.var}_").emit([step.pivot.inverse])
        post += ["    {", *_ind(pst, 2), f"        R({step.var}) = {pex[0]};", "    }"]
    L += ["static inline void set_chain(const uint32_t *q) {", *_ind(st, 1),
          *[f"    R({var}) = {ex[i]};" for i, (_, var, _) in enumerate(core.chain)],
          *[f"    R({qv}) = q[{i}];" for i, qv in enumerate(core.core)], *post, "}"]
    L += ["static inline void treated(int v, const uint32_t *q, const uint32_t *f, uint32_t *out) {",
          "    switch (v) {", *[f"    case {i}: treated_{i}(q, f, out); break;" for i in range(nvar)], "    }", "}",
          "static inline int fatal_ok(int v, const uint32_t *q) {",
          "    switch (v) {", *[f"    case {i}: return fatal_ok_{i}(q);" for i in range(nvar)], "    }",
          "    return 0;", "}",
          "static inline void guess_eval(int k, const uint32_t *q, uint32_t *act, uint32_t *node) {",
          "    switch (k) {", *[f"    case {k}: guess_eval_{k}(q, act, node); return;" for k in range(nguess)],
          "    }", "    (void)q; *act = 0; *node = 0;", "}"]
    packet_lanes = (4 if guess_lanes == 4 and dcore == 1 and nguess and not prechecks else 1)
    if packet_lanes == 4:
        from .guess_vector import filter_source, packet_source
        L += filter_source(
            ctx, [int(coupling.active) for coupling in plan.guesses],
            lambda register: "vector_values" if register in coreset else f"guess_splat({_R(register)})",
            lambda parameter: f"guess_splat(parameters[{gidx[parameter]}])", leaf)
        L += packet_source()
    for vi, v in enumerate(plan.variants):
        L += _solve_fn(vi, v, dcore, ct_bases[vi], prechecks, coordinate_order,
                       guess_lanes=packet_lanes)
    L += ["static inline void solve(int v, const uint64_t *rhs0, const uint32_t *f, const uint32_t *g) {",
          "    switch (v) {", *[f"    case {i}: solve_{i}(rhs0, f, g); break;" for i in range(nvar)], "    }", "}",
          "static inline void table_entry(int v, const uint64_t *mnu, uint32_t *x, uint32_t *J) {",
          "    switch (v) {", *[f"    case {i}: table_entry_{i}(mnu, x, J); break;" for i in range(nvar)],
          "    }", "}"]
    L += walk
    lv_txt = " ".join(f"{x['kind']}:{'f' if x['kind'] == 'guess_filter' else 'Q'}{x['var']}" for x in levels)
    L.append(f"static const char *LEVELS_TXT = {_cstr(lv_txt)};")
    L.append((RUNTIME_DIR / "qmain.inc").read_text())
    return "\n".join(L) + "\n"
