"""Exact four-word projections before unchanged scalar candidate acceptance."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from .ir import Ctx


def filter_source(ctx: Ctx, roots: Sequence[int], register: Callable[[int], str],
                  parameter: Callable[[str], str], leaf: Callable[[int], str | None]) -> list[str]:
    from .codegen_c import CEmitter

    if not 1 <= ctx.w <= 32:
        raise ValueError("four-lane projection requires word width in 1..32")

    def vector_leaf(root: int) -> str | None:
        if ctx.is_const(root):
            return f"guess_splat({ctx.cval(root)}u)"
        value = leaf(root)
        return f"guess_splat({value})" if value is not None else None

    statements, expressions = CEmitter(
        ctx, register, parameter, prefix="vg", leaf=vector_leaf, word_type="guess_vector",
        rotate_function="guess_rotate", word_mask=ctx.mask if ctx.w < 32 else None).emit(list(roots))
    lines = [
        "#if defined(__SSE2__)", "#include <xmmintrin.h>", "#endif",
        "typedef uint32_t guess_vector __attribute__((vector_size(16)));",
        "static inline guess_vector guess_splat(uint32_t value) {",
        "    return (guess_vector){value,value,value,value};", "}",
        "static inline guess_vector guess_rotate(guess_vector value, unsigned amount) {",
        f"    amount %= {ctx.w}u;",
        f"    return amount ? ((value << amount) | (value >> ({ctx.w}u-amount))) & {ctx.mask}u",
        f"                  : value & {ctx.mask}u;", "}",
        "static inline unsigned vector_guess_filter(const uint32_t *words, unsigned count,",
        "                                          const uint32_t *parameters, const uint32_t *guesses) {",
        "    guess_vector vector_values = {words[0], count>1 ? words[1] : words[0],",
        "                                  count>2 ? words[2] : words[0], count>3 ? words[3] : words[0]};",
    ]
    for statement in statements:
        lines.append("    " + statement)
    lines.append("    guess_vector rejected = guess_splat(0);")
    for index, expression in enumerate(expressions):
        lines.append(f"    rejected |= ({expression} & guess_splat(GM[{index}])) ^ guess_splat(guesses[{index}]);")
    lines += [
        "#if defined(__SSE2__)",
        "    return (unsigned)_mm_movemask_ps((__m128)(rejected == guess_splat(0)));",
        "#else",
        "    return (rejected[0]==0u) | ((rejected[1]==0u)<<1) |",
        "           ((rejected[2]==0u)<<2) | ((rejected[3]==0u)<<3);",
        "#endif", "}",
    ]
    return lines


def packet_source() -> list[str]:
    return [
        "static inline void vector_guess_packet(int variant, const uint32_t *words, unsigned count,",
        "                                       const uint32_t *parameters, const uint32_t *guesses) {",
        "    unsigned accepted = vector_guess_filter(words,count,parameters,guesses);",
        "    for (unsigned lane=0; lane<count; lane++) {",
        "        uint32_t candidate[1] = {words[lane]};",
        "        CANDS++; CORE_COORDS++;",
        "        if (!candidate[0]) alias_expand(variant,candidate,parameters,guesses);",
        "        else if ((accepted>>lane)&1u) on_candidate(variant,candidate,parameters,guesses);",
        "    }", "}",
    ]
