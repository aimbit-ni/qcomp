"""Reports and claims: language check of texts and a claim block that refuses missing fields.

Phrasings that declare a limit of the task instead of a limit of the chosen method are flagged, as are "rounds"
for steps and any wording that calls step-reduced MD4/MD5 the full hash function. The check is a diagnostic tool
for the author; it does not rewrite text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, fields

BANNED = [
    (r"\bimpossible\b", "state the limit of approach A up to budget B; name the next approach"),
    (r"\bnot\s+solvable\b|\bunsolvable\b", "open up to budget B"),
    (r"\bfails?\b|\bfailed\b", "reached value V up to budget B; D remains open"),
    (r"\bno\s+structure\b", "approach A finds none up to B; assumption X; next approach Y"),
    (r"\bat\s+least\s+2\^", "cost estimate applies to approach A, not to the task itself"),
    (r"\bnot\s+transferable\b", "not reached via this path up to X; next approach Y"),
    (r"\bdoes\s+not\s+help\b|\buseless\b", "no gain measurable up to budget B"),
    (r"\bsaturates?\b|\bexhausted\b", "does not improve further up to X; Y, Z remain untested"),
    (r"\brounds?\b", "steps (step-reduced variants count steps, not rounds)"),
    (r"\bfull\s+MD[45]\b", "never call step-reduced MD4/MD5 full MD4/MD5"),
    (r"\bUNSAT\b", "open up to budget B (no negative claim without a stated budget)"),
]


def language_check(text: str) -> list[dict]:
    """All banned phrasings with line number and the suggested replacement pattern."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for pat, hint in BANNED:
            for m in re.finditer(pat, line, flags=re.IGNORECASE):
                out.append({"line": i, "match": m.group(0), "hint": hint, "text": line.strip()[:160]})
    return out


@dataclass(frozen=True)
class Claim:
    hash: str  # e.g. "MD5 compression function, step-reduced"
    steps: str  # e.g. "29 (steps 0..28)"
    iv: str  # e.g. "standard IV"
    block: str  # "raw 64-byte block, no padding" or "padded ..."
    state: str  # "state before feed-forward" / "after feed-forward"
    kind: str  # "preimage (any block M with C_n(M) = T)"
    free_bits: str  # e.g. "512"
    target_provenance: str  # e.g. "E138 n28-t00, Random(20260830)"
    seed: str
    method: str
    budget: str  # e.g. "1 core, <= 60 s per target"
    evidence: str  # file path(s) with the fresh reference verification

    def text(self) -> str:
        missing = [f.name for f in fields(self) if not str(getattr(self, f.name)).strip()]
        if missing:
            raise ValueError(f"claim refused, missing fields: {missing}")
        body = "\n".join(f"- {f.name}: {getattr(self, f.name)}" for f in fields(self))
        hits = language_check(body)
        if hits:
            raise ValueError(f"claim refused, banned phrasing: {hits}")
        return "**Claim (step-reduced, measured):**\n" + body + "\n"
