"""Independent fresh-process verification wrapper using bundled
`qcomp.reference.reduced_md4_reference`, including N-1, N+1, and 1-bit input
flip negative controls.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

QCOMP_ROOT = str(Path(__file__).resolve().parents[2])


def verify_md4_preimage(
    block_hex: str,
    steps: int,
    target_hex: str,
    convention: str = "physical_no_feedforward",
) -> tuple[bool, str]:
    """Run independent verification in a fresh Python process using `reduced_md4_reference`."""
    script = f"""
import struct, sys
sys.path.insert(0, {QCOMP_ROOT!r})
from qcomp.reference.reduced_md4_reference import (
    MASK32,
    STANDARD_MD4_IV,
    reduced_md4_compress,
    self_test,
    state_words,
)

st = self_test()
assert st["all_match"], st

def eval_md4(blk: bytes, s: int, conv: str) -> str:
    a, b, c, d = state_words(reduced_md4_compress(blk, s))
    if conv == "physical_no_feedforward":
        return struct.pack("<4I", a, b, c, d).hex()
    if conv == "rolling_with_feedforward":
        r = s % 4
        if r == 0:
            rot = (a, b, c, d)
        elif r == 1:
            rot = (d, a, b, c)
        elif r == 2:
            rot = (c, d, a, b)
        else:
            rot = (b, c, d, a)
        out = tuple((x + iv) & MASK32 for x, iv in zip(rot, STANDARD_MD4_IV))
        return struct.pack("<4I", *out).hex()
    raise ValueError(conv)

blk = bytes.fromhex({block_hex!r})
tgt = {target_hex!r}.lower()
conv = {convention!r}
steps = {steps}
got = eval_md4(blk, steps, conv)
if got != tgt:
    print(f"FAIL step={{steps}} got={{got}} expected={{tgt}}")
    sys.exit(1)
if steps > 0 and eval_md4(blk, steps - 1, conv) == tgt:
    print("FAIL N-1 negative control")
    sys.exit(1)
if steps < 48 and eval_md4(blk, steps + 1, conv) == tgt:
    print("FAIL N+1 negative control")
    sys.exit(1)
flipped = bytes([blk[0] ^ 1]) + blk[1:]
if eval_md4(flipped, steps, conv) == tgt:
    print("FAIL 1-bit flip negative control")
    sys.exit(1)
print("OK PASS (N-1, N+1, 1-bit flip)")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, out
