"""Independent reference implementation of prefix-reduced MD5 compression.

This module intentionally imports no project MD5 or SAT code.  Its output is
the four working registers after ``steps`` operations, before feed-forward.
The returned 16 bytes are ``struct.pack("<4I", A, B, C, D)``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Sequence

MASK32 = 0xFFFFFFFF
STANDARD_MD5_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)

_SHIFTS = (
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
)

_CONSTANTS = (
    0xD76AA478, 0xE8C7B756, 0x242070DB, 0xC1BDCEEE,
    0xF57C0FAF, 0x4787C62A, 0xA8304613, 0xFD469501,
    0x698098D8, 0x8B44F7AF, 0xFFFF5BB1, 0x895CD7BE,
    0x6B901122, 0xFD987193, 0xA679438E, 0x49B40821,
    0xF61E2562, 0xC040B340, 0x265E5A51, 0xE9B6C7AA,
    0xD62F105D, 0x02441453, 0xD8A1E681, 0xE7D3FBC8,
    0x21E1CDE6, 0xC33707D6, 0xF4D50D87, 0x455A14ED,
    0xA9E3E905, 0xFCEFA3F8, 0x676F02D9, 0x8D2A4C8A,
    0xFFFA3942, 0x8771F681, 0x6D9D6122, 0xFDE5380C,
    0xA4BEEA44, 0x4BDECFA9, 0xF6BB4B60, 0xBEBFBC70,
    0x289B7EC6, 0xEAA127FA, 0xD4EF3085, 0x04881D05,
    0xD9D4D039, 0xE6DB99E5, 0x1FA27CF8, 0xC4AC5665,
    0xF4292244, 0x432AFF97, 0xAB9423A7, 0xFC93A039,
    0x655B59C3, 0x8F0CCC92, 0xFFEFF47D, 0x85845DD1,
    0x6FA87E4F, 0xFE2CE6E0, 0xA3014314, 0x4E0811A1,
    0xF7537E82, 0xBD3AF235, 0x2AD7D2BB, 0xEB86D391,
)


def _rotate_left(value: int, amount: int) -> int:
    value &= MASK32
    return ((value << amount) | (value >> (32 - amount))) & MASK32


def reduced_md5_compress(
    block_64_bytes: bytes,
    steps: int,
    iv: Sequence[int] = STANDARD_MD5_IV,
) -> bytes:
    """Return ``A || B || C || D`` as four little-endian 32-bit words.

    This is one raw MD5 compression block with no padding and no feed-forward.
    Exactly the first ``steps`` operations are evaluated.
    """
    if len(block_64_bytes) != 64:
        raise ValueError(f"block must contain exactly 64 bytes, got {len(block_64_bytes)}")
    if not 0 <= steps <= 64:
        raise ValueError(f"steps must be in 0..64, got {steps}")
    if len(iv) != 4 or any(not 0 <= word <= MASK32 for word in iv):
        raise ValueError("iv must contain four unsigned 32-bit words")

    message_words = struct.unpack("<16I", block_64_bytes)
    a, b, c, d = iv

    for index in range(steps):
        if index < 16:
            nonlinear = (b & c) | ((~b) & d)
            word_index = index
        elif index < 32:
            nonlinear = (d & b) | ((~d) & c)
            word_index = (5 * index + 1) % 16
        elif index < 48:
            nonlinear = b ^ c ^ d
            word_index = (3 * index + 5) % 16
        else:
            nonlinear = c ^ (b | (~d))
            word_index = (7 * index) % 16

        rotated = _rotate_left(
            a + (nonlinear & MASK32) + _CONSTANTS[index] + message_words[word_index],
            _SHIFTS[index],
        )
        a, b, c, d = d, (b + rotated) & MASK32, b, c

    return struct.pack("<4I", a, b, c, d)


def state_words(state: bytes) -> tuple[int, int, int, int]:
    if len(state) != 16:
        raise ValueError(f"state must contain exactly 16 bytes, got {len(state)}")
    return struct.unpack("<4I", state)


def _one_block_digest(message: bytes) -> bytes:
    """Compute full MD5 for a message that pads to exactly one block."""
    if len(message) > 55:
        raise ValueError("self-test helper accepts at most 55 message bytes")
    padding = b"\x80" + b"\x00" * (55 - len(message))
    block = message + padding + struct.pack("<Q", len(message) * 8)
    working = state_words(reduced_md5_compress(block, 64, STANDARD_MD5_IV))
    chaining = tuple((word + initial) & MASK32 for word, initial in zip(working, STANDARD_MD5_IV))
    return struct.pack("<4I", *chaining)


def self_test() -> dict[str, object]:
    messages = (b"", b"a", b"abc", b"message digest", b"abcdefghijklmnopqrstuvwxyz")
    cases = []
    for message in messages:
        reference = _one_block_digest(message).hex()
        hashlib_digest = hashlib.md5(message, usedforsecurity=False).hexdigest()
        cases.append(
            {
                "message_hex": message.hex(),
                "reference": reference,
                "hashlib": hashlib_digest,
                "match": reference == hashlib_digest,
            }
        )
    step_zero = reduced_md5_compress(bytes(64), 0).hex() == struct.pack(
        "<4I", *STANDARD_MD5_IV
    ).hex()
    return {"all_match": step_zero and all(case["match"] for case in cases),
            "step_zero_iv_match": step_zero, "full_md5_cases": cases}


def _parse_hex(value: str, expected_bytes: int, label: str) -> bytes:
    try:
        parsed = bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError(f"{label} is not valid hexadecimal") from exc
    if len(parsed) != expected_bytes:
        raise ValueError(f"{label} must encode {expected_bytes} bytes, got {len(parsed)}")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--block-file", type=Path)
    source.add_argument("--block-hex")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--target-state-le-hex")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        result = self_test()
        print(json.dumps(result, sort_keys=True))
        return 0 if result["all_match"] else 1

    if args.steps is None or (args.block_file is None and args.block_hex is None):
        parser.error("verification requires --steps and one block source")
    block = args.block_file.read_bytes() if args.block_file else _parse_hex(
        args.block_hex, 64, "block"
    )
    state = reduced_md5_compress(block, args.steps)
    words = state_words(state)
    output: dict[str, object] = {
        "steps": args.steps,
        "state_le_hex": state.hex(),
        "state_words_hex": [f"0x{word:08x}" for word in words],
    }
    exit_code = 0
    if args.target_state_le_hex is not None:
        target = _parse_hex(args.target_state_le_hex, 16, "target state")
        output["target_state_le_hex"] = target.hex()
        output["match"] = state == target
        exit_code = 0 if state == target else 1
    print(json.dumps(output, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
