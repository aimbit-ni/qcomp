"""Independent reference implementation of prefix-reduced MD4 compression.

The implementation follows RFC 1320 and intentionally imports no SAT encoder
or other project hash implementation.  It processes one raw 64-byte block,
performs exactly ``steps`` operations, and returns the physical registers
``A || B || C || D`` before feed-forward as little-endian words.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Sequence

MASK32 = 0xFFFFFFFF
STANDARD_MD4_IV = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)

_WORD_INDICES = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
    0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
)
_SHIFTS = (
    3, 7, 11, 19, 3, 7, 11, 19, 3, 7, 11, 19, 3, 7, 11, 19,
    3, 5, 9, 13, 3, 5, 9, 13, 3, 5, 9, 13, 3, 5, 9, 13,
    3, 9, 11, 15, 3, 9, 11, 15, 3, 9, 11, 15, 3, 9, 11, 15,
)
_ROUND_CONSTANTS = (0x00000000, 0x5A827999, 0x6ED9EBA1)


def _rotate_left(value: int, amount: int) -> int:
    value &= MASK32
    return ((value << amount) | (value >> (32 - amount))) & MASK32


def _round_function(round_index: int, x: int, y: int, z: int) -> int:
    if round_index == 0:
        return (x & y) | ((~x) & z)
    if round_index == 1:
        return (x & y) | (x & z) | (y & z)
    return x ^ y ^ z


def reduced_md4_compress(
    block_64_bytes: bytes,
    steps: int,
    iv: Sequence[int] = STANDARD_MD4_IV,
) -> bytes:
    """Return physical ``A, B, C, D`` after the first ``steps`` operations.

    The input is one raw block: this function adds no padding and performs no
    feed-forward.  Partial-step states retain the RFC register names, rather
    than exposing an internally rotated tuple.
    """
    if len(block_64_bytes) != 64:
        raise ValueError(f"block must contain exactly 64 bytes, got {len(block_64_bytes)}")
    if not 0 <= steps <= 48:
        raise ValueError(f"steps must be in 0..48, got {steps}")
    if len(iv) != 4 or any(not 0 <= word <= MASK32 for word in iv):
        raise ValueError("iv must contain four unsigned 32-bit words")

    message_words = struct.unpack("<16I", block_64_bytes)
    a, b, c, d = (int(word) for word in iv)
    for step in range(steps):
        round_index = step // 16
        constant = _ROUND_CONSTANTS[round_index]
        word = message_words[_WORD_INDICES[step]]
        shift = _SHIFTS[step]
        position = step % 4
        if position == 0:
            a = _rotate_left(a + _round_function(round_index, b, c, d) + word + constant, shift)
        elif position == 1:
            d = _rotate_left(d + _round_function(round_index, a, b, c) + word + constant, shift)
        elif position == 2:
            c = _rotate_left(c + _round_function(round_index, d, a, b) + word + constant, shift)
        else:
            b = _rotate_left(b + _round_function(round_index, c, d, a) + word + constant, shift)
    return struct.pack("<4I", a, b, c, d)


def state_words(state: bytes) -> tuple[int, int, int, int]:
    if len(state) != 16:
        raise ValueError(f"state must contain exactly 16 bytes, got {len(state)}")
    return struct.unpack("<4I", state)


def _one_block_digest(message: bytes) -> bytes:
    if len(message) > 55:
        raise ValueError("self-test helper accepts at most 55 message bytes")
    block = message + b"\x80" + b"\x00" * (55 - len(message))
    block += struct.pack("<Q", len(message) * 8)
    working = state_words(reduced_md4_compress(block, 48))
    chaining = tuple(
        (word + initial) & MASK32
        for word, initial in zip(working, STANDARD_MD4_IV)
    )
    return struct.pack("<4I", *chaining)


def self_test() -> dict[str, object]:
    """Check five one-block messages from the RFC 1320 test suite."""
    vectors = (
        (b"", "31d6cfe0d16ae931b73c59d7e0c089c0"),
        (b"a", "bde52cb31de33e46245e05fbdbd6fb24"),
        (b"abc", "a448017aaf21d8525fc10ae87aa6729d"),
        (b"message digest", "d9130a8164549fe818874806e1c7014b"),
        (b"abcdefghijklmnopqrstuvwxyz", "d79e1c308aa5bbcdeea8ed63df412da9"),
    )
    cases = []
    for message, expected in vectors:
        actual = _one_block_digest(message).hex()
        cases.append(
            {
                "actual": actual,
                "expected": expected,
                "match": actual == expected,
                "message_hex": message.hex(),
            }
        )
    step_zero_match = reduced_md4_compress(bytes(64), 0) == struct.pack(
        "<4I", *STANDARD_MD4_IV
    )
    return {
        "all_match": step_zero_match and all(case["match"] for case in cases),
        "rfc1320_cases": cases,
        "step_zero_iv_match": step_zero_match,
    }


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
    state = reduced_md4_compress(block, args.steps)
    output: dict[str, object] = {
        "state_le_hex": state.hex(),
        "state_words_hex": [f"0x{word:08x}" for word in state_words(state)],
        "steps": args.steps,
    }
    exit_code = 0
    if args.target_state_le_hex is not None:
        target = _parse_hex(args.target_state_le_hex, 16, "target state")
        output["match"] = state == target
        output["target_state_le_hex"] = target.hex()
        exit_code = 0 if state == target else 1
    print(json.dumps(output, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
