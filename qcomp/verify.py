"""Verification of solver hits in fresh reference processes (qcomp).

The solver's own checks are not evidence. Every block is checked by a fresh Python process that runs only the
independent reference (qcomp/reference/reduced_md5_reference.py or reduced_md4_reference.py); the reference's
self-test runs first. A verification counts only if the process exits with 0, prints parseable JSON, reports
match == true, echoes the requested step count and target, and its computed state equals the target. Anything else
is a failure (never a silent skip).

Usage: python3 -m qcomp.verify <run.jsonl> [--limit K] [--out verify.jsonl] [--steps N --target HEX --spec md5]
Steps, target and spec default to the run's header line.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

from .spec import get_spec

TIMEOUT = 60


def _utc() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def reference_self_test(spec_name: str, reference: Path | None = None) -> dict:
    ref = reference or get_spec(spec_name).reference_path()
    res = subprocess.run([sys.executable, str(ref), "--self-test"], capture_output=True, text=True,
                         timeout=TIMEOUT, check=False)
    rec = {"type": "self_test", "reference": str(ref), "exit": res.returncode, "utc": _utc()}
    try:
        out = json.loads(res.stdout)
        ok = res.returncode == 0 and out.get("all_match") is True
    except json.JSONDecodeError:
        ok = False
    rec["ok"] = ok
    return rec


def verify_block(spec_name: str, steps: int, target_hex: str, block_hex: str, reference: Path | None = None) -> dict:
    """One fresh reference process for one block. ``reference`` replaces the project reference (tests only)."""
    ref = reference or get_spec(spec_name).reference_path()
    cmd = [sys.executable, str(ref), "--block-hex", block_hex, "--steps", str(steps),
           "--target-state-le-hex", target_hex]
    rec: dict = {"type": "verify", "spec": spec_name, "steps": steps, "target": target_hex, "block": block_hex,
                 "reference": str(ref), "utc": _utc()}
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        rec.update(ok=False, reason="timeout")
        return rec
    rec["exit"] = res.returncode
    try:
        out = json.loads(res.stdout)
    except json.JSONDecodeError:
        rec.update(ok=False, reason="unparseable output")
        return rec
    checks = {
        "exit0": res.returncode == 0,
        "match": out.get("match") is True,
        "steps": out.get("steps") == steps,
        "target_echo": out.get("target_state_le_hex") == target_hex,
        "state_eq_target": out.get("state_le_hex") == target_hex,
    }
    rec["reference_output"] = out
    rec["checks"] = checks
    rec["ok"] = all(checks.values())
    if not rec["ok"]:
        rec["reason"] = ",".join(k for k, v in checks.items() if not v)
    return rec


def verify_run(run_path: Path, limit: int | None = None, steps: int | None = None, target: str | None = None,
               spec_name: str | None = None) -> list[dict]:
    lines = [json.loads(x) for x in run_path.read_text().splitlines() if x.strip()]
    header = next((x for x in lines if x.get("type") == "header"), {})
    steps = steps if steps is not None else int(header["steps"])
    target = target or str(header["target"])
    spec_name = spec_name or str(header["spec"])
    out = [reference_self_test(spec_name)]
    if not out[0]["ok"]:
        return out
    hits = [x for x in lines if x.get("type") == "hit"]
    if limit is not None:
        hits = hits[:limit]
    for h in hits:
        rec = verify_block(spec_name, steps, target, h["block"])
        rec["hit_n"] = h.get("n")
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--target")
    ap.add_argument("--spec")
    a = ap.parse_args(argv)
    recs = verify_run(a.run, a.limit, a.steps, a.target, a.spec)
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in recs)
    if a.out:
        if a.out.exists():
            print(f"{a.out} exists; not overwritten", file=sys.stderr)
            return 2
        a.out.write_text(text)
    n_ok = sum(1 for r in recs if r["type"] == "verify" and r["ok"])
    n = sum(1 for r in recs if r["type"] == "verify")
    print(json.dumps({"self_test_ok": recs[0]["ok"], "verified": n_ok, "checked": n}))
    return 0 if recs[0]["ok"] and n_ok == n and n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
