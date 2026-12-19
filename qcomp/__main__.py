"""Command line of the qcomp solver compiler (v0).

    python3 -m qcomp plan      --design D.toml [--out plan.json]
    python3 -m qcomp gen       --design D.toml --out solver.c
    python3 -m qcomp build     --design D.toml --out DIR
    python3 -m qcomp calibrate --design D.toml --out DIR [--screen 8] [--seconds 2] [--tune 4]
    python3 -m qcomp run       --solver DIR/solver --target HEX --seconds S [--seed 1] [--out run.jsonl] [ARG=V ...]
    python3 -m qcomp verify    RUN.jsonl [--limit K] [--out verify.jsonl]
    python3 -m qcomp check-language FILE ...
    python3 -m qcomp synth analyze|gen|build SPEC.json [--out PATH]

A design file with explicit [forced] choices is compiled as given; ``calibrate`` ignores them and chooses free words,
core and residuals by tearing + measurement. Output directories and files are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .build import build
from .calibrate import calibrate
from .codegen_c import generate
from .design import load_design
from .plan import build_plan
from .report import language_check
from .synth import compile_c, describe_plan, emit_c_for_plan, synthesize_spec
from .verify import main as verify_main


def _new_file(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; not overwritten")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m qcomp", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("gen")
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("build")
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("calibrate")
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--screen", type=int, default=8)
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--tune", type=float, default=4.0)
    p = sub.add_parser("run")
    p.add_argument("--solver", required=True, type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--seconds", required=True, type=float)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("extra", nargs="*", help="further solver arguments key=value")
    p = sub.add_parser("verify")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("check-language")
    p.add_argument("files", nargs="+", type=Path)
    p = sub.add_parser("synth")
    p.add_argument("synth_cmd", choices=("analyze", "gen", "build"))
    p.add_argument("spec", type=Path)
    p.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        text = json.dumps(build_plan(load_design(a.design)).to_json(), indent=1, sort_keys=True) + "\n"
        if a.out:
            _new_file(a.out).write_text(text)
        else:
            sys.stdout.write(text)
        return 0
    if a.cmd == "gen":
        _new_file(a.out).write_text(generate(build_plan(load_design(a.design))))
        return 0
    if a.cmd == "build":
        print(json.dumps(build(a.design, a.out), indent=1, sort_keys=True))
        return 0
    if a.cmd == "calibrate":
        rec = calibrate(load_design(a.design), a.out, screen=a.screen, seconds=a.seconds, tune_seconds=a.tune)
        print(json.dumps({k: rec[k] for k in ("chosen_label", "chosen_dir", "choice_key", "run_args")}, indent=1))
        return 0
    if a.cmd == "run":
        cmd = [str(a.solver), f"target={a.target}", f"seed={a.seed}", f"seconds={a.seconds}", *a.extra]
        if a.out:
            with _new_file(a.out).open("w") as fh:
                return subprocess.run(cmd, stdout=fh, check=False).returncode
        return subprocess.run(cmd, check=False).returncode
    if a.cmd == "verify":
        return verify_main(a.rest)
    if a.cmd == "check-language":
        bad = 0
        for f in a.files:
            for hit in language_check(f.read_text()):
                bad += 1
                print(f"{f}:{hit['line']}: '{hit['match']}' -> {hit['hint']}")
        return 1 if bad else 0
    if a.cmd == "synth":
        plan = synthesize_spec(a.spec)
        if a.synth_cmd == "analyze":
            print(describe_plan(plan))
            return 0
        if a.out is None:
            raise SystemExit("--out is required for synth gen/build")
        if a.synth_cmd == "gen":
            _new_file(a.out).write_text(emit_c_for_plan(plan))
            return 0
        if a.synth_cmd == "build":
            c_path = _new_file(a.out.with_suffix(".c"))
            bin_path = _new_file(a.out)
            c_path.write_text(emit_c_for_plan(plan))
            compile_c(c_path, bin_path)
            print(describe_plan(plan))
            return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
