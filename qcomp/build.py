"""Build a solver from a design file (qcomp v0.3): plan -> canonical plan.json -> solver.c -> C compiler.

The output directory must not exist yet (evidence is never overwritten). It receives plan.json, solver.c, a copy of
qrt.h (so the directory rebuilds on its own), the binary ``solver`` and build.json with all hashes and the exact
compiler command and version.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from .codegen_c import RUNTIME_DIR, generate
from .design import Design, check_provenance, load_design
from .plan import CODEGEN_VERSION, build_plan


def default_cc() -> str:
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        return env_cc
    for cand in ("cc", "gcc", "clang"):
        if shutil.which(cand):
            return cand
    return "cc"


def default_cflags() -> tuple[str, ...]:
    base = ("-O3", "-std=gnu11", "-Wall", "-Wextra", "-Wno-unused-function",
            "-Wno-unused-variable", "-Wno-unused-parameter")
    native = os.environ.get("QCOMP_NATIVE", "").strip()
    if native == "1" or (native != "0" and sys.platform != "darwin" and platform.machine() in ("x86_64", "AMD64")):
        return ("-O3", "-march=native", *base[1:])
    return base


CFLAGS = default_cflags()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _toml_str(x: object) -> str:
    return json.dumps(str(x))


def design_toml(design: Design) -> str:
    """The design with its explicit choices as a loadable design file (load_design reads it back)."""
    lines = ["[design]", f"name = {_toml_str(design.name)}", f"spec = {_toml_str(design.spec.name)}",
             f"steps = {design.steps}", f"bindings = {_toml_str(design.canonical_bindings())}", "", "[provenance]"]
    lines += [f"{k} = {v if isinstance(v, int) else _toml_str(v)}" for k, v in design.provenance.items()]
    lines += ["", "[forced]", "free = [" + ", ".join(_toml_str(f"Q{r}") for r in design.forced_free) + "]",
              "core = [" + ", ".join("[" + ", ".join(_toml_str(f"Q{r}") for r in c) + "]"
                                     for c in design.forced_cores) + "]",
              "residuals = [" + ", ".join("[" + ", ".join(_toml_str(r) for r in c) + "]"
                                          for c in design.forced_residuals) + "]"]
    if design.notes:
        lines += ["", "[notes]"] + [f"n{i} = {_toml_str(t)}" for i, t in enumerate(design.notes)]
    return "\n".join(lines) + "\n"


def build(design_path: str | Path, out_dir: str | Path, cc: str | None = None) -> dict:
    design = load_design(design_path)
    return build_design(design, out_dir, cc=cc, design_file=Path(design_path))


def build_design(design: Design, out_dir: str | Path, cc: str | None = None, design_file: Path | None = None,
                 *, guess_lanes: int = 1) -> dict:
    """Build from a Design object (explicit free words, core and residuals). The plan is always built in a fresh
    equation system, so the generated C text depends only on the design."""
    if type(guess_lanes) is not int or guess_lanes not in (1, 4):
        raise ValueError("guess_lanes must be 1 or 4")
    compiler = cc or default_cc()
    cflags = default_cflags()
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"{out} exists; builds go to new directories")
    check_provenance(design)
    plan = build_plan(design)
    out.mkdir(parents=True)
    (out / "design.toml").write_text(design_toml(design))
    (out / "plan.json").write_text(json.dumps(plan.to_json(), indent=1, sort_keys=True) + "\n")
    src = out / "solver.c"
    src.write_text(generate(plan, guess_lanes=guess_lanes))
    shutil.copyfile(RUNTIME_DIR / "qrt.h", out / "qrt.h")
    cmd = [compiler, *cflags, "-o", str(out / "solver"), str(src)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    (out / "compile.log").write_text(res.stdout + res.stderr)
    if res.returncode != 0:
        raise RuntimeError(f"compilation failed (see {out / 'compile.log'}):\n{res.stderr[:4000]}")
    ver = subprocess.run([compiler, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    info = {
        "codegen": CODEGEN_VERSION,
        "design_file": str(design_file) if design_file else None,
        "design_file_sha256": _sha(design_file) if design_file else None,
        "design": design.name,
        "design_sha256": design.sha256(),
        "plan_sha256": plan.sha256(),
        "solver_c_sha256": _sha(src),
        "qrt_h_sha256": _sha(out / "qrt.h"),
        "qmain_inc_sha256": _sha(RUNTIME_DIR / "qmain.inc"),
        "binary_sha256": _sha(out / "solver"),
        "compiler": ver,
        "compiler_sha256": _sha(Path(shutil.which(compiler) or compiler).resolve()),
        "machine": platform.machine(),
        "codegen_options": {"guess_lanes": guess_lanes},
        "guess_vector_mask_backend": "SSE2 when available, portable per-lane reduction otherwise",
        "command": " ".join([compiler, *cflags, "-o", "solver", "solver.c"]),
        "warnings": len([ln for ln in (res.stdout + res.stderr).splitlines() if "warning:" in ln]),
        "utc": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (out / "build.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    return info
