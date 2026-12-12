"""Strict design files for qcomp: register bindings plus provenance.

A design binds unknown registers Q_0..Q_{N-5} to patterns:
  Z  : Q_r = 0            O  : Q_r = 0xFFFFFFFF
  TB : Q_r = Q_{r-1}      TF : Q_r = Q_{r+1}
Everything else is rejected with an error (no silent skipping): unknown tokens, registers outside the unknown
range (IV Q_{-4..-1} and target Q_{N-4..N-1} cannot be bound in v0), duplicates, binding cycles (Q_r=TF next to
Q_{r+1}=TB, the endless-recursion bug of older annealers), XE and any other pattern name.

Design files are TOML:

    [design]
    name = "n31_zero_s8"
    spec = "md5"
    steps = 31
    bindings = "Q1=TB Q12=O ..."

    [provenance]             # required: where the binding string comes from
    source = "designs/sources.txt"   # relative to repo root (or "inline")
    line = 1
    sha256 = "<sha256 of the source file>"

    [forced]                 # optional, v0: fixed choices of the hand solvers
    free = ["Q0", "Q18", "Q26"]
    core = [["Q9", "Q10"]]
"""
from __future__ import annotations

import hashlib
import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .spec import HashSpec, get_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("Z", "O", "TB", "TF")
_TOKEN = re.compile(r"^Q(-?\d+)=([A-Z]+)$")


class DesignError(ValueError):
    """Invalid design; the message names the offending token."""


@dataclass(frozen=True)
class Binding:
    reg: int
    kind: str  # one of PATTERNS


@dataclass
class Design:
    name: str
    spec: HashSpec
    steps: int
    bindings: dict[int, str]
    provenance: dict[str, object]
    forced_free: tuple[int, ...] = ()
    forced_cores: tuple[tuple[int, ...], ...] = ()
    forced_residuals: tuple[tuple[str, ...], ...] = ()
    notes: list[str] = field(default_factory=list)

    def canonical_bindings(self) -> str:
        return " ".join(f"Q{r}={self.bindings[r]}" for r in sorted(self.bindings))

    def canonical_text(self) -> str:
        parts = [f"spec={self.spec.name}", f"steps={self.steps}", f"bindings={self.canonical_bindings()}"]
        if self.forced_free:
            parts.append("free=" + ",".join(f"Q{r}" for r in self.forced_free))
        if self.forced_cores:
            parts.append("core=" + ";".join(",".join(f"Q{r}" for r in c) for c in self.forced_cores))
        if self.forced_residuals:
            parts.append("residuals=" + ";".join(",".join(c) for c in self.forced_residuals))
        return "|".join(parts)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_text().encode()).hexdigest()

    def unknown_range(self) -> range:
        return range(self.steps - 4)


def parse_bindings(text: str, steps: int) -> dict[int, str]:
    """Parse a binding string strictly; raises DesignError on any problem."""
    if steps < 16:
        raise DesignError(f"steps={steps}: designs need at least 16 steps (no C_t equations otherwise)")
    out: dict[int, str] = {}
    for tok in text.split():
        m = _TOKEN.match(tok)
        if not m:
            raise DesignError(f"unknown token {tok!r} (expected Q<r>=<{'|'.join(PATTERNS)}>)")
        r, kind = int(m.group(1)), m.group(2)
        if kind not in PATTERNS:
            raise DesignError(f"{tok!r}: pattern {kind!r} not supported (allowed {', '.join(PATTERNS)})")
        if not 0 <= r <= steps - 5:
            raise DesignError(f"{tok!r}: only unknown registers Q0..Q{steps - 5} can be bound "
                              f"(IV Q-4..Q-1 and target Q{steps - 4}..Q{steps - 1} are fixed)")
        if r in out:
            raise DesignError(f"{tok!r}: register Q{r} bound twice")
        out[r] = kind
    for r, kind in out.items():
        if kind == "TF" and out.get(r + 1) == "TB":
            raise DesignError(f"binding cycle Q{r}=TF with Q{r + 1}=TB")
    return out


def resolve(bindings: dict[int, str], r: int) -> tuple[str, int]:
    """Follow TB/TF chains: ('reg', r0) for an unbound register or a fixed register (IV/target), or
    ('const', value) for Z/O. Chains are acyclic by construction of parse_bindings."""
    seen = set()
    while r in bindings:
        if r in seen:
            raise DesignError(f"binding cycle through Q{r}")
        seen.add(r)
        kind = bindings[r]
        if kind == "Z":
            return ("const", 0)
        if kind == "O":
            return ("const", 0xFFFFFFFF)
        r = r - 1 if kind == "TB" else r + 1
    return ("reg", r)


def _parse_reglist(items: object, what: str) -> tuple[int, ...]:
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise DesignError(f"[forced].{what} must be a list of register names like 'Q7'")
    regs = []
    for x in items:
        m = re.match(r"^Q(-?\d+)$", x)
        if not m:
            raise DesignError(f"[forced].{what}: bad register {x!r}")
        regs.append(int(m.group(1)))
    return tuple(regs)


def load_design(path: str | Path) -> Design:
    path = Path(path)
    data = tomllib.loads(path.read_text())
    allowed_top = {"design", "provenance", "forced", "notes"}
    extra = set(data) - allowed_top
    if extra:
        raise DesignError(f"{path.name}: unknown sections {sorted(extra)}")
    d = data.get("design")
    if not isinstance(d, dict):
        raise DesignError(f"{path.name}: missing [design]")
    for key in ("name", "spec", "steps", "bindings"):
        if key not in d:
            raise DesignError(f"{path.name}: [design].{key} missing")
    extra = set(d) - {"name", "spec", "steps", "bindings"}
    if extra:
        raise DesignError(f"{path.name}: unknown keys in [design]: {sorted(extra)}")
    spec = get_spec(str(d["spec"]))
    steps = int(d["steps"])
    spec.check_steps(steps)
    bindings = parse_bindings(str(d["bindings"]), steps)
    prov = data.get("provenance")
    if not isinstance(prov, dict) or not {"source", "sha256"} <= set(prov):
        raise DesignError(f"{path.name}: [provenance] with source and sha256 is required")
    forced = data.get("forced", {})
    extra = set(forced) - {"free", "core", "residuals"}
    if extra:
        raise DesignError(f"{path.name}: unknown keys in [forced]: {sorted(extra)}")
    free = _parse_reglist(forced.get("free", []), "free")
    cores_raw = forced.get("core", [])
    if not isinstance(cores_raw, list):
        raise DesignError("[forced].core must be a list of register lists")
    cores = tuple(_parse_reglist(c, "core") for c in cores_raw)
    res_raw = forced.get("residuals", [])
    if not isinstance(res_raw, list) or not all(isinstance(c, list) for c in res_raw):
        raise DesignError("[forced].residuals must be a list of equation-name lists")
    residuals = tuple(tuple(str(x) for x in c) for c in res_raw)
    for c in residuals:
        for x in c:
            if not re.match(r"^C\d+$", x) or not 16 <= int(x[1:]) < steps:
                raise DesignError(f"[forced].residuals: bad equation name {x!r}")
    if residuals and len(residuals) != len(cores):
        raise DesignError("[forced].residuals needs one list per core")
    for c, r in zip(cores, residuals):
        if len(c) != len(r):
            raise DesignError(f"[forced]: core {c} and residuals {r} differ in size")
    for r in list(free) + [x for c in cores for x in c]:
        if not 0 <= r <= steps - 5:
            raise DesignError(f"[forced]: Q{r} is not an unknown register")
        if r in bindings:
            raise DesignError(f"[forced]: Q{r} is bound ({bindings[r]}) and cannot be free/core")
    notes = data.get("notes", {})
    return Design(name=str(d["name"]), spec=spec, steps=steps, bindings=bindings, provenance=dict(prov),
                  forced_free=free, forced_cores=cores, forced_residuals=residuals,
                  notes=[f"{k}: {v}" for k, v in notes.items()] if isinstance(notes, dict) else [])


def _resolve_provenance_root(root: Path | None) -> Path:
    if root is not None:
        return root
    env = os.environ.get("QCOMP_ROOT", "").strip()
    return Path(env) if env else REPO_ROOT


def check_provenance(design: Design, root: Path | None = None) -> None:
    """The provenance source must exist, have the recorded sha256 and contain the binding string."""
    source_spec = str(design.provenance["source"])
    if source_spec == "inline":
        digest = hashlib.sha256(design.canonical_bindings().encode()).hexdigest()
        if digest != design.provenance["sha256"]:
            raise DesignError(f"inline provenance sha256 mismatch: {digest}")
        return
    base = _resolve_provenance_root(root)
    src = Path(source_spec) if Path(source_spec).is_absolute() else base / source_spec
    if not src.is_file():
        raise DesignError(f"provenance source missing: {src}")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if digest != design.provenance["sha256"]:
        raise DesignError(f"provenance sha256 mismatch for {src}: {digest}")
    wanted = set(design.canonical_bindings().split())
    if not wanted:  # a design without bindings: the source (e.g. the design tool's evaluation) and its hash suffice
        return
    for line in src.read_text().splitlines():
        toks = set(re.findall(r"Q-?\d+=[A-Z]+", line))
        if toks and toks == wanted:
            return
    raise DesignError(f"binding string not found verbatim (as a token set) in {src}")
