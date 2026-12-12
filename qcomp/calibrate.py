"""Calibration (qcomp M5): the choice among tearing candidates is made by measurement, not by the heuristic.

Candidates are pre-ranked by the noise-concentration proxy (tearing.noise_overlap, higher first) and then by
heuristic_score; the best ``screen`` candidates are built (fresh plan, own directory) and run for ``seconds`` on each
calibration target. Choice rule (measured quantities only):

    abs_rate = absorbed solutions per CPU second (exact solutions of the treated system that passed the guess
               pre-check; counted in the solver before the fatal-coupling check)

when all measured candidates have the same coupling signature (structural hashes of the fatal nodes and of the
guess masks). Reason: for one design the true solutions of an outer instance do not depend on the tearing (same
equations, free words and outer walk), and with the same couplings a true solution is found iff it is an absorbed
solution whose fatal node equals the chosen input, a probability shared by all candidates. So candidates differ in
the rate of absorbed solutions, which is measured precisely (N31: ~10^3 per second), whereas the direct hit rate is a
rare-event count (N30: a few per second, N31: ~0.2). With different signatures the direct rate decides. Also
reported: rate_measure = usable instances per CPU second x mean holdout coverage, and the direct rate (verified
solutions per CPU second, Garwood 95 % interval). Candidates whose start failed (exit != 0) are excluded.

Calibration targets: random.Random(CAL_SEED).getrandbits(128) as little-endian state hex; disjoint from the
E138/E277 evaluation targets, reproducible.
"""
from __future__ import annotations

import dataclasses
import json
import random
import subprocess
from pathlib import Path

from .build import build_design
from .design import Design
from .stats import garwood
from .tearing import Candidate, enumerate_candidates, noise_overlap

CAL_SEED = 20260926


def calibration_targets(k: int = 2) -> list[str]:
    rng = random.Random(CAL_SEED)
    return [rng.getrandbits(128).to_bytes(16, "little").hex() for _ in range(k)]


def coupling_signature(c: Candidate) -> str:
    """Identity of the couplings by their ORIGINAL nodes (structural hash before substituting the chain) and the
    absorbed input: equal signatures = the same absorbed equation system, independent of the tearing."""
    if c.plan.core is None:
        return "core-free"
    ctx = c.plan.ctx
    parts = []
    for v in c.plan.variants:
        fat = sorted(f"{ctx.shash(x.origin if x.origin is not None else x.node)}:{x.variants[v.choice[x.node]][0]}"
                     for x in c.plan.fatal)
        parts.append("+".join(fat))
    gue = sorted(ctx.shash(x.origin if x.origin is not None else x.node) for x in c.plan.guesses)
    return "F:" + ",".join(sorted(parts)) + "|G:" + ",".join(gue)


def rank(cands: list[Candidate], proxy_samples: int = 400) -> list[tuple[float, Candidate]]:
    scored = [(noise_overlap(c.plan, samples=proxy_samples), c) for c in cands]
    scored.sort(key=lambda t: (-round(t[0], 6), round(t[1].heuristic_score, 6), t[1].label()))
    return scored


def run_solver(binary: Path, target: str, seed: int, seconds: float, extra: tuple[str, ...] = ()) -> dict:
    res = subprocess.run([str(binary), f"target={target}", f"seed={seed}", f"seconds={seconds}", "print_hits=1",
                          "progress=0", *extra], capture_output=True, text=True, timeout=seconds + 120, check=False)
    by: dict[str, list[dict]] = {}
    for x in res.stdout.splitlines():
        if x.strip():
            rec = json.loads(x)
            by.setdefault(rec["type"], []).append(rec)
    return {"exit": res.returncode, "records": by}


def measure(binary: Path, targets: list[str], seed: int, seconds: float, max_inst: int = 0,
            extra: tuple[str, ...] = ()) -> dict:
    """Run on each target; with max_inst > 0 every run processes exactly that many usable instances (``seconds`` is
    then only a cap), so candidates with the same free words are compared on the same outer instances."""
    runs = []
    inst = fwd = absn = 0
    cpu = 0.0
    covs: list[float] = []
    ok = True
    for t in targets:
        r = run_solver(binary, t, seed, seconds, (f"max_inst={max_inst}", *extra) if max_inst else extra)
        summ = (r["records"].get("summary") or [{}])[0]
        tabs = r["records"].get("table") or []
        runs.append({"target": t, "exit": r["exit"], "summary": summ, "tables": tabs,
                     "startup": (r["records"].get("startup") or [{}])[0]})
        ok = ok and r["exit"] == 0 and bool(summ) and (not max_inst or summ.get("stop") == "max_inst")
        inst += int(summ.get("inst", 0)) - int(summ.get("skip_kmax", 0))
        fwd += int(summ.get("fwd", 0))
        absn += int(summ.get("abs", 0))
        cpu += float(summ.get("cpu", seconds))
        covs += [float(tb["cov_holdout"]) for tb in tabs]
    cov = sum(covs) / len(covs) if covs else 0.0
    lo, hi = garwood(fwd)
    return {"runs": runs, "ok": ok, "usable_instances": inst, "fwd": fwd, "abs": absn, "cpu": cpu, "mean_cov": cov,
            "abs_rate": absn / cpu if ok and cpu > 0 else 0.0,
            "rate_measure": (inst / cpu) * cov if ok and cpu > 0 else 0.0,
            "fwd_rate": fwd / cpu if cpu > 0 else 0.0,
            "fwd_rate_ci95": [lo / cpu, hi / cpu] if cpu > 0 else [0.0, 0.0]}


TS_START, TS_MIN = 1024, 16
KMAX_GRID = (5, 6, 7)


def tune(binary: Path, targets: list[str], seed: int, seconds: float, has_guess: bool) -> dict:
    """Runtime parameters of the chosen solver by measurement: table size ts (and kmax if the plan guesses
    couplings) maximizing absorbed solutions per CPU second, summed over the calibration targets. For each kmax the
    table size descends in powers of two from 1024 to 16 and stops one step after the rate falls below 90 % of the
    best so far. Absorbed solutions are comparable across ts/kmax because the conversion to true solutions
    (fatal-coupling check) is the same absorbed equation system; kmax changes which instances pass the weight filter,
    not the treatment."""
    rows = []
    for k in (KMAX_GRID if has_guess else (5,)):
        best_k = -1.0
        ts = TS_START
        while ts >= TS_MIN:
            m = measure(binary, targets, seed, seconds, 0, (f"ts={ts}", f"kmax={k}"))
            rows.append({"ts": ts, "kmax": k, "abs": m["abs"], "fwd": m["fwd"], "cpu": m["cpu"], "ok": m["ok"],
                         "abs_rate": m["abs_rate"], "mean_cov": m["mean_cov"]})
            if m["abs_rate"] < 0.9 * best_k:
                break
            best_k = max(best_k, m["abs_rate"])
            ts //= 2
    best = max((r for r in rows if r["ok"]), key=lambda r: (r["abs_rate"], -r["ts"]))
    return {"grid": rows, "ts": best["ts"], "kmax": best["kmax"], "abs_rate": best["abs_rate"],
            "args": [f"ts={best['ts']}", f"kmax={best['kmax']}"]}


def calibrate(design: Design, out_dir: Path, screen: int = 8, seconds: float = 1.5, n_targets: int = 2,
              seed: int = 1, proxy_samples: int = 400, fixed_instances: bool = True,
              tune_seconds: float = 0.0) -> dict:
    """Enumerate, rank, build and measure the best ``screen`` candidates; returns the calibration record (also
    written to out_dir/calibration.json). The chosen candidate's build directory is out_dir/cand<i>."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    auto = dataclasses.replace(design, forced_free=(), forced_cores=(), forced_residuals=())
    cands, stats = enumerate_candidates(auto)
    if not cands:
        raise ValueError(f"no valid tearing for {design.name}: {dict(stats)}")
    ranked = rank(cands, proxy_samples)
    targets = calibration_targets(n_targets)
    rows = []
    max_inst = 0
    for i, (ov, c) in enumerate(ranked[:screen]):
        chosen = dataclasses.replace(design, forced_free=c.free, forced_cores=((c.core,) if c.core else ()),
                                     forced_residuals=((c.residuals,) if c.residuals else ()),
                                     notes=[*design.notes, f"auto: {c.label()} (qcomp calibration, proxy rank {i})"])
        bdir = out_dir / f"cand{i}"
        info = build_design(chosen, bdir)
        if fixed_instances and i == 0:  # instance budget = what candidate 0 processes in ``seconds`` (per target)
            probe = measure(bdir / "solver", targets[:1], seed, seconds)
            max_inst = max(100, int(probe["usable_instances"]))
        m = measure(bdir / "solver", targets, seed, 20 * seconds + 30, max_inst) if max_inst else \
            measure(bdir / "solver", targets, seed, seconds)
        rows.append({"rank": i, "label": c.label(), "noise_overlap": ov, "heuristic_score": c.heuristic_score,
                     "features": c.features, "build": info, "dir": str(bdir),
                     "coupling_signature": coupling_signature(c), **m})
    valid = [r for r in rows if r["ok"]]
    if not valid:
        raise ValueError(f"no calibrated candidate started cleanly for {design.name}")
    signatures = {r["coupling_signature"] for r in valid}
    key = "abs_rate" if len(signatures) == 1 else "fwd_rate"
    best = max(valid, key=lambda r: (r[key], -r["rank"]))
    tuned = None
    if tune_seconds > 0 and best["features"]["d"] > 0:  # core-free plans have no table to tune
        tuned = tune(Path(best["dir"]) / "solver", targets, seed, tune_seconds, best["features"]["n_guess"] > 0)
    rec = {"design": design.name, "bindings": design.canonical_bindings(), "tearing_stats": dict(stats),
           "n_candidates": len(cands), "screen": screen, "seconds": seconds, "targets": targets, "seed": seed,
           "proxy_samples": proxy_samples, "max_inst": max_inst, "choice_key": key, "candidates": rows,
           "chosen": best["rank"],
           "chosen_label": best["label"], "chosen_dir": best["dir"], "tuned": tuned,
           "run_args": tuned["args"] if tuned else [],
           "top_proxy": [{"overlap": ov, "label": c.label(), "heuristic_score": c.heuristic_score}
                         for ov, c in ranked[:30]]}
    (out_dir / "calibration.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec
