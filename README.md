# qcomp

`qcomp` (v0.4) is a zero-dependency Python compiler that translates declarative step-register bindings (`Z`, `O`, `TB`, `TF`) for step-reduced MD5 and MD4 compression functions into calibrated, self-verifying C11/GNU11 preimage solvers, including automatic synthesis (`qcomp.synth`) of branchless Kogge–Stone Carry/Borrow Bit-DP automata (`MD4 N=36..39`), kernel-free ARM64 NEON direct peelers (`MD4 N=44`), 2-cone L2-bucketed MITM joins (`MD4 N=45`), and Half-Split `mod 65537` CRT sparse selector joins.

## Compiler Pipeline

1. **Equation System (`ir.py`, `equations.py`):** Hash-consed 32-bit expression DAG; builds message-word windows `W_t` from registers `Q_{t-4..t}` and reuse equations `C_t: W_t - W_{g(t)} = 0` for `t >= 16`. Identities are eliminated and target-only equations become preconditions.
2. **Structural Tearing (`structure.py`, `tearing.py`):** Enumerates free-word sets, performs bipartite matching and Tarjan SCC block decomposition, classifies explicit pivots (`total`, or `masked` = condition + systematic neutral submask bits), and supports both kernel-free direct plans (`runtime/qdirect.inc`) and two-stage plans with a `d <= 3` multi-equation core and post-core total pivots (`set_chain`).
3. **Coupling Treatment (`muxlib.py`):** Classifies core-dependent nonlinear nodes (`MUX`, `MAJ`, `AND`, `OR`, `XOR`) as `fatal` (absorption variants checked exactly per candidate) or `guess` (bitwise-affine `N(x) = C ^ (x & M)` with submask guessing and early coordinate prefiltering via `guess_vector.py`).
4. **Ideal Ring Model & CRT (`idealmod.py`, `modlin.py`):** Maps rotations and negations to linear maps over `Z / (2^32 - 1)Z` (`2^32 - 1 = 3 * 5 * 17 * 257 * 65537`), solves singular prime factors via per-prime Gaussian elimination and Chinese Remainder Theorem lifting, and expands `0 <-> 0xFFFFFFFF` aliases.
5. **C Codegen & Runtime Calibration (`codegen_c.py`, `calibrate.py`, `runtime/`):** Emits standalone C solvers (`qmain.inc` for core plans, `qdirect.inc` for kernel-free plans) with Feistel bijective outer counters, carry-noise sampling and holdout verification, planted-solution recovery self-checks, and `calibrate` selection by measured absorbed/direct rate and `(ts, kmax)` grid tuning.
6. **Fresh-Process Verification (`verify.py`, `reference/`):** Every reported `hit` block is checked in a fresh Python process against the bundled independent reference (`qcomp/reference/reduced_md5_reference.py` or `reduced_md4_reference.py`), preceded by the reference self-test.

## Quick Start

Requirements: Python >= 3.11 (standard library only) and a C compiler (`cc` / `gcc` / `clang` supporting `unsigned __int128`).

```bash
# Run unit tests (includes live compile, solve, and reference verification)
python3 -m unittest discover -s tests -v

# Emit canonical plan JSON for a design
python3 -m qcomp plan --design designs/n29.toml

# Build a solver from a design with explicit [forced] choices (n29..n31)
python3 -m qcomp build --design designs/n29.toml --out out/n29

# Run against a 128-bit little-endian pre-feed-forward target state
python3 -m qcomp run --solver out/n29/solver --target 569fae40d764447e70ada721c2af1a70 --seconds 5 --seed 7 first=1 --out out/n29_run.jsonl

# Verify recovered hits in fresh reference processes
python3 -m qcomp verify out/n29_run.jsonl --out out/n29_verify.jsonl

# Automatic tearing + measurement-based calibration (ignores [forced]; works for all n17..n31)
python3 -m qcomp calibrate --design designs/n28.toml --out out/n28_cal --screen 8 --seconds 2 --tune 4

# Declarative synthesis of Bit-DP (MD4 N39), Direct+NEON (MD4 N44), 2-Cone MITM (MD4 N45), and Half-Split CRT Join
python3 -m qcomp synth analyze designs/synth/md4_n39_carrypair.json
python3 -m qcomp synth build   designs/synth/md4_n44_g44w.json --out /tmp/qcomp_md4_n44
```

Compiler selection defaults to `$CC` (or `cc`/`gcc`/`clang`). On macOS/ARM64 `-march=native` is omitted by default (opt in with `QCOMP_NATIVE=1`; opt out on x86-64 with `QCOMP_NATIVE=0`).

## Measured Benchmarks (MD5 Compression Function)

All benchmark runs below used **1 CPU core** on an **Intel Xeon E5-2650 v2** (`gcc 13.3 -O3 -march=native`, **0 USD**, no GPU). Targets are pre-feed-forward 128-bit states from the E138/E277 target sets (`Random(20260830)`). Every recovered block was confirmed in a fresh reference process with 0 bug lines.

### E290: N29–N31 Automatic Calibration vs. Hand-Tuned `z29`–`z31` (Preregistered Confirmation, 30 Targets/N)

| Steps | Auto Choice (Free / Core / Residuals; Params) | Compile + Calibrate | `qcomp` Solved | `z` Solved | `qcomp` Sum Wall | `z` Sum Wall | Ratio (`q/z`) | Median (`q` / `z`) | Max (`q` / `z`) |
|---|---|---|---|---|---|---|---|---|---|
| 29 | `Q2 / Q14 / C21; ts=16` | 112 s | 30 / 30 | 30 / 30 | 1.86 s | 5.02 s | 0.37× | 0.032 s / 0.14 s | 0.65 s / 0.57 s |
| 30 | `Q0 / Q8,Q24 / C21,C22; ts=16` | 117 s | 30 / 30 | 30 / 30 | 3.40 s | 48.5 s | 0.07× | 0.088 s / 1.42 s | 0.25 s / 4.36 s |
| 31 | `Q0,Q18,Q26 / Q21,Q24 / C18,C28; ts=64, kmax=6` | 224 s | 30 / 30 | 30 / 30 | 196.9 s | 168.9 s | **1.17×** | 3.55 s / 3.47 s | 29.3 s / 24.6 s |

Note: At N31, `qcomp` is **1.17× slower** in total wall time than the hand-tuned `z31` solver (196.9 s vs. 168.9 s; 13/30 targets faster).

### E291: N17–N28 vs. CaDiCaL 1.5.3 SAT Baseline (Discovery, 10 Targets/N)

| Steps | `qcomp` Plan | `qcomp` Solved | `qcomp` Median / Max (Process) | SAT Solved | SAT Median / Max (Process) | SAT Solve-Only Median | Speedup (`SAT / qcomp` Median) |
|---|---|---|---|---|---|---|---|
| 17 | kernel-free | 10 / 10 | 2.9 ms / 4.2 ms | 10 / 10 | 0.71 s / 0.84 s | 5.9 ms | 241× |
| 18 | kernel-free | 10 / 10 | 2.7 ms / 4.5 ms | 10 / 10 | 0.71 s / 0.78 s | 5.8 ms | 267× |
| 19 | kernel-free | 10 / 10 | 2.5 ms / 6.5 ms | 10 / 10 | 0.70 s / 0.73 s | 5.9 ms | 276× |
| 20 | kernel-free | 10 / 10 | 3.2 ms / 4.2 ms | 10 / 10 | 0.73 s / 0.80 s | 6.4 ms | 231× |
| 21 | kernel-free | 10 / 10 | 2.9 ms / 3.8 ms | 10 / 10 | 0.81 s / 0.97 s | 6.6 ms | 277× |
| 22 | kernel-free | 10 / 10 | 2.4 ms / 4.4 ms | 10 / 10 | 0.70 s / 0.78 s | 6.0 ms | 289× |
| 23 | kernel-free | 10 / 10 | 32.8 ms / 6.41 s | 10 / 10 | 1.30 s / 1.46 s | 0.60 s | 40× |
| 24 | kernel-free | 10 / 10 | 2.4 ms / 3.7 ms | 10 / 10 | 1.41 s / 1.65 s | 0.78 s | 590× |
| 25 | kernel-free | 10 / 10 | 2.4 ms / 4.6 ms | 10 / 10 | 1.61 s / 1.90 s | 0.90 s | 677× |
| 26 | kernel-free | 10 / 10 | 5.8 ms / 31.0 ms | 10 / 10 | 4.53 s / 6.07 s | 3.83 s | 776× |
| 27 | kernel-free | 10 / 10 | 2.7 ms / 4.1 ms | 10 / 10 | 19.92 s / 28.95 s | 19.18 s | 7,466× |
| 28 | core `d=2`, `ts=32`, `kmax=7` | 10 / 10 | 45.1 ms / 59.3 ms | 0 / 2 | 60.72 s (2× 60 s cap) | — | > 1,347× |

## Repository Contents

- `qcomp/` — compiler package, multi-pass declarative synthesizer (`qcomp/synth/`), C runtime headers (`qcomp/runtime/`), and bundled independent reference implementations (`qcomp/reference/reduced_md5_reference.py`, `qcomp/reference/reduced_md4_reference.py`)
- `designs/` — 15 MD5 register-binding designs (`n17.toml`–`n31.toml`), declarative MD4 & CRT synthesis specs (`designs/synth/*.json`), and provenance catalog (`sources.txt`)
- `tests/` — `unittest` suite covering IR rules, `mod 2^32 - 1` linear algebra, specifications, tearing, core couplings, C codegen, direct plans, controls, and runtime filters

## Related Repositories

- [`aimbit-ni/step-reduced-hash-preimages`](https://github.com/aimbit-ni/step-reduced-hash-preimages) — unified 44-family archive (606 verified preimages, 80 live CPU solvers, single-file `mini_verify.py`)
- [`aimbit-ni/md5-step-reduced-preimages`](https://github.com/aimbit-ni/md5-step-reduced-preimages) — verified compression-function (up to 33/64 steps) and Merkle–Damgård padded (up to 31/64 steps) MD5 preimages and standalone solvers
- [`aimbit-ni/md4-step-reduced-preimages`](https://github.com/aimbit-ni/md4-step-reduced-preimages) — verified compression-function and padded MD4 preimages up to 45/48 steps (93.75%)

## Scope

- Targets the step-reduced compression function (`N = 17..31` for the bundled MD5 designs and `N = 36..45` via `designs/synth/` for MD4): raw 64-byte block (512 free bits), no padding, standard IV, pre-feed-forward state `(A, B, C, D)`.

## Citation

```bibtex
@misc{ioannidis2026qcomp,
  title={{qcomp}: Automated Algebraic Preimage Solver Compiler for Step-Reduced {MD5} and {MD4}},
  author={Ioannidis, Nikolaos},
  year={2026},
  publisher={GitHub},
  howpublished={\url{https://github.com/aimbit-ni/qcomp}},
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
