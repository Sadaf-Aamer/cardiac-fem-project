"""Design of experiments: run pulse_beat.py at Sobol-sampled inputs, in parallel.

Each run goes in its own working directory (pulse_beat.py writes geometry_s<SCALE>/ in the
current directory, and two runs sharing it hit the HDF5 lock error you saw in Test 13).

Usage, inside the container, from the repo root:
    python3 notebooks/run_design.py --n 32 --par 8          # run (resumable)
    python3 notebooks/run_design.py --n 64 --par 8          # later: adds runs 32..63, skips finished ones
    python3 notebooks/run_design.py --n 32 --dry            # only write data/design/design.csv

Outputs (default root data/design/): design.csv, run_000.csv, run_000.log, ...
Input ranges below are MY choices, not literature values: edit INPUTS before running.
"""
import argparse, os, shutil, subprocess, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.stats import qmc

# (name, low, high, log-uniform?)   all five are read by pulse_beat.py (ETA as argv[3], the rest as env vars)
INPUTS = [
    ("STIFF_A",  0.02, 1.2,   True),   # multiplier on Holzapfel-Ogden a   (demo a = 2.28 kPa; literature mean 0.074 kPa = 0.0325x)
    ("STIFF_AF", 0.6,  2.0,   True),   # multiplier on Holzapfel-Ogden a_f (demo 1.685 kPa; literature 2.63 kPa = 1.56x)
    ("ETA",      30.0, 300.0, True),   # Pa s, pulse Viscous eta (library default 100)
    ("TD",       0.30, 0.50,  False),  # s, duration of the active-tension pulse
    ("TA_MAX",   40.0, 90.0,  False),  # kPa, peak active tension
]
NAMES = [n for n, *_ in INPUTS]
LO = np.array([lo for _, lo, _, _ in INPUTS]); HI = np.array([hi for _, _, hi, _ in INPUTS])
ISLOG = np.array([lg for *_, lg in INPUTS])


def from_unit(u):
    """unit cube [0,1]^d -> physical inputs (log-uniform where flagged)."""
    u = np.atleast_2d(u)
    return np.where(ISLOG, LO * (HI / LO) ** u, LO + (HI - LO) * u)


def to_unit(x):
    """physical inputs -> unit cube."""
    x = np.atleast_2d(x)
    return np.where(ISLOG, np.log(x / LO) / np.log(HI / LO), (x - LO) / (HI - LO))


def make_design(n, seed=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")            # "n is not a power of 2" balance warning
        u = qmc.Sobol(d=len(INPUTS), scramble=True, seed=seed).random(n)
    return from_unit(u)


def is_complete(csv, tend, dt):
    try:
        last = np.loadtxt(csv, delimiter=",", comments="#", usecols=0)[-1]
    except Exception:
        return False
    return last >= tend - 1.5 * dt


def run_one(i, x, root, script, tend, dt):
    tag = f"run_{i:03d}"
    out = root / f"{tag}.csv"
    if out.exists():
        return tag, "skipped (exists)", 0.0
    work = root / "work" / tag
    work.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TAG=tag)
    for name, v in zip(NAMES, x):
        if name != "ETA":
            env[name] = repr(float(v))
    eta = float(x[NAMES.index("ETA")])
    t0 = time.time()
    with open(root / f"{tag}.log", "w") as log:
        rc = subprocess.run([sys.executable, str(script), repr(dt), repr(tend), repr(eta)],
                            cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    made = work / f"{tag}.csv"
    if rc == 0 and made.exists() and is_complete(made, tend, dt):
        made.replace(out)
        shutil.rmtree(work, ignore_errors=True)
        return tag, "ok", time.time() - t0
    if made.exists():                       # keep partial output for inspection, but never as a usable run
        made.replace(root / f"{tag}.INCOMPLETE.csv")
    return tag, f"FAILED (rc={rc}; see {tag}.log)", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32, help="number of design points (32 or 64 keeps the Sobol sequence balanced)")
    ap.add_argument("--par", type=int, default=8, help="runs in parallel (the PC has 24 threads; start with 8 and watch the wall time per step)")
    ap.add_argument("--tend", type=float, default=0.65, help="simulated time, s (analysis window needs 0.25 + 0.33)")
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data/design")
    ap.add_argument("--script", default=str(Path(__file__).with_name("pulse_beat.py")))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    X = make_design(a.n, a.seed)
    np.savetxt(root / "design.csv", np.column_stack([np.arange(a.n), X]), delimiter=",",
               header="run," + ",".join(NAMES), comments="", fmt=["%d"] + ["%.8g"] * len(NAMES))
    print(f"design: {a.n} points x {len(NAMES)} inputs -> {root/'design.csv'}")
    if a.dry:
        return
    script = Path(a.script).resolve()
    t0 = time.time(); done = 0
    with ThreadPoolExecutor(max_workers=a.par) as ex:
        futs = [ex.submit(run_one, i, X[i], root, script, a.tend, a.dt) for i in range(a.n)]
        for f in futs:
            tag, status, secs = f.result(); done += 1
            print(f"[{done:3d}/{a.n}] {tag}: {status}  ({secs/60:.1f} min)   elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    print("finished. Next: python3 notebooks/emulator.py --root", root)


if __name__ == "__main__":
    main()
