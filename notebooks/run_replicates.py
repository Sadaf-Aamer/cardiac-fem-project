"""Re-run a few design points with a different time step (or slightly perturbed inputs) to measure numerical / sensitivity noise.

    python3 notebooks/run_replicates.py --idx 0 1 2 3 --dt 5e-4 --root data/design_dt --par 4
    python3 notebooks/run_replicates.py --idx 0 1 --dt 1e-3 --perturb TD=0.001 --root data/design_pert --par 2

Same design points as data/design (same seed). Then:
    python3 notebooks/compare_replicates.py --a data/design --b data/design_dt
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from run_design import make_design, run_one, NAMES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idx", type=int, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=64, help="size of the ORIGINAL design (so the Sobol points match)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dt", type=float, default=1e-3)
    ap.add_argument("--tend", type=float, default=0.65)
    ap.add_argument("--perturb", nargs="*", default=[], help="NAME=delta added to a physical input, e.g. TD=0.001")
    ap.add_argument("--root", required=True)
    ap.add_argument("--par", type=int, default=4)
    ap.add_argument("--script", default=str(Path(__file__).with_name("pulse_beat.py")))
    a = ap.parse_args()
    root = Path(a.root); root.mkdir(parents=True, exist_ok=True)
    X = make_design(a.n, a.seed)
    for p in a.perturb:
        k, v = p.split("="); X[:, NAMES.index(k)] += float(v)
    np.savetxt(root / "design.csv", np.column_stack([np.arange(a.n), X]), delimiter=",", header="run," + ",".join(NAMES), comments="")
    with ThreadPoolExecutor(a.par) as ex:
        for tag, status, sec in ex.map(lambda i: run_one(i, X[i], root, a.script, a.tend, a.dt), a.idx):
            print(f"{tag}: {status}  ({sec/60:.1f} min)", flush=True)

if __name__ == "__main__": main()
