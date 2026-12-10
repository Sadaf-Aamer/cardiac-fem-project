"""Are the valve-event times smooth functions of the inputs?  If yes, align waveforms to them before emulating.

For every finished run: time (after systole onset) at which each cycle phase starts, and the ejection duration.
Reports (a) cross-validated R^2 of a GP for each event time, (b) Spearman correlation of each event time with each input.

    /tmp/emu/bin/python notebooks/diag_events.py --root data/design
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from run_design import NAMES, to_unit
from emulator import T0, _gp

PH = {1: "IVC start", 2: "ejection start", 3: "IVR start", 4: "filling start"}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/design"); a = ap.parse_args()
    root = Path(a.root)
    des = np.loadtxt(root / "design.csv", delimiter=",", skiprows=1)
    rows, X = [], []
    for r, x in zip(des[:, 0].astype(int), des[:, 1:]):
        f = root / f"run_{r:03d}.csv"
        if not f.exists(): continue
        d = np.loadtxt(f, delimiter=",", comments="#")
        t, ph = d[:, 0], d[:, 1]
        ev = [t[np.nonzero(ph == k)[0][0]] - T0 if (ph == k).any() else np.nan for k in PH]
        rows.append(ev); X.append(x)
    E, X = np.array(rows), np.array(X)
    E = np.column_stack([E, E[:, 2] - E[:, 1]]); names = list(PH.values()) + ["IVC duration"] if False else list(PH.values())
    names = names + ["ejection duration"]
    ok = ~np.isnan(E).any(1); E, X = E[ok], X[ok]; U = to_unit(X)
    print(f"{len(U)} runs with all phases\n")
    print(f"{'event (s after onset)':24s} {'min':>7s} {'max':>7s} {'CV R2':>7s}   Spearman vs " + " ".join(f"{n:>8s}" for n in NAMES))
    for j, nm in enumerate(names):
        e = E[:, j]
        idx = np.random.default_rng(0).permutation(len(U)); pred = np.zeros_like(e)
        for test in np.array_split(idx, 5):
            tr = np.setdiff1d(np.arange(len(U)), test); pred[test] = _gp(U[tr], e[tr]).predict(U[test])
        r2 = 1 - np.sum((pred - e) ** 2) / np.sum((e - e.mean()) ** 2)
        rho = [spearmanr(U[:, k], e)[0] for k in range(U.shape[1])]
        print(f"{nm:24s} {e.min():7.3f} {e.max():7.3f} {r2:7.2f}   " + " ".join(f"{x:8.2f}" for x in rho))

if __name__ == "__main__": main()
