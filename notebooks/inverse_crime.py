"""Inverse-crime check: invert waveforms from a DIFFERENT numerical solution (dt 0.5 ms) of runs 0-3 with an emulator
trained WITHOUT those runs (60 runs, dt 1 ms). Same runs at dt 1 ms are inverted as the control.
python notebooks/inverse_crime.py --root data/design --dt-root data/design_dt --noise 0.05 --nrep 20"""
import argparse
from pathlib import Path
import numpy as np
from run_design import NAMES, to_unit
from emulator import load_waveforms, Emulator, DT, T0
from invert_toy import make_data, fit_one, laplace

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/design"); ap.add_argument("--dt-root", default="data/design_dt")
ap.add_argument("--noise", type=float, default=0.05); ap.add_argument("--nrep", type=int, default=20)
ap.add_argument("--tw-ms", type=float, default=100.0); ap.add_argument("--starts", type=int, default=8)
a = ap.parse_args()
runs, X, TG, Y = load_waveforms(a.root, tw_max=a.tw_ms / 1e3, verbose=False)
U = to_unit(X); n_eff = 2 * 90.0 * len(TG) * DT
test = [i for i, r in enumerate(runs) if (Path(a.dt_root) / f"run_{r:03d}.csv").exists()]
train = np.setdiff1d(np.arange(len(U)), test)
em = Emulator().fit(U[train], Y[train])
print(f"emulator trained on {len(train)} runs without runs {list(runs[test])}; noise {a.noise*100:.0f}%, {a.nrep} draws each\n")
fine = {}
for i in test:
    d = np.loadtxt(Path(a.dt_root) / f"run_{runs[i]:03d}.csv", delimiter=",", comments="#")
    fine[i] = np.interp(TG + T0, d[:, 0], d[:, 8])
print(f"waveform difference dt0.5 vs dt1 (rel L2): " + ", ".join(f"run {runs[i]}: {np.linalg.norm(fine[i]-Y[i])/np.linalg.norm(Y[i]):.3f}" for i in test))
print(f"emulator prediction error on these held-out runs (rel L2): " + ", ".join(f"run {runs[i]}: {np.linalg.norm(em.predict(U[i])[0]-Y[i])/np.linalg.norm(Y[i]):.3f}" for i in test) + "\n")
print(f"{'run':>4s} {'src':>6s} " + " ".join(f"{nm:>9s}" for nm in NAMES) + "   (median |err|, unit range)")
res = {}
for i in test:
    for src, wave in (("dt1", Y[i]), ("dt0.5", fine[i])):
        errs = []
        for k in range(a.nrep):
            rng = np.random.default_rng(1000 * int(runs[i]) + k)               # same noise and gain for both sources
            g = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
            yd, sigma = make_data(wave, TG, a.noise, rng, g, 0.0)
            r, free, pf = fit_one(em, TG, yd, sigma, rng, a.starts, (0.25, 4.0), 0.0)
            errs.append(pf[:len(NAMES)] - U[i])
        e = np.median(np.abs(np.array(errs)), 0); res[(i, src)] = e
        print(f"{runs[i]:4d} {src:>6s} " + " ".join(f"{v:9.3f}" for v in e))
print("\nmean over the 4 runs:")
for src in ("dt1", "dt0.5"):
    print(f"{src:>11s} " + " ".join(f"{np.mean([res[(i, src)][j] for i in test]):9.3f}" for j in range(len(NAMES))))
