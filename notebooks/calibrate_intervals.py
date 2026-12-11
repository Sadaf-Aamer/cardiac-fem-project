"""Interval calibration: add the emulator's own error to the likelihood and check coverage again.
Noise-only intervals (as in invert_toy.py) vs intervals with the emulator error variance added, per time point:
  sigma_t^2 = sigma^2 + (r_t * ||g * emulator(u)||)^2,  r_t = rms relative emulator error at time t.
r_t is estimated by an inner 5-fold cross-validation on the training runs only (nested), so the test runs never inform it.
python notebooks/calibrate_intervals.py --root data/design --noise 0.05 --nrep 2"""
import argparse, numpy as np
from scipy.optimize import least_squares
from run_design import NAMES, to_unit
from emulator import load_waveforms, Emulator, cv_emulators, DT
from invert_toy import make_data, fit_one, laplace, D

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/design"); ap.add_argument("--noise", type=float, default=0.05)
ap.add_argument("--nrep", type=int, default=2); ap.add_argument("--tw-ms", type=float, default=100.0)
ap.add_argument("--starts", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
runs, X, TG, Y = load_waveforms(a.root, tw_max=a.tw_ms / 1e3, verbose=False)
U = to_unit(X); n_eff = 2 * 90.0 * len(TG) * DT
idx = np.random.default_rng(0).permutation(len(U))
rows = []
for test in np.array_split(idx, 5):
    train = np.setdiff1d(np.arange(len(U)), test)
    em = Emulator().fit(U[train], Y[train])
    res = []                                                        # inner CV on the training runs only
    for em_in, val in cv_emulators(U[train], Y[train], 5):
        P = em_in.predict(U[train][val]); nv = np.linalg.norm(Y[train][val], axis=1)
        res.append((P - Y[train][val]) / nv[:, None])
    rt = np.sqrt(np.mean(np.vstack(res) ** 2, axis=0))             # rms relative emulator error at each time point
    for i in test:
        for _ in range(a.nrep):
            g = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
            yd, sigma = make_data(Y[i], TG, a.noise, rng, g, 0.0)
            r1, free, p1 = fit_one(em, TG, yd, sigma, rng, a.starts, (0.25, 4.0), 0.0)
            sd1, _, _ = laplace(r1.jac, n_eff, len(TG))
            ymod = np.exp(p1[D]) * em.predict(p1[:D])[0]
            sig_t = np.sqrt(sigma ** 2 + (rt * np.linalg.norm(ymod)) ** 2)
            lo = np.r_[np.zeros(D), np.log(0.25)]; hi = np.r_[np.ones(D), np.log(4.0)]
            f = lambda p: (yd - np.exp(p[D]) * em.predict(p[:D])[0]) / sig_t
            r2 = least_squares(f, np.clip(p1, lo, hi), bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
            sd2, _, _ = laplace(r2.jac, n_eff, len(TG))
            rows.append((U[i], p1[:D], sd1[:D], r2.x[:D], sd2[:D]))
    print(f"  ... {len(rows)} inversions done", flush=True)
ut = np.array([r[0] for r in rows]); u1 = np.array([r[1] for r in rows]); s1 = np.array([r[2] for r in rows])
u2 = np.array([r[3] for r in rows]); s2 = np.array([r[4] for r in rows])
print(f"\n{len(rows)} inversions, noise {a.noise*100:.0f}%, window {a.tw_ms:.0f} ms; median relative emulator error r_t (last fold) = {np.median(rt):.3f}")
print("coverage = share of cases with |error| < 2 sd (about 0.95 if calibrated); sd in design-range units\n")
print(f"{'input':9s} | {'noise only':^28s} | {'noise + emulator error':^28s}")
print(f"{'':9s} | {'median|err|':>11s} {'median sd':>9s} {'cover':>6s} | {'median|err|':>11s} {'median sd':>9s} {'cover':>6s}")
for j, nm in enumerate(NAMES):
    e1, e2 = np.abs(u1[:, j] - ut[:, j]), np.abs(u2[:, j] - ut[:, j])
    print(f"{nm:9s} | {np.median(e1):11.3f} {np.median(s1[:, j]):9.3f} {np.mean(e1 < 2*s1[:, j]):6.2f} | {np.median(e2):11.3f} {np.median(s2[:, j]):9.3f} {np.mean(e2 < 2*s2[:, j]):6.2f}")
