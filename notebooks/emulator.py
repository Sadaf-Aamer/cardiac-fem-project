"""Emulator: inputs -> apex acceleration waveform, learned from the runs made by run_design.py.

    G : (STIFF_A, STIFF_AF, ETA, TD, TA_MAX)  ->  a_apex(t), 0.05-90 Hz band-passed, window starting at systole onset

Method: PCA of the waveforms (a few components), then one Gaussian process per component
(or a quadratic response surface with --model quad). Accuracy is measured by K-fold cross-validation:
every run is predicted by an emulator that never saw it.

Usage:
    python3 notebooks/emulator.py --root data/design --fig docs/figures/fig10_emulator.png
"""
import argparse, pickle, warnings
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from run_design import NAMES, to_unit, from_unit

T0, DT, TW_MAX = 0.25, 0.001, 0.33       # systole onset (s), grid step (s), maximum window length (s); same as fisher_td.py
BAND = None                               # no filtering: a 0.05 Hz high-pass on a 0.6 s record only adds offsets/drift (diagnosed Dec 2026)
BAND_LEGACY = (0.05, 90.0)
PHASE_FILLING = 4                         # from cmp_beat.py: 0 PRELOAD, 1 IVC, 2 EJECTION, 3 IVR, 4 FILLING


def load_waveforms(root, tw_max=TW_MAX, verbose=True, band=BAND):
    """Returns runs, X (physical inputs), TG (time grid after onset, s), Y (n_runs x n_t waveforms, m/s^2)."""
    root = Path(root)
    des = np.loadtxt(root / "design.csv", delimiter=",", skiprows=1)
    runs, X = des[:, 0].astype(int), des[:, 1:]
    keep, recs = [], []
    for i, r in enumerate(runs):
        f = root / f"run_{r:03d}.csv"
        if not f.exists():
            continue
        d = np.loadtxt(f, delimiter=",", comments="#")
        t = d[:, 0]
        a = d[:, 8]                                                    # column 8 = ax_ms2 (apex acceleration)
        if band is not None:
            sos = butter(2, band, btype="band", fs=1 / (t[1] - t[0]), output="sos")
            a = sosfiltfilt(sos, a)
        fill = np.nonzero(d[:, 1] == PHASE_FILLING)[0]
        tf = t[fill[0]] if len(fill) else np.inf                       # filling onset: contaminated by the inflow-switch artefact
        keep.append(i); recs.append((t, a, tf))
    if not recs:
        raise SystemExit(f"no finished runs in {root}")
    tf_min = min(tf for *_, tf in recs)
    tw = min(tw_max, tf_min - T0 - 0.005)                              # stop 5 ms before the earliest filling onset
    n = int(np.floor(tw / DT + 1e-9))
    if verbose:
        print(f"{len(recs)} finished runs; window {n*DT*1e3:.0f} ms after onset "
              f"(earliest filling onset at {tf_min*1e3:.0f} ms)")
        if n * DT < 0.2:
            print("WARNING: window shorter than 200 ms; some runs reach filling early. Consider narrowing the TD range.")
    TG = np.arange(n) * DT
    Y = np.array([np.interp(TG + T0, t, a) for t, a, _ in recs])
    return runs[keep], X[keep], TG, Y


class QuadModel:
    """Full quadratic response surface with a small ridge, fallback when scikit-learn is missing."""
    def __init__(self, ridge=1e-3): self.ridge = ridge
    @staticmethod
    def feats(U):
        d = U.shape[1]
        cols = [np.ones(len(U))] + [U[:, i] for i in range(d)] + [U[:, i] * U[:, j] for i in range(d) for j in range(i, d)]
        return np.column_stack(cols)
    def fit(self, U, z):
        F = self.feats(U)
        self.coef = np.linalg.solve(F.T @ F + self.ridge * np.eye(F.shape[1]), F.T @ z)
        return self
    def predict(self, U): return self.feats(U) @ self.coef


def _gp(U, z):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    d = U.shape[1]
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(d), length_scale_bounds=(0.1, 20.0), nu=2.5) \
        + WhiteKernel(1e-4, (1e-8, 1e-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(U, z)


class Emulator:
    def __init__(self, model="gp", var=0.999, kmax=10):
        self.model, self.var, self.kmax = model, var, kmax

    def fit(self, U, Y):
        # Amplitude varies by an order of magnitude or more across the design (damping, active tension), and a GP learns
        # a multiplicative range badly. So: emulate the SHAPE (unit-norm waveform, PCA + GP) and log-AMPLITUDE (GP) separately.
        norm = np.maximum(np.linalg.norm(Y, axis=1), 1e-12)
        S = Y / norm[:, None]
        self.mu = S.mean(0)
        _, sv, Vt = np.linalg.svd(S - self.mu, full_matrices=False)
        ev = np.cumsum(sv**2) / np.sum(sv**2)
        k = int(min(self.kmax, np.searchsorted(ev, self.var) + 1, len(sv)))
        self.V, self.explained = Vt[:k], ev[:k]
        Z = (S - self.mu) @ self.V.T
        fit = _gp if self.model == "gp" else (lambda U, z: QuadModel().fit(U, z))
        self.models = [fit(U, Z[:, j]) for j in range(k)]
        self.amp_model = fit(U, np.log(norm))
        return self

    def predict(self, U):
        U = np.atleast_2d(U)
        Z = np.column_stack([m.predict(U) for m in self.models])
        return np.exp(self.amp_model.predict(U))[:, None] * (self.mu + Z @ self.V)


def cv_emulators(U, Y, k=5, seed=0, **kw):
    """Yield (emulator trained without the fold, indices of the fold)."""
    idx = np.random.default_rng(seed).permutation(len(U))
    for test in np.array_split(idx, min(k, len(U))):
        train = np.setdiff1d(np.arange(len(U)), test)
        yield Emulator(**kw).fit(U[train], Y[train]), test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/design")
    ap.add_argument("--model", choices=["gp", "quad"], default="gp")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fig", default=None, help="save a check figure here (e.g. docs/figures/fig10_emulator.png)")
    ap.add_argument("--tw-ms", type=float, default=100.0, help="analysis window after systole onset, ms (default 100: before the post-valve ringing)")
    ap.add_argument("--band", type=float, nargs=2, default=None, help="optional band-pass low high (Hz); default none")
    a = ap.parse_args()
    root = Path(a.root)

    runs, X, TG, Y = load_waveforms(root, tw_max=a.tw_ms / 1e3, band=tuple(a.band) if a.band else None)
    U = to_unit(X)
    n = len(U)
    if n < 12:
        print(f"WARNING: only {n} runs; cross-validation will be very rough. Aim for 32 or more.")
    pred = np.zeros_like(Y); base = np.zeros_like(Y)
    for em, test in cv_emulators(U, Y, a.folds, model=a.model):
        pred[test] = em.predict(U[test])
        train = np.setdiff1d(np.arange(n), test)
        base[test] = Y[train].mean(0)                                  # "no model" baseline: the average training waveform
    rel = np.linalg.norm(pred - Y, axis=1) / np.linalg.norm(Y, axis=1)
    relb = np.linalg.norm(base - Y, axis=1) / np.linalg.norm(Y, axis=1)

    print(f"\ncross-validated emulator error ({a.model}, {a.folds}-fold), relative L2 error of the waveform")
    print(f"  emulator : median {np.median(rel):.3f}   90th pct {np.percentile(rel, 90):.3f}   worst {rel.max():.3f} (run {runs[rel.argmax()]})")
    print(f"  baseline : median {np.median(relb):.3f}   (predicting the mean waveform; the emulator must beat this clearly)")
    la = np.log(np.linalg.norm(pred, axis=1) / np.linalg.norm(Y, axis=1))
    print(f"  amplitude: median |ln(predicted/true norm)| = {np.median(np.abs(la)):.3f}  (0.1 = 10%)")
    print("  worst three runs (inputs in unit coordinates; errors at the edge of the design are normal):")
    print("    run  rel.err  " + "  ".join(f"{nm:>8s}" for nm in NAMES))
    for i in np.argsort(rel)[-3:][::-1]:
        print(f"    {runs[i]:3d}  {rel[i]:6.2f}  " + "  ".join(f"{u:8.2f}" for u in U[i]))
    if np.median(rel) > 0.15 or rel.max() > 1.0:
        print("  NOTE: the emulator is not accurate enough to trust an inversion yet. Options: more runs (--n 64 or 128 in run_design.py),\n"
              "        narrower input ranges, fewer free inputs (fix one in INPUTS), or a shorter analysis window.")
    em = Emulator(model=a.model).fit(U, Y)
    print(f"  PCA: {len(em.explained)} components keep {100*em.explained[-1]:.2f}% of the variance")

    with open(root / "emulator.pkl", "wb") as f:
        pickle.dump(dict(em=em, TG=TG, names=NAMES), f)
    print(f"saved {root/'emulator.pkl'}")

    if a.fig:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        order = np.argsort(rel); med, worst = order[len(order) // 2], order[-1]
        fig, ax = plt.subplots(2, 2, figsize=(10, 7))
        for axx, i, nm in ((ax[0, 0], med, "median-error run"), (ax[0, 1], worst, "worst run")):
            axx.plot(TG * 1e3, Y[i], "k", label="pulse (truth)"); axx.plot(TG * 1e3, pred[i], "r--", label="emulator (cross-validated)")
            axx.set_title(f"{nm}: run {runs[i]}, rel. error {rel[i]:.3f}"); axx.set_xlabel("time after onset (ms)"); axx.set_ylabel("apex a (m/s$^2$)"); axx.legend()
        ax[1, 0].plot(np.sort(rel), "o-", label="emulator"); ax[1, 0].plot(np.sort(relb), "s-", c="gray", label="mean-waveform baseline")
        ax[1, 0].set_xlabel("runs, sorted"); ax[1, 0].set_ylabel("relative L2 error"); ax[1, 0].legend()
        ax[1, 1].bar(range(1, len(em.explained) + 1), np.diff(np.r_[0, em.explained]))
        ax[1, 1].set_xlabel("PCA component"); ax[1, 1].set_ylabel("fraction of variance")
        fig.tight_layout(); Path(a.fig).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.fig, dpi=150)
        print("figure:", a.fig)


if __name__ == "__main__":
    main()
