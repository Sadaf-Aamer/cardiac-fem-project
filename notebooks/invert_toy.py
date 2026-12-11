"""Toy inversion: recover the inputs from a noisy apex-acceleration waveform, using the emulator.

For every finished run, in turn:
  1. take that run's REAL pulse waveform (the emulator never saw it: cross-validated folds),
  2. apply an unknown gain (and optionally an unknown time shift), standing in for the blind H,
  3. add band-limited noise at --noise (fraction of the waveform's peak),
  4. fit the 5 inputs + gain (+ shift) by least squares with multi-start,
  5. compare with the true inputs, and compute Laplace (Fisher) uncertainties.

The summary shows which inputs are recovered, which are not, and the weakest direction (the confound).
This is a best case: independent noise, one geometry, no model error beyond the emulator, a gain-only H.

Usage:
    python3 notebooks/invert_toy.py --root data/design --noise 0.05 --nrep 3 --fig docs/figures/fig11_recovery.png
"""
import argparse, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt
from scipy.stats import qmc
from run_design import NAMES, ISLOG, to_unit, from_unit
from emulator import load_waveforms, cv_emulators, DT

warnings.filterwarnings("ignore", message=".*balance properties.*")
D = len(NAMES)


def shifted(y, TG, tau):
    return np.interp(TG - tau, TG, y, left=y[0], right=y[-1])


def make_data(y, TG, noise, rng, g, tau):
    ys = g * shifted(y, TG, tau)
    w = sosfiltfilt(butter(2, 90.0, btype="low", fs=1 / DT, output="sos"), rng.standard_normal(len(y)))
    sigma = noise * np.abs(ys).max()
    return ys + sigma * w / w.std(), sigma


def fit_one(em, TG, yd, sigma, rng, n_starts, gain_bounds, shift_s, known=None):
    """known: {input index: true unit value} held fixed (not fitted). Returns (result, free parameter indices, full parameter vector)."""
    known = known or {}
    use_shift = shift_s > 0
    P = D + 1 + int(use_shift)
    free = np.array([j for j in range(P) if j not in known])
    lo_all = np.r_[np.zeros(D), np.log(gain_bounds[0]), [-shift_s] if use_shift else []]
    hi_all = np.r_[np.ones(D), np.log(gain_bounds[1]), [shift_s] if use_shift else []]
    base = np.zeros(P)
    for j, v in known.items():
        base[j] = v

    def full(pf):
        p = base.copy(); p[free] = pf
        return p

    def model(pf):
        p = full(pf)
        y = np.exp(p[D]) * em.predict(p[:D])[0]
        return shifted(y, TG, p[D + 1]) if use_shift else y
    res = lambda pf: (yd - model(pf)) / sigma

    nin = int(np.sum(free < D))                                        # free inputs (the rest of `free` is gain / shift)
    starts = qmc.Sobol(max(nin, 1), scramble=True, seed=int(rng.integers(1 << 30))).random(n_starts)
    best = None
    for u0 in starts:
        p0 = np.r_[u0[:nin], 0.0, [0.0] if use_shift else []]
        r = least_squares(res, p0, bounds=(lo_all[free], hi_all[free]), diff_step=1e-3, max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    return best, free, full(best.x)


def laplace(J, n_eff, n):
    """Fisher matrix with the effective-sample-size correction for band-limited noise (as in fisher_td.py).
    Directions the data cannot constrain get a very large sd ("not identified"), not zero."""
    F = J.T @ J * (n_eff / n)
    wf, Vf = np.linalg.eigh(F)
    floor = 1e-9 * max(wf.max(), 1e-300)
    C = (Vf / np.maximum(wf, floor)) @ Vf.T
    sd = np.sqrt(np.maximum(np.diag(C), 0.0))
    scale = np.sqrt(np.diag(F)); scale[scale == 0] = 1
    w, V = np.linalg.eigh(F / np.outer(scale, scale))
    cond = w.max() / max(w.min(), 1e-16 * w.max())
    return sd, cond, V[:, 0]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/design")
    ap.add_argument("--noise", type=float, default=0.05, help="noise sd as a fraction of the waveform peak")
    ap.add_argument("--nrep", type=int, default=3, help="noise realisations per run")
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--gain-range", type=float, nargs=2, default=[0.5, 2.0], help="true gain drawn log-uniformly from this range")
    ap.add_argument("--shift-ms", type=float, default=0.0, help="if > 0, an unknown time shift of up to +/- this many ms is applied and fitted")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--model", choices=["gp", "quad"], default="gp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--known", nargs="*", default=[], choices=NAMES, help="inputs treated as measured: held at their true value, not fitted (e.g. --known TD)")
    ap.add_argument("--tw-ms", type=float, default=100.0, help="analysis window after systole onset, ms")
    ap.add_argument("--band", type=float, nargs=2, default=None, help="optional band-pass low high (Hz); default none")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    runs, X, TG, Y = load_waveforms(a.root, tw_max=a.tw_ms / 1e3, band=tuple(a.band) if a.band else None)
    U = to_unit(X); n = len(U)
    n_eff = 2 * 90.0 * len(TG) * DT
    shift_s = a.shift_ms * 1e-3
    gmin, gmax = a.gain_range
    rows = []                                              # (u_true, u_hat, sd_u, ln g true, ln g hat, sd lng, cond, weakest vector)
    for em, test in cv_emulators(U, Y, a.folds, model=a.model):
        for i in test:
            for _ in range(a.nrep):
                g = np.exp(rng.uniform(np.log(gmin), np.log(gmax)))
                tau = rng.uniform(-shift_s, shift_s) if shift_s > 0 else 0.0
                yd, sigma = make_data(Y[i], TG, a.noise, rng, g, tau)
                known = {NAMES.index(k): U[i][NAMES.index(k)] for k in a.known}
                r, free, pfull = fit_one(em, TG, yd, sigma, rng, a.starts, (gmin / 2, gmax * 2), shift_s, known)
                sd_f, cond, weak_f = laplace(r.jac, n_eff, len(TG))
                P = D + 1 + int(shift_s > 0)
                sd_all = np.zeros(P); sd_all[free] = sd_f
                weak = np.zeros(P); weak[free] = weak_f
                rows.append((U[i], pfull[:D], sd_all[:D], np.log(g), pfull[D], sd_all[D], cond, weak))
        print(f"  ... {len(rows)} inversions done", flush=True)

    ut = np.array([r[0] for r in rows]); uh = np.array([r[1] for r in rows]); sd = np.array([r[2] for r in rows])
    lgt = np.array([r[3] for r in rows]); lgh = np.array([r[4] for r in rows]); sdg = np.array([r[5] for r in rows])
    cond = np.array([r[6] for r in rows]); weak = np.array([r[7] for r in rows])
    err = uh - ut
    xt, xh = from_unit(ut), from_unit(uh)

    print(f"\n{len(rows)} inversions ({n} runs x {a.nrep} noise draws), noise {a.noise*100:.0f}% of peak, "
          f"unknown gain {gmin}-{gmax}x{', unknown shift +/-%g ms' % a.shift_ms if shift_s > 0 else ''}"
          f"{'; KNOWN (not fitted): ' + ', '.join(a.known) if a.known else ''}")
    print("errors in unit coordinates (1.0 = the whole design range); 'identified' = Laplace sd < 0.25 of the range\n")
    print(f"{'input':9s} {'median|err|':>11s} {'median sd':>10s} {'sd<0.25':>8s} {'|err|<2sd':>10s}   physical median error")
    for j, nm in enumerate(NAMES):
        if nm in a.known:
            print(f"{nm:9s} {'known':>11s}"); continue
        phys = (f"x{np.exp(np.median(np.abs(np.log(xh[:, j] / xt[:, j])))):.2f} (factor)" if ISLOG[j]
                else f"{np.median(np.abs(xh[:, j] - xt[:, j])):.3g} (absolute)")
        print(f"{nm:9s} {np.median(np.abs(err[:, j])):11.3f} {np.median(sd[:, j]):10.3f} {np.mean(sd[:, j] < 0.25):8.2f} "
              f"{np.mean(np.abs(err[:, j]) < 2 * sd[:, j]):10.2f}   {phys}")
    print(f"{'gain':9s} {np.median(np.abs(lgh - lgt)):11.3f} {np.median(sdg):10.3f}  (ln gain; ln 2 = 0.69)")
    print(f"\nmedian condition number of the (column-normalised) Fisher matrix: {np.median(cond):.0f}")
    allnames = NAMES + ["gain"] + (["shift"] if shift_s > 0 else [])
    ref = weak[0]; wal = np.array([w if w @ ref >= 0 else -w for w in weak]); wd = wal.mean(0); wd /= np.linalg.norm(wd)
    print("weakest direction (column-normalised Fisher matrix; the combination the waveform constrains least):")
    print("  " + "  ".join(f"{nm}:{c:+.2f}" for nm, c in zip(allnames, wd)))
    print("Reading guide: a large |component| for two inputs means they trade off against each other (a confound).")

    if a.fig:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(12, 7)); ax = ax.ravel()
        for j, nm in enumerate(NAMES):
            ax[j].errorbar(ut[:, j], uh[:, j], yerr=2 * np.minimum(sd[:, j], 1.0), fmt="o", ms=3, alpha=.5, elinewidth=.6)
            ax[j].plot([0, 1], [0, 1], "k--"); ax[j].set_ylim(-0.3, 1.3)
            ax[j].set_title(f"{nm}  (median sd {np.median(sd[:, j]):.2f} of range)"); ax[j].set_xlabel("true (unit range)"); ax[j].set_ylabel("recovered (bars: +/-2 sd, clipped at 1)")
        ax[5].plot(np.exp(lgt), np.exp(lgh), "o", ms=3, alpha=.5); ax[5].plot([gmin, gmax], [gmin, gmax], "k--")
        ax[5].set_title("gain (H stand-in)"); ax[5].set_xlabel("true"); ax[5].set_ylabel("recovered")
        fig.suptitle(f"Toy inversion from apex acceleration, noise {a.noise*100:.0f}% of peak, unknown gain")
        fig.tight_layout(); Path(a.fig).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.fig, dpi=150)
        print("figure:", a.fig)


if __name__ == "__main__":
    main()
