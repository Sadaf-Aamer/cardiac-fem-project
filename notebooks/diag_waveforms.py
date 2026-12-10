"""Why is the waveform emulator poor?  Three quick checks on the finished design runs.

  1. Overlay figure: all filtered waveforms coloured by one input (default TD), to see whether events shift in time.
  2. Sweep: cross-validated waveform error vs extra low-pass cutoff and window length (PCA+GP, as in emulator.py),
     each against its own mean-waveform baseline.
  3. Feature emulators: GP on a few scalar features (peak, time of peak, trough, RMS). Reports cross-validated R^2
     (1 = perfect, 0 = no better than predicting the mean).

Usage (inside the container, in the venv that has scikit-learn):
    /tmp/emu/bin/python notebooks/diag_waveforms.py --root data/design --fig docs/figures/fig12_diag.png
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from run_design import NAMES, to_unit
from emulator import load_waveforms, cv_emulators, _gp, DT


def lowpass(Y, fc):
    if fc is None:
        return Y
    sos = butter(2, fc, btype="low", fs=1 / DT, output="sos")
    return sosfiltfilt(sos, Y, axis=1)


def cv_wave(U, Y, folds=5):
    pred, base = np.zeros_like(Y), np.zeros_like(Y)
    for em, test in cv_emulators(U, Y, folds):
        pred[test] = em.predict(U[test])
        train = np.setdiff1d(np.arange(len(U)), test)
        base[test] = Y[train].mean(0)
    nrm = np.linalg.norm(Y, axis=1)
    return np.median(np.linalg.norm(pred - Y, axis=1) / nrm), np.median(np.linalg.norm(base - Y, axis=1) / nrm)


def features(TG, Y):
    ip, im = Y.argmax(1), Y.argmin(1)
    return {
        "peak (m/s2)": Y.max(1),
        "time of peak (ms)": TG[ip] * 1e3,
        "trough (m/s2)": Y.min(1),
        "time of trough (ms)": TG[im] * 1e3,
        "RMS (m/s2)": np.sqrt((Y ** 2).mean(1)),
    }


def cv_feature_r2(U, f, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(U))
    pred = np.zeros_like(f)
    for test in np.array_split(idx, min(folds, len(U))):
        tr = np.setdiff1d(np.arange(len(U)), test)
        pred[test] = _gp(U[tr], f[tr]).predict(U[test])
    return 1 - np.sum((pred - f) ** 2) / np.sum((f - f.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/design")
    ap.add_argument("--color", default="TD", choices=NAMES)
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()

    runs, X, TG, Y = load_waveforms(a.root)
    U = to_unit(X)
    n = len(U)

    print("\n[2] waveform emulator error (median relative L2, CV) by extra low-pass and window length")
    print("    lowpass   window   emulator   baseline   gain")
    for fc in (None, 40, 25, 15):
        for w in (len(TG), 200, 150):
            w = min(w, len(TG))
            Yw = lowpass(Y, fc)[:, :w]
            e, b = cv_wave(U, Yw)
            print(f"    {'90 Hz' if fc is None else str(fc) + ' Hz':>7s}   {w:4d} ms   {e:8.3f}   {b:8.3f}   {b / e:4.2f}x")

    print("\n[3] feature emulators, cross-validated R^2 (1 = perfect, 0 = no better than the mean)")
    for nm, f in features(TG, Y).items():
        print(f"    {nm:22s} R2 = {cv_feature_r2(U, f):6.2f}")

    if a.fig:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        j = NAMES.index(a.color)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        order = np.argsort(U[:, j])
        cm = plt.get_cmap("viridis")
        for i in order:
            ax[0].plot(TG * 1e3, Y[i], c=cm(U[i, j]), lw=0.8)
        ax[0].set(xlabel="time after onset (ms)", ylabel="apex a (m/s$^2$)", title=f"{n} runs, coloured by {a.color} (unit coordinates)")
        sm = plt.cm.ScalarMappable(cmap=cm); fig.colorbar(sm, ax=ax[0])
        F = features(TG, Y)
        sc = ax[1].scatter(F["time of peak (ms)"], F["peak (m/s2)"], c=U[:, j], cmap=cm)
        ax[1].set(xlabel="time of peak (ms)", ylabel="peak (m/s$^2$)", title="peak feature")
        fig.tight_layout(); Path(a.fig).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.fig, dpi=150)
        print("figure:", a.fig)


if __name__ == "__main__":
    main()
