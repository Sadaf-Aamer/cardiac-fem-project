"""Event-aligned emulator: warp each run's time axis so its valve events (ejection start, IVR start, filling start) line up,
emulate the aligned waveform (shape PCA+GP, log-amplitude GP, as in emulator.py) AND the event times (GP), then un-warp.

diag_events.py showed the event times are smooth in the inputs (cross-validated R^2 0.8 to 1.0), so they are emulable;
the plain waveform emulator fails probably because events move by up to ~100 ms between runs.

    /tmp/emu/bin/python notebooks/emulator_aligned.py --root data/design
Reports cross-validated error in PHYSICAL time (same metric and window as emulator.py) for
  - the aligned emulator (predicted events),
  - the oracle (true events: what you would get if timing were known exactly),
  - the mean-waveform baseline.
"""
import argparse, pickle
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from run_design import NAMES, to_unit
from emulator import T0, DT, BAND, Emulator, _gp

MARGIN = 0.005

def load(root):
    root = Path(root)
    des = np.loadtxt(root / "design.csv", delimiter=",", skiprows=1)
    runs, X, T, A, K = [], [], [], [], []
    for r, x in zip(des[:, 0].astype(int), des[:, 1:]):
        f = root / f"run_{r:03d}.csv"
        if not f.exists(): continue
        d = np.loadtxt(f, delimiter=",", comments="#")
        t, ph = d[:, 0], d[:, 1]
        if not all((ph == k).any() for k in (2, 3, 4)): continue
        e = [t[np.nonzero(ph == k)[0][0]] - T0 for k in (2, 3, 4)]
        sos = butter(2, BAND, btype="band", fs=1 / (t[1] - t[0]), output="sos")
        runs.append(r); X.append(x); T.append(t - T0); A.append(sosfiltfilt(sos, d[:, 8]))
        K.append([0.0, e[0], e[1], e[2] - MARGIN])
    return np.array(runs), np.array(X), T, A, np.array(K)

def to_aligned(T, A, K, Kref, grid):
    """aligned waveform on the reference grid"""
    return np.array([np.interp(np.interp(grid, Kref, k), t, a) for t, a, k in zip(T, A, K)])

def from_aligned(Aw, K, Kref, grid, s):
    out = np.zeros((len(Aw), len(s)))
    for i, (aw, k) in enumerate(zip(Aw, K)):
        out[i] = np.interp(np.interp(s, k, Kref), grid, aw)      # tau(s) from this run's knots, then read aligned waveform
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/design"); ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    runs, X, T, A, K = load(a.root)
    U, n = to_unit(X), len(X)
    tw = K[:, 3].min()
    s = np.arange(int(np.floor(tw / DT + 1e-9))) * DT                                  # physical window, as in emulator.py
    Y = np.array([np.interp(s, t, a_) for t, a_ in zip(T, A)])
    Kref = K.mean(0); grid = np.arange(0, Kref[3], DT)
    Aw = to_aligned(T, A, K, Kref, grid)
    print(f"{n} runs; physical window {len(s)*DT*1e3:.0f} ms; reference events (ms): "
          + ", ".join(f"{k*1e3:.0f}" for k in Kref[1:]))
    # sanity: aligned waveforms should be more alike than raw ones
    sp_raw, sp_al = np.linalg.norm(Y - Y.mean(0), axis=1).mean(), np.linalg.norm(Aw - Aw.mean(0), axis=1).mean()
    print(f"spread about the mean waveform: raw {sp_raw:.3g}, aligned {sp_al:.3g}  (smaller = events were the main variation)")

    idx = np.random.default_rng(0).permutation(n)
    pred, orac, base = np.zeros_like(Y), np.zeros_like(Y), np.zeros_like(Y); Kp = np.zeros_like(K)
    for test in np.array_split(idx, min(a.folds, n)):
        tr = np.setdiff1d(np.arange(n), test)
        em = Emulator().fit(U[tr], Aw[tr])
        Awp = em.predict(U[test])
        for j in (1, 2, 3):                                                           # event times: GP on durations keeps them ordered
            pass
        dur_tr = np.diff(K[tr], axis=1)                                               # 3 segment durations
        dp = np.column_stack([_gp(U[tr], np.log(dur_tr[:, j])).predict(U[test]) for j in range(3)])
        Kp[test] = np.column_stack([np.zeros(len(test)), np.cumsum(np.exp(dp), axis=1)])
        pred[test] = from_aligned(Awp, Kp[test], Kref, grid, s)
        orac[test] = from_aligned(Awp, K[test], Kref, grid, s)
        base[test] = Y[tr].mean(0)
    nrm = np.linalg.norm(Y, axis=1)
    rel = lambda P: np.linalg.norm(P - Y, axis=1) / nrm
    print("\ncross-validated relative L2 error in physical time (median / 90th pct)")
    for nm, P in (("aligned emulator", pred), ("oracle events   ", orac), ("mean baseline   ", base)):
        r = rel(P); print(f"  {nm}: {np.median(r):.3f} / {np.percentile(r, 90):.3f}")
    print("event-time error (ms, median |pred - true|): " + ", ".join(
        f"{n_}: {np.median(np.abs(Kp[:, j] - K[:, j]))*1e3:.1f}" for j, n_ in ((1, 'ejection start'), (2, 'IVR start'), (3, 'filling start'))))
    em = Emulator().fit(U, Aw)
    dur = np.diff(K, axis=1)
    models = [_gp(U, np.log(dur[:, j])) for j in range(3)]
    with open(Path(a.root) / "emulator_aligned.pkl", "wb") as f:
        pickle.dump(dict(em=em, ev_models=models, Kref=Kref, grid=grid, names=NAMES), f)
    print("saved", Path(a.root) / "emulator_aligned.pkl")

if __name__ == "__main__": main()
