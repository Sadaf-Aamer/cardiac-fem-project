"""Variance-based (Sobol) sensitivity of the emulated apex acceleration to the five design inputs.
Outputs: the whole 0-100 ms waveform (generalised indices, variance summed over time), its log-amplitude, and its unit-norm shape.
Emulator trained on all runs. First-order S1 (Saltelli 2010) and total ST (Jansen 1999), bootstrap 95% intervals.
python notebooks/sobol_sens.py --root data/design"""
import argparse, numpy as np
from scipy.stats import qmc
from run_design import NAMES
from emulator import load_waveforms, Emulator
from run_design import to_unit

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/design"); ap.add_argument("--tw-ms", type=float, default=100.0)
ap.add_argument("--logn", type=int, default=12); ap.add_argument("--boot", type=int, default=200)
a = ap.parse_args()
runs, X, TG, Y = load_waveforms(a.root, tw_max=a.tw_ms / 1e3, verbose=False)
U = to_unit(X); D = len(NAMES)
em = Emulator().fit(U, Y)
S = qmc.Sobol(2 * D, scramble=True, seed=1).random_base2(a.logn)
A, B = S[:, :D], S[:, D:]
def outputs(u):
    y = em.predict(u); amp = np.linalg.norm(y, axis=1)
    return {"waveform": y, "log-amplitude": np.log(amp)[:, None], "shape (unit norm)": y / amp[:, None]}
fA, fB = outputs(A), outputs(B)
fAB = []
for i in range(D):
    ab = A.copy(); ab[:, i] = B[:, i]; fAB.append(outputs(ab))
def indices(idx):
    res = {}
    for k in fA:
        a_, b_ = fA[k][idx], fB[k][idx]
        var = np.var(np.vstack([a_, b_]), axis=0).sum()
        s1, st = [], []
        for i in range(D):
            ab = fAB[i][k][idx]
            s1.append(np.mean(b_ * (ab - a_), axis=0).sum() / var)
            st.append(0.5 * np.mean((a_ - ab) ** 2, axis=0).sum() / var)
        res[k] = (np.array(s1), np.array(st))
    return res
est = indices(slice(None))
rng = np.random.default_rng(0); n = len(A)
boots = [indices(rng.integers(0, n, n)) for _ in range(a.boot)]
print(f"emulator trained on {len(U)} runs; N = {n} base samples x {D+2}; window {a.tw_ms:.0f} ms\n")
for k in est:
    print(f"== {k}")
    print(f"{'input':9s} {'S1':>7s} {'95% CI':>16s}   {'ST':>7s} {'95% CI':>16s}")
    for i, nm in enumerate(NAMES):
        s1b = np.array([b[k][0][i] for b in boots]); stb = np.array([b[k][1][i] for b in boots])
        print(f"{nm:9s} {est[k][0][i]:7.3f} [{np.percentile(s1b,2.5):6.3f},{np.percentile(s1b,97.5):6.3f}]   {est[k][1][i]:7.3f} [{np.percentile(stb,2.5):6.3f},{np.percentile(stb,97.5):6.3f}]")
    print(f"sum S1 = {est[k][0].sum():.3f}\n")
