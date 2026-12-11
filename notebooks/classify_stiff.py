"""Healthy-vs-stiff classification from the toy inversion. 'Soft' = bottom third and 'stiff' = top third of the STIFF_A (log) design range;
the middle third is left out of the score. Held-out (5-fold) emulator, unknown gain, noise as given.
python notebooks/classify_stiff.py --root data/design --noise 0.05 --nrep 3"""
import argparse, numpy as np
from run_design import NAMES, to_unit
from emulator import load_waveforms, cv_emulators, DT
from invert_toy import make_data, fit_one, laplace

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/design"); ap.add_argument("--noise", type=float, default=0.05)
ap.add_argument("--nrep", type=int, default=3); ap.add_argument("--tw-ms", type=float, default=100.0)
ap.add_argument("--starts", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
runs, X, TG, Y = load_waveforms(a.root, tw_max=a.tw_ms / 1e3, verbose=False)
U = to_unit(X)
ut, uh, sdv = [], [], []
for em, test in cv_emulators(U, Y, 5):
    for i in test:
        for _ in range(a.nrep):
            g = np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
            yd, sigma = make_data(Y[i], TG, a.noise, rng, g, 0.0)
            r, free, pf = fit_one(em, TG, yd, sigma, rng, a.starts, (0.25, 4.0), 0.0)
            sd, _, _ = laplace(r.jac, 2 * 90.0 * len(TG) * DT, len(TG))
            ut.append(U[i]); uh.append(pf[:len(NAMES)]); sdv.append(sd[:len(NAMES)])
ut, uh, sdv = map(np.array, (ut, uh, sdv))

def auc(score, lab):                              # P(score of a positive > score of a negative), ties count half
    p, n = score[lab == 1], score[lab == 0]
    return (np.mean(p[:, None] > n[None, :]) + 0.5 * np.mean(p[:, None] == n[None, :]))

print(f"{len(ut)} inversions, noise {a.noise*100:.0f}%, window {a.tw_ms:.0f} ms")
j = NAMES.index("STIFF_A")
lo, hi = np.quantile(ut[:, j], [1 / 3, 2 / 3])
keep = (ut[:, j] <= lo) | (ut[:, j] >= hi); lab = (ut[:, j] >= hi).astype(int)
print(f"soft = STIFF_A unit <= {lo:.2f}, stiff = >= {hi:.2f}; {int(keep.sum())} of {len(ut)} inversions scored ({int(lab[keep].sum())} stiff)\n")
print("AUC of the recovered value for telling stiff from soft (0.5 = chance, 1 = perfect):")
for k, nm in enumerate(NAMES):
    print(f"  {nm:9s} {auc(uh[keep, k], lab[keep]):.3f}")
thr = 0.5 * (lo + hi)
pred = (uh[:, j] >= thr).astype(int)
acc = np.mean(pred[keep] == lab[keep])
tp = np.mean(pred[keep][lab[keep] == 1] == 1); tn = np.mean(pred[keep][lab[keep] == 0] == 0)
print(f"\nSTIFF_A threshold {thr:.2f} (unit range): accuracy {acc:.3f}, sensitivity {tp:.3f}, specificity {tn:.3f}")
z = (uh[:, j] - thr) / np.maximum(sdv[:, j], 1e-9)
conf = np.abs(z) > 2
print(f"confident calls (estimate more than 2 sd from the threshold): {np.mean(conf[keep]):.2f} of scored cases; accuracy among them {np.mean(pred[keep & conf] == lab[keep & conf]):.3f}")
