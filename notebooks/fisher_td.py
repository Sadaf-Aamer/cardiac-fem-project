# Local Fisher analysis: stiffness s (0 = demo, 1 = literature set), contraction duration TD, plus nuisance gain and time shift.
# Pre-registered (thresholds mine): "identifiable" if, with gain free and TD unknown (set D), sd(s) < 0.25 of the demo->literature span
# and |corr(s,TD)| < 0.9, at both base points, at 5% noise (of peak). Set E (adds time shift) reported the same way.
import numpy as np, sys
from scipy.signal import butter, sosfiltfilt
D = sys.argv[1] if len(sys.argv) > 1 else "data/sim"
NOISE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
T0, DT = 0.25, 0.001
TG = np.arange(0, 0.33, DT); N = len(TG); NEFF = 2 * 90 * 0.33      # band-limited: ~59 independent samples, not 330
def sig(tag):
    d = np.loadtxt(f"{D}/{tag}.csv", delimiter=",", comments="#"); t = d[:, 0] - T0
    sos = butter(2, [0.05, 90], btype="band", fs=1 / (d[1, 0] - d[0, 0]), output="sos")
    return np.interp(TG, t, sosfiltfilt(sos, d[:, 8]))
Y = {(s, td): sig(b if td == 0.40 else f"{b}_td{td:.2f}") for s, b in (("demo", "beat_demo"), ("lit", "beat_lit")) for td in (0.30, 0.40, 0.50)}
SETS = {"A  s only": ["s"], "B  s, TD": ["s", "TD"], "C  s, gain": ["s", "lng"],
        "D  s, TD, gain": ["s", "TD", "lng"], "E  s, TD, gain, shift": ["s", "TD", "lng", "tau"]}
UNIT = {"s": 1.0, "TD": 1e3, "lng": 1.0, "tau": 1e3}     # report TD and shift in ms
print(f"noise {NOISE*100:.0f}% of peak, n_eff {NEFF:.0f} of {N} samples; sd(s) in fractions of the demo->literature span\n")
res = {}
for base in ("demo", "lit"):
    y = Y[(base, 0.40)]; sg = NOISE * np.abs(y).max()
    c = {"s": Y[("lit", 0.40)] - Y[("demo", 0.40)], "TD": (Y[(base, 0.50)] - Y[(base, 0.30)]) / 0.20,
         "lng": y, "tau": -np.gradient(y, DT)}
    print(f"--- base point: {base} stiffness, TD 0.40 ---")
    for nm, names in SETS.items():
        J = np.column_stack([c[n] for n in names])
        if (np.linalg.norm(J, axis=0) == 0).any(): print(f"{nm:24s} a column is all zero (identical runs?)"); continue
        F = J.T @ J / sg**2 * NEFF / N
        cond = np.linalg.cond(J / np.linalg.norm(J, axis=0))
        try: C = np.linalg.inv(F)
        except np.linalg.LinAlgError: print(f"{nm:24s} singular"); continue
        sd = np.sqrt(np.diag(C)); out = f"{nm:24s} sd(s)={sd[0]:.3f}"
        if "TD" in names:
            i = names.index("TD"); out += f"  sd(TD)={sd[i]*UNIT['TD']:.1f} ms  corr(s,TD)={C[0,i]/(sd[0]*sd[i]):+.2f}"; res[(base, nm)] = (sd[0], C[0, i] / (sd[0] * sd[i]))
        if "tau" in names: out += f"  sd(shift)={sd[names.index('tau')]*UNIT['tau']:.1f} ms"
        print(out + f"  cond={cond:.0f}")
    print()
for nm in ("D  s, TD, gain", "E  s, TD, gain, shift"):
    ok = all(res.get((b, nm), (9, 1))[0] < 0.25 and abs(res.get((b, nm), (9, 1))[1]) < 0.9 for b in ("demo", "lit"))
    print(f"{nm}: {'IDENTIFIABLE' if ok else 'NOT identifiable'} by the criterion")
print("\nsd scales linearly with the noise level: rerun with a second argument, e.g. 0.02 or 0.10.")
