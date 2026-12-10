import numpy as np, sys
from scipy.signal import butter, sosfiltfilt, find_peaks
D = sys.argv[1] if len(sys.argv) > 1 else "data/sim"
T0 = 0.25
def feat(tag):
    d = np.loadtxt(f"{D}/{tag}.csv", delimiter=",", comments="#"); t, a = d[:, 0] - T0, d[:, 8]
    sos = butter(2, [0.05, 90], btype="band", fs=1 / (d[1, 0] - d[0, 0]), output="sos"); h = sosfiltfilt(sos, a)
    m = (t >= 0) & (t <= 0.10); tt, hh = t[m], h[m]
    v, _ = find_peaks(-hh, prominence=0.05 * np.abs(hh).max()); p, _ = find_peaks(hh, prominence=0.05 * np.abs(hh).max())
    return dict(trough=tt[v[0]] * 1e3 if len(v) else np.nan, peak=tt[p[0]] * 1e3 if len(p) else np.nan, amp=np.abs(hh).max())
G = {}
for s, base in (("demo", "beat_demo"), ("lit", "beat_lit")):
    for td in ("0.30", "0.40", "0.50"):
        G[(s, td)] = feat(base if td == "0.40" else f"{base}_td{td}")
for k, v in G.items(): print(k, {a: round(b, 2) for a, b in v.items()})
print()
for f in ("trough", "peak", "amp"):
    stiff = abs(G[("lit", "0.40")][f] - G[("demo", "0.40")][f])
    rate = {s: abs(G[(s, "0.50")][f] - G[(s, "0.30")][f]) for s in ("demo", "lit")}
    ratio = {s: rate[s] / stiff if stiff else np.inf for s in rate}
    verdict = "CONFOUNDED" if all(r >= 0.5 for r in ratio.values()) else "SEPARABLE" if all(r < 0.25 for r in ratio.values()) else "MIXED"
    print(f"{f:7s} stiffness effect {stiff:.2f}, rate effect demo {rate['demo']:.2f} lit {rate['lit']:.2f}, ratios {ratio['demo']:.2f}/{ratio['lit']:.2f}  {verdict}")
