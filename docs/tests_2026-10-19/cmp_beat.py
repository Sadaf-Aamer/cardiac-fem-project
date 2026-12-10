import sys
import numpy as np
names = {0: "PRELOAD", 1: "IVC", 2: "EJECTION", 3: "IVR", 4: "FILLING"}
for tag in sys.argv[1:]:
    d = np.loadtxt(f"/tmp/dyn/{tag}.csv", delimiter=",")
    t, ph, V, P, Pc, Q, Ta, ux, ax = [d[:, i] for i in range(9)]
    idx = np.r_[0, np.nonzero(np.diff(ph))[0] + 1, len(ph)]
    print(f"\n{tag}: {len(t)} steps, halved steps {int(d[:, 10].sum())}")
    for a, b in zip(idx[:-1], idx[1:]):
        print(f"  {names[int(ph[a])]:9s} t={t[a]*1e3:5.0f}-{t[b-1]*1e3:5.0f} ms  V {V[a]:7.2f}->{V[b-1]:7.2f} mL (range {np.ptp(V[a:b]):6.3f})"
              f"  Pmax {P[a:b].max():6.2f} kPa  |a|max {np.abs(ax[a:b]).max():6.1f} m/s2")
    pre = ph == 0
    if pre.any() and (ph == 2).any():
        edv, esv = V[pre][-1], V[ph == 2][-1]
        print(f"  EDV {edv:.1f} mL, ESV {esv:.1f} mL, SV {edv-esv:.1f} mL, EF {100*(edv-esv)/edv:.0f}%, Ppeak {P.max():.2f} kPa = {P.max()*7.5006:.0f} mmHg")
    m = (t > 0.23) & (t <= 0.25)
    print(f"  settling before systole (230-250 ms): rms a {np.sqrt(np.mean(ax[m]**2)):.3f} m/s2")
    for a in idx[1:-1]:
        w = np.abs(t - t[a]) <= 0.010
        print(f"  event {names[int(ph[a])]:9s} at {t[a]*1e3:4.0f} ms: peak |a| within +/-10 ms = {np.abs(ax[w]).max():7.2f} m/s2")
