import numpy as np
for tag in ("dynphys_demo", "dynphys_lit"):
    d = np.loadtxt(f"/tmp/dyn/{tag}_apex.csv", delimiter=",")
    t, u, a = d[:, 0] * 1e3, d[:, 1] * 1e3, d[:, 2]          # ms, mm, m/s2
    pk = np.abs(u).max(); ipk = np.abs(u).argmax()
    last = t >= t[-1] - 10
    print(f"\n{tag}: steps {len(t)}, peak |ux| {pk:.2f} mm at {t[ipk]:.0f} ms")
    for tt in (10, 25, 50, 60, 80, 100):
        i = np.argmin(abs(t - tt)); print(f"  t={t[i]:5.0f} ms  ux={u[i]:8.3f} mm  a={a[i]:9.2f} m/s2")
    print(f"  last 10 ms: ux change {np.ptp(u[last]):.3f} mm = {100*np.ptp(u[last])/pk:.1f}% of peak; a rms {np.sqrt(np.mean(a[last]**2)):.2f} m/s2; peak |a| overall {np.abs(a).max():.1f} m/s2")
