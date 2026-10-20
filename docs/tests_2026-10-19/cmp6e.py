import numpy as np
def load(tag):
    d = np.loadtxt(f"/tmp/dyn/{tag}_apex.csv", delimiter=",")
    t = np.r_[0.0, d[:, 0]]; u = np.r_[0.0, d[:, 1]]; a = np.r_[0.0, d[:, 2]]
    dt = t[1] - t[0]
    fd = np.full_like(u, np.nan); fd[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dt**2
    return {round(x, 6): (uu, aa, ff) for x, uu, aa, ff in zip(t, u, a, fd)}
R = {s: [load(f"{s}_{x}") for x in ("0.002", "0.001", "0.0005")] for s in ("a", "s")}
ts = [t for t in sorted(set.intersection(*[set(r) for s in R for r in R[s]])) if 0.0095 <= t <= 0.0385]
for s, lab in (("a", "unshifted"), ("s", "shift 0.4")):
    b, c = R[s][1], R[s][2]
    out = [100 * max(abs(b[t][i] - c[t][i]) for t in ts) / max(abs(c[t][i]) for t in ts) for i in range(3)]
    sc = 100 * max(abs(c[t][1] - c[t][2]) for t in ts) / max(abs(c[t][1]) for t in ts)
    print(f"{lab:10s} 1ms-vs-0.5ms worst (% of peak): ux {out[0]:.1f}  a_pulse {out[1]:.1f}  a_fd {out[2]:.1f} | 0.5ms a_pulse vs a_fd: {sc:.1f}%")
print("\n t(ms)  ux_unsh   ux_sh | a_pulse_unsh a_fd_unsh | a_pulse_sh a_fd_sh   (0.5 ms runs)")
for t in ts:
    if round(t * 1000) % 4 == 0:
        a, s = R["a"][2][t], R["s"][2][t]
        print(f"{t*1e3:5.0f} {a[0]*1e3:8.3f} {s[0]*1e3:8.3f} | {a[1]:11.2f} {a[2]:9.2f} | {s[1]:10.2f} {s[2]:8.2f}")
