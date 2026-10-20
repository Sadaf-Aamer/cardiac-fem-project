import numpy as np
tags = ["d_st0.5", "d_st1", "d_st2", "d_eta50", "d_eta200"]
def peak(t, y, lo, hi, sign):
    m = (t >= lo) & (t <= hi)
    tt, yy = t[m], sign * y[m]
    k = int(np.argmax(yy))
    if k in (0, len(yy) - 1):
        return np.nan, np.nan, True
    d = yy[k-1] - 2*yy[k] + yy[k+1]
    off = 0.5 * (yy[k-1] - yy[k+1]) / d if d != 0 else 0.0
    return (tt[k] + off * (tt[1] - tt[0])) * 1e3, sign * (yy[k] - 0.25 * (yy[k-1] - yy[k+1]) * off), False
def feat(tag):
    d = np.loadtxt(f"/tmp/dyn/{tag}_apex.csv", delimiter=",")
    t, u, a = d[:, 0], d[:, 1] * 1e3, d[:, 2]
    tu, uu, eu = peak(t, u, 0.004, 0.060, -1)
    ta, aa, ea = peak(t, a, 0.004, 0.060, -1)
    m = t >= 0.015
    y = a[m] - a[m].mean(); n = 8 * len(y)
    f = np.fft.rfftfreq(n, t[1] - t[0])
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
    k = 1 + int(np.argmax(S[1:]))
    d2 = S[k-1] - 2*S[k] + S[k+1]
    fd = f[k] + (0.5 * (S[k-1] - S[k+1]) / d2 if d2 != 0 else 0.0) * (f[1] - f[0])
    return {"u_pk_mm": uu, "t_u_pk_ms": tu, "a_pk": aa, "t_a_pk_ms": ta, "f_dom_Hz": fd, "edge_flag": float(eu or ea)}
F = {k: feat(k) for k in tags}
keys = list(F["d_st1"])
print("%-10s" % "" + "".join("%11s" % k[2:] for k in tags))
for n in keys:
    print("%-10s" % n[:10] + "".join("%11.4g" % F[k][n] for k in tags))
print("\nfeature     stiff ratio  damp ratio   dominant")
for n in keys[:-1]:
    s, d = F["d_st2"][n] / F["d_st0.5"][n], F["d_eta200"][n] / F["d_eta50"][n]
    if not (np.isfinite(s) and np.isfinite(d) and s > 0 and d > 0):
        print("%-10s %11s %11s   invalid" % (n[:10], s, d)); continue
    ls, ld = abs(np.log(s)), abs(np.log(d))
    print("%-10s %11.3f %11.3f   %s" % (n[:10], s, d, "stiffness" if ls > 3 * ld else ("damping" if ld > 3 * ls else "mixed")))
print("\nf_dom spread across the three stiffness cases (Hz): %.2f" % (F["d_st2"]["f_dom_Hz"] - F["d_st0.5"]["f_dom_Hz"]))
