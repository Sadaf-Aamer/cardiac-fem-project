import numpy as np
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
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
    tu, uu, eu = peak(t, u, 0.008, 0.060, -1)       # most negative apex displacement
    ta, aa, ea = peak(t, a, 0.008, 0.060, -1)       # most negative acceleration in the same window
    m = t >= 0.015
    y = a[m] - a[m].mean(); f = np.fft.rfftfreq(len(y), t[1] - t[0])
    fd = f[1:][np.argmax(np.abs(np.fft.rfft(y))[1:])]
    return {"u_pk_mm": uu, "t_u_pk_ms": tu, "a_pk": aa, "t_a_pk_ms": ta, "f_dom_Hz": fd,
            "edge_flag": float(eu or ea)}
F = {k: feat(k) for k in tags}
keys = list(F["c_st1"])
print("%-10s" % "" + "".join("%11s" % k[2:] for k in tags))
for n in keys:
    print("%-10s" % n[:10] + "".join("%11.4g" % F[k][n] for k in tags))
print("\nfeature     stiff ratio  damp ratio   dominant")
for n in keys[:-1]:
    s, d = F["c_st2"][n] / F["c_st0.5"][n], F["c_eta200"][n] / F["c_eta50"][n]
    if not (np.isfinite(s) and np.isfinite(d) and s > 0 and d > 0):
        print("%-10s %11s %11s   invalid" % (n[:10], s, d)); continue
    ls, ld = abs(np.log(s)), abs(np.log(d))
    print("%-10s %11.3f %11.3f   %s" % (n[:10], s, d, "stiffness" if ls > 3 * ld else ("damping" if ld > 3 * ls else "mixed")))
