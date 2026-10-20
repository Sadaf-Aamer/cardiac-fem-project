import numpy as np
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def feat(tag):
    d = np.loadtxt(f"/tmp/dyn/{tag}_apex.csv", delimiter=",")
    t, u, a = d[:, 0], d[:, 1] * 1e3, d[:, 2]
    k = np.argmax(np.abs(u)); j = np.argmax(np.abs(a))
    return {"u_pk_mm": u[k], "t_u_pk_ms": t[k] * 1e3, "a_pk": a[j], "t_a_pk_ms": t[j] * 1e3, "u_end_mm": u[-1], "a_rms": float(np.sqrt(np.mean(a**2)))}
F = {k: feat(k) for k in tags}
keys = list(F["c_st1"])
print("%-10s" % "" + "".join("%11s" % k[2:] for k in tags))
for n in keys:
    print("%-10s" % n[:10] + "".join("%11.4g" % F[k][n] for k in tags))
print("\nfeature     stiff ratio (st2/st0.5)  damp ratio (eta200/eta50)   dominant")
for n in keys:
    s, d = F["c_st2"][n] / F["c_st0.5"][n], F["c_eta200"][n] / F["c_eta50"][n]
    ls, ld = abs(np.log(s)), abs(np.log(d))
    print("%-10s %14.3f %22.3f   %s" % (n[:10], s, d, "stiffness" if ls > 3 * ld else ("damping" if ld > 3 * ls else "mixed")))
