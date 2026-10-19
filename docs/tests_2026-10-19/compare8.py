import numpy as np
def feat(tag):
    d = np.loadtxt(tag + ".csv", delimiter=",")
    t, u, a = d[:, 0], d[:, 2], d[:, 3]
    i = next((k for k in range(1, len(u) - 1) if u[k] >= u[k-1] and u[k] > u[k+1]), None)
    return {"steps": len(t), "ok": float(d[:, 4].all()),
            "t_pk_u_ms": t[i] * 1e3 if i is not None else np.nan,
            "u_pk_mm": u[i] * 1e3 if i is not None else np.nan,
            "a_max": a.max(), "t_a_max_ms": t[a.argmax()] * 1e3, "u_end_mm": u[-1] * 1e3}
tags = ["st0.5", "st1", "st2", "eta50", "eta200"]
F = {k: feat(k) for k in tags}
keys = list(F["st1"])
print("%-11s" % "" + "".join("%11s" % k for k in tags))
for n in keys:
    print("%-11s" % n[:11] + "".join("%11.4g" % F[k][n] for k in tags))
print("\nfeature      stiff(st2/st0.5)  damp(eta200/eta50)")
for n in keys[2:]:
    s, d = F["st2"][n] / F["st0.5"][n], F["eta200"][n] / F["eta50"][n]
    print("%-11s %12.3f %16.3f" % (n[:11], s, d))
