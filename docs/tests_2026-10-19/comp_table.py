import numpy as np
for T in (0, 5):
    D = {S: np.loadtxt(f"/tmp/dyn/comp_st{S}_ta{T}.csv", delimiter=",") for S in ("0.5", "1", "2")}
    print(f"Ta {T} kPa   p | compliance 0.5x 1x 2x (mL/kPa) | volume 0.5x 1x 2x (mL)")
    for p in (0.5, 1, 2, 3, 4, 5):
        c, v = [], []
        for S in D:
            i = int(np.argmin(abs(D[S][:, 0] - p))); c.append(D[S][i, 3]); v.append(D[S][i, 1])
        print(f"          {p:3.1f} | " + " ".join(f"{x:7.2f}" for x in c) + " | " + " ".join(f"{x:7.1f}" for x in v))
    print("  V strictly increasing with p:", {S: bool(np.all(np.diff(D[S][:, 1]) > 0)) for S in D})
