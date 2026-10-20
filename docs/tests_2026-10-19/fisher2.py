import numpy as np
D = "/tmp/dyn/"
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def load(k):
    d = np.loadtxt(f"{D}{k}_apex.csv", delimiter=",")
    return d[:, 1], d[:, 2]
R = {k: load(k) for k in tags}
n = len(R["c_st1"][0])
def vec(k, norm):
    u, a = R[k]
    if norm: u, a = u / np.max(np.abs(u)), a / np.max(np.abs(a))
    return np.r_[u, a]
l2 = np.log(2.0)
for norm in (False, True):
    G = {k: vec(k, norm) for k in tags}
    J = np.c_[(G["c_st2"] - G["c_st0.5"]) / (2*l2), (G["c_eta200"] - G["c_eta50"]) / (2*l2)]
    ref = vec("c_st1", norm); su, sa = np.max(np.abs(ref[:n])), np.max(np.abs(ref[n:]))
    for eps in (0.03, 0.10):
        w = np.r_[np.full(n, 1/(eps*su)**2), np.full(n, 1/(eps*sa)**2)]
        C = np.linalg.inv(J.T @ (J * w[:, None])); sd = np.sqrt(np.diag(C))
        print("shape-only" if norm else "raw       ", f"eps={eps:.0%} sd(ln s)={sd[0]:.3f} sd(ln eta)={sd[1]:.3f} corr={C[0,1]/sd[0]/sd[1]:+.2f}")
