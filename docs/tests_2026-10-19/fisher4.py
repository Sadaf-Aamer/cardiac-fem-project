import numpy as np
D = "/tmp/dyn/"
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def load(k):
    d = np.loadtxt(f"{D}{k}_apex.csv", delimiter=","); return d[:, 0], d[:, 1], d[:, 2]
R = {k: load(k) for k in tags}
t = R["c_st1"][0]; n = len(t); l2 = np.log(2.0)
u1, a1 = R["c_st1"][1], R["c_st1"][2]
Ju = np.c_[(R["c_st2"][1] - R["c_st0.5"][1]) / (2*l2), (R["c_eta200"][1] - R["c_eta50"][1]) / (2*l2)]
Ja = np.c_[(R["c_st2"][2] - R["c_st0.5"][2]) / (2*l2), (R["c_eta200"][2] - R["c_eta50"][2]) / (2*l2)]
def cov(sig, tc):
    return sig**2 * (np.eye(n) if tc == 0 else np.exp(-np.abs(t[:, None] - t[None, :]) / tc))
def fisher(blocks):
    return sum(J.T @ np.linalg.solve(S, J) for J, S in blocks)
def rep(name, F):
    C = np.linalg.inv(F); sd = np.sqrt(np.diag(C))
    print(f"    {name:22s} sd(ln s)={sd[0]:.3f} sd(ln eta)={sd[1]:.3f} corr={C[0,1]/sd[0]/sd[1]:+.2f}")
for eps in (0.03, 0.10):
    for tc in (0, 0.005, 0.010, 0.020):
        su, sa = eps*np.max(np.abs(u1)), eps*np.max(np.abs(a1))
        Su, Sa = cov(su, tc), cov(sa, tc)
        print(f"noise {eps:.0%}, correlation time {tc*1e3:.0f} ms")
        rep("A  u,a  no gain", fisher([(Ju, Su), (Ja, Sa)]))
        rep("B  a, one gain", fisher([(np.c_[Ja, a1], Sa)]))
        rep("D  a only, no gain", fisher([(Ja, Sa)]))
