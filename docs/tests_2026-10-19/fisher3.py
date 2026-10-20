import numpy as np
D = "/tmp/dyn/"
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def load(k):
    d = np.loadtxt(f"{D}{k}_apex.csv", delimiter=","); return d[:, 1], d[:, 2]
R = {k: load(k) for k in tags}
n = len(R["c_st1"][0]); l2 = np.log(2.0); z = np.zeros(n)
u1, a1 = R["c_st1"]
Ju = np.c_[(R["c_st2"][0] - R["c_st0.5"][0]) / (2*l2), (R["c_eta200"][0] - R["c_eta50"][0]) / (2*l2)]
Ja = np.c_[(R["c_st2"][1] - R["c_st0.5"][1]) / (2*l2), (R["c_eta200"][1] - R["c_eta50"][1]) / (2*l2)]
def rep(name, J, w):
    C = np.linalg.inv(J.T @ (J * w[:, None])); sd = np.sqrt(np.diag(C))
    print(f"  {name:24s} sd(ln s)={sd[0]:.3f} sd(ln eta)={sd[1]:.3f} corr={C[0,1]/sd[0]/sd[1]:+.2f}")
for eps in (0.03, 0.10):
    wu = np.full(n, 1/(eps*np.max(np.abs(u1)))**2); wa = np.full(n, 1/(eps*np.max(np.abs(a1)))**2)
    print(f"noise {eps:.0%} of each channel's peak")
    rep("A  u,a  no gain", np.r_[Ju, Ja], np.r_[wu, wa])
    rep("B  a only, one gain", np.c_[Ja, a1], wa)
    rep("C  u,a  two gains", np.r_[np.c_[Ju, u1, z], np.c_[Ja, z, a1]], np.r_[wu, wa])
    rep("D  a only, no gain", Ja, wa)
