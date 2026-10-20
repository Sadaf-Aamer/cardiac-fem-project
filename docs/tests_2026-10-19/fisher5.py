import numpy as np
D = "/tmp/dyn/"
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def load(k):
    d = np.loadtxt(f"{D}{k}_apex.csv", delimiter=","); return d[:, 0], d[:, 1], d[:, 2]
R = {k: load(k) for k in tags}
t = R["c_st1"][0]; l2 = np.log(2.0)
u1, a1 = R["c_st1"][1], R["c_st1"][2]
Ju = np.c_[(R["c_st2"][1] - R["c_st0.5"][1]) / (2*l2), (R["c_eta200"][1] - R["c_eta50"][1]) / (2*l2)]
Ja = np.c_[(R["c_st2"][2] - R["c_st0.5"][2]) / (2*l2), (R["c_eta200"][2] - R["c_eta50"][2]) / (2*l2)]
eps = 0.03; su, sa = eps*np.max(np.abs(u1)), eps*np.max(np.abs(a1))
def cov(tt, sig, tc):
    return sig**2 * (np.eye(len(tt)) if tc == 0 else np.exp(-np.abs(tt[:, None] - tt[None, :]) / tc))
def sd(blocks):
    F = sum(J.T @ np.linalg.solve(S, J) for J, S in blocks)
    return np.sqrt(np.diag(np.linalg.inv(F)))
print("noise 3% of full-record peak; rows keep samples with t >= t0")
print("  t0(ms)  nsamp | white: A    B    D   | tc=10ms: A    B    D     (sd of ln s)")
for t0 in (0.0, 0.005, 0.010, 0.020, 0.030):
    m = t >= t0 - 1e-9; tt = t[m]
    out = []
    for tc in (0, 0.010):
        Su, Sa = cov(tt, su, tc), cov(tt, sa, tc)
        A = sd([(Ju[m], Su), (Ja[m], Sa)])[0]
        B = sd([(np.c_[Ja[m], a1[m]], Sa)])[0]
        Dd = sd([(Ja[m], Sa)])[0]
        out.append((A, B, Dd))
    print(f"  {t0*1e3:5.0f}  {m.sum():5d} | {out[0][0]:.3f} {out[0][1]:.3f} {out[0][2]:.3f} | {out[1][0]:.3f} {out[1][1]:.3f} {out[1][2]:.3f}")
