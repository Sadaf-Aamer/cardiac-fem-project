import numpy as np
D = "/tmp/dyn/"
tags = ["c_st0.5", "c_st1", "c_st2", "c_eta50", "c_eta200"]
def load(tag):
    d = np.loadtxt(f"{D}{tag}_apex.csv", delimiter=",")
    return d[:, 0], d[:, 1], d[:, 2]
C0 = {k: load(k) for k in tags}
t = C0["c_st1"][0]
for k in tags:
    assert len(C0[k][0]) == len(t) and np.allclose(C0[k][0], t), "time axis mismatch: " + k
n = len(t)
G = {k: np.r_[C0[k][1], C0[k][2]] for k in tags}   # apex ux (m), then apex ax (m/s2)
u1, a1 = C0["c_st1"][1], C0["c_st1"][2]
scale = np.r_[np.full(n, 1/np.max(np.abs(u1))), np.full(n, 1/np.max(np.abs(a1)))]
l2 = np.log(2.0)
Js = {
    "wide":  np.c_[(G["c_st2"] - G["c_st0.5"]) / (2*l2), (G["c_eta200"] - G["c_eta50"]) / (2*l2)],
    "left":  np.c_[(G["c_st1"] - G["c_st0.5"]) / l2,     (G["c_st1"] - G["c_eta50"]) / l2],
    "right": np.c_[(G["c_st2"] - G["c_st1"]) / l2,       (G["c_eta200"] - G["c_st1"]) / l2],
}
chans = {"u only": slice(0, n), "a only": slice(n, 2*n), "u and a": slice(0, 2*n)}
def fim(J, rows, eps):
    su, sa = eps*np.max(np.abs(u1)), eps*np.max(np.abs(a1))
    w = np.r_[np.full(n, 1/su**2), np.full(n, 1/sa**2)][rows]
    Jr = J[rows]
    return Jr.T @ (Jr * w[:, None])
def report(jn, cn, eps):
    F = fim(Js[jn], chans[cn], eps)
    ev = np.linalg.eigvalsh(F)
    try:
        Cv = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        print(jn, cn, eps, "singular"); return
    sd = np.sqrt(np.diag(Cv)); rho = Cv[0, 1] / (sd[0] * sd[1]); cond = 1 / np.sqrt(F[0, 0])
    print(f"{jn:5s} {cn:8s} eps={eps:4.0%} sd(ln s)={sd[0]:.3f} sd(ln eta)={sd[1]:.3f} corr={rho:+.2f} "
          f"sd(ln s | eta known)={cond:.3f} confounding x{sd[0]/cond:.1f} eig ratio={ev[1]/ev[0]:.1e}")
print("nonlinearity |right-left|/|wide| (ln s, ln eta):",
      [round(float(np.linalg.norm((Js["right"][:, j] - Js["left"][:, j]) * scale) / np.linalg.norm(Js["wide"][:, j] * scale)), 2) for j in (0, 1)])
for cn, rows in chans.items():
    c0, c1 = Js["wide"][rows, 0] * scale[rows], Js["wide"][rows, 1] * scale[rows]
    print(f"cos(angle) between ln s and ln eta sensitivity, {cn}: {c0 @ c1 / np.linalg.norm(c0) / np.linalg.norm(c1):+.3f}")
for cn in chans:
    for eps in (0.01, 0.03, 0.10):
        report("wide", cn, eps)
report("left", "u and a", 0.03)
report("right", "u and a", 0.03)
