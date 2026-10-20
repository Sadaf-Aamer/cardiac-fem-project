import re, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = "/tmp/dyn/"; O = "/workspaces/cardiac-fem-project/docs/figures/"; os.makedirs(O, exist_ok=True)
csv = lambda n: np.loadtxt(D + n, delimiter=",")
def log_series(n):
    t, u = [], []
    for l in open(D + n):
        m = re.match(r"step\s+\d+ t=([\d.]+)s wall=\s*[\d.]+s max\|u\|=(\S+) rms\|a\|=(\S+)", l)
        if m: t.append(float(m[1])); u.append(float(m[2]))
    return np.array(t), np.array(u)
def save(fig, n): fig.tight_layout(); fig.savefig(O + n, dpi=200); plt.close(fig); print("saved", n)

def f1():
    fig, ax = plt.subplots(figsize=(6, 4))
    for f, lab in (("dyn1.log", "demo mesh (about 25 units long)"), ("dyn_scaled.log", "scaled mesh (0.10 m)")):
        t, u = log_series(f); ax.semilogy(t*1e3, u*1e3, "o-", ms=3, label=lab)
    ax.set(xlabel="time (ms)", ylabel="max |u| (mm, as printed)", title="Same load, different physical size"); ax.legend()
    save(fig, "fig1_units.png")
def f2():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for f, lab in (("dyn100_scaled.csv", "eta 0"), ("dyn100_eta10.csv", "eta 10"), ("dyn100_eta100.csv", "eta 100")):
        d = csv(f); axs[0].plot(d[:, 0]*1e3, d[:, 2]*1e3, label=lab); axs[1].semilogy(d[:, 0]*1e3, d[:, 3], label=lab); axs[2].plot(d[:, 0]*1e3, d[:, 1], label=lab)
    axs[0].set(xlabel="time (ms)", ylabel="max |u| (mm)", title="Displacement"); axs[1].set(xlabel="time (ms)", ylabel="rms |a| (m/s2)", title="Acceleration")
    axs[2].set(xlabel="time (ms)", ylabel="wall time per step (s)", title="Cost per step"); axs[0].legend()
    save(fig, "fig2_damping.png")
def f3():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); S = {}
    for dt in ("0.002", "0.001", "0.0005"):
        d = csv(f"a_{dt}_apex.csv"); S[dt] = {round(x, 6): y for x, y in zip(d[:, 0], d[:, 1])}
        axs[0].plot(d[:, 0]*1e3, d[:, 1]*1e3, label=f"dt {float(dt)*1e3:g} ms")
    ref = S["0.0005"]; pk = max(abs(v) for v in ref.values())
    for dt in ("0.002", "0.001"):
        ts = sorted(set(S[dt]) & set(ref)); axs[1].plot([t*1e3 for t in ts], [100*abs(S[dt][t]-ref[t])/pk for t in ts], label=f"dt {float(dt)*1e3:g} ms vs 0.5 ms")
    axs[0].set(xlabel="time (ms)", ylabel="apex ux (mm)", title="Apex displacement"); axs[1].set(xlabel="time (ms)", ylabel="difference (% of peak)", title="Time-step error"); axs[0].legend(); axs[1].legend()
    save(fig, "fig3_timestep.png")
def f4():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, (title, items) in enumerate((("stiffness (eta 100)", (("c_st0.5", "0.5x"), ("c_st1", "1x"), ("c_st2", "2x"))), ("damping (stiffness 1x)", (("c_eta50", "eta 50"), ("c_st1", "eta 100"), ("c_eta200", "eta 200"))))):
        for f, lab in items:
            d = csv(f + "_apex.csv"); axs[0, j].plot(d[:, 0]*1e3, d[:, 1]*1e3, label=lab); axs[1, j].plot(d[:, 0]*1e3, d[:, 2], label=lab)
        axs[0, j].set_title("Apex response, " + title); axs[0, j].legend(); axs[1, j].set_xlabel("time (ms)")
    axs[0, 0].set_ylabel("apex ux (mm)"); axs[1, 0].set_ylabel("apex ax (m/s2)")
    save(fig, "fig4_stiffness_vs_damping.png")
def f5():
    fe = ["peak disp", "peak disp time", "peak accel", "peak accel time", "dominant freq"]
    Ss, Sd = [-0.352, -0.026, -0.723, -0.001, 0.009], [-0.227, 0.131, -1.082, -0.244, -0.017]; y = np.arange(len(fe))
    fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(y-0.2, Ss, 0.4, label="stiffness"); ax.barh(y+0.2, Sd, 0.4, label="damping")
    ax.set_yticks(y); ax.set_yticklabels(fe); ax.invert_yaxis(); ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="elasticity S = ln(ratio)/ln 4", title="Apex features: sensitivity to stiffness vs damping (Test 9)"); ax.legend()
    save(fig, "fig5_elasticities.png")
def f6():
    x = np.arange(3); w = 0.27; fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, (v, lab) in enumerate((([8.972, 7.251, 5.458], "static"), ([10.00, 8.102, 6.020], "dynamic at 80 ms"), ([13.16, 10.71, 8.058], "dynamic peak"))):
        ax.bar(x + (k-1)*w, v, w, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(["0.5x", "1x", "2x"]); ax.set(xlabel="stiffness", ylabel="apex displacement (mm)", title="Static vs dynamic apex displacement (Test 10)"); ax.legend()
    save(fig, "fig6_static_vs_dynamic.png")
def f7():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4)); lab = ["A u,a", "B a, 1 gain", "C u,a, 2 gains", "D a only"]; x = np.arange(4)
    axs[0].bar(x-0.2, [0.013, 0.038, 0.036, 0.023], 0.4, label="3% noise"); axs[0].bar(x+0.2, [0.042, 0.126, 0.121, 0.078], 0.4, label="10% noise")
    axs[0].set_xticks(x); axs[0].set_xticklabels(lab); axs[0].set(ylabel="sd of ln(stiffness)", title="Fisher bound, idealised independent noise"); axs[0].legend()
    t0 = [0, 5, 10, 20, 30]
    for v, l in (([0.013, 0.013, 0.013, 0.014, 0.016], "A"), ([0.038, 0.047, 0.049, 0.070, 0.092], "B"), ([0.023, 0.023, 0.025, 0.041, 0.053], "D")): axs[1].plot(t0, v, "o-", label=l)
    axs[1].set(xlabel="first sample kept (ms)", ylabel="sd of ln(stiffness), 3% noise", title="Information is spread over the record"); axs[1].legend()
    save(fig, "fig7_fisher.png")
for f in (f1, f2, f3, f4, f5, f6, f7):
    try: f()
    except Exception as e: print(f.__name__, "skipped:", repr(e))
