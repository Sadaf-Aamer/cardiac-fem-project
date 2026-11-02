import sys, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.signal import butter, sosfiltfilt
O = "/workspaces/cardiac-fem-project/docs/figures/"; os.makedirs(O, exist_ok=True)
col = {0: "#dddddd", 1: "#f6d6a8", 2: "#b9dcb2", 3: "#f2b8b8", 4: "#c9d8f0"}
nm = {0: "preload", 1: "isovolumic contraction", 2: "ejection", 3: "isovolumic relaxation", 4: "filling"}
for tag in sys.argv[1:]:
    d = np.loadtxt(f"/tmp/dyn/{tag}.csv", delimiter=",")
    t, ph, V, P, Pc, Q, Ta, ux, ax = [d[:, i] for i in range(9)]
    fs = 1.0 / (t[1] - t[0])
    axf = sosfiltfilt(butter(4, [0.05, 90], btype="band", fs=fs, output="sos"), ax)
    fig, A = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    idx = np.r_[0, np.nonzero(np.diff(ph))[0] + 1, len(ph)]
    for a in A:
        for i, j in zip(idx[:-1], idx[1:]):
            a.axvspan(t[i], t[min(j, len(t) - 1)], color=col[int(ph[i])], alpha=0.6, lw=0)
    A[0].plot(t, P * 7.5006, "k"); A[0].plot(t, Pc * 7.5006, "b--"); A[0].set_ylabel("pressure (mmHg)")
    A[0].legend(handles=[Patch(color=c, label=nm[k]) for k, c in col.items()], fontsize=7, ncol=5, loc="upper left")
    A[0].set_title(f"{tag}: one simulated beat (apex acceleration is not yet an SCG)")
    A[1].plot(t, V, "k"); A[1].set_ylabel("cavity volume (mL)")
    A[2].plot(t, ux, "k"); A[2].set_ylabel("apex displacement (mm)")
    A[3].plot(t, ax, color="0.7", label="raw"); A[3].plot(t, axf, "k", label="0.05-90 Hz")
    A[3].legend(fontsize=8); A[3].set_ylabel("apex accel (m/s2)"); A[3].set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(O + f"fig9_{tag}.png", dpi=200); print("saved", f"fig9_{tag}.png")
