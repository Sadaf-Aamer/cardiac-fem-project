import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = "/workspaces/cardiac-fem-project/docs/figures/"; os.makedirs(O, exist_ok=True)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for T, ls in ((0, "-"), (5, "--")):
    for S in ("0.5", "1", "2"):
        f = f"/tmp/dyn/comp_st{S}_ta{T}.csv"
        if not os.path.exists(f): continue
        d = np.loadtxt(f, delimiter=","); lab = f"stiffness {S}x, Ta {T} kPa"
        axs[0].plot(d[:, 1], d[:, 0], ls, label=lab); axs[1].plot(d[:, 0], d[:, 3], ls, label=lab)
axs[0].set(xlabel="cavity volume (mL)", ylabel="pressure (kPa)", title="Pressure-volume curve of the model wall")
axs[1].set(xlabel="pressure (kPa)", ylabel="compliance dV/dP (mL/kPa)", title="Compliance vs pressure"); axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(O + "fig8_compliance.png", dpi=200); print("saved fig8_compliance.png")
