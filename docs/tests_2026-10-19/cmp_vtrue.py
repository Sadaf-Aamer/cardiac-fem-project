import sys, numpy as np
for tag in sys.argv[1:]:
    d = np.loadtxt(f"/tmp/dyn/{tag}.csv", delimiter=",")
    if d.shape[1] < 12: print(tag, "has no Vtrue column"); continue
    ph, V, Vt = d[:, 1], d[:, 2], d[:, 11]
    for p, nm in ((0, "PRELOAD"), (1, "IVC"), (2, "EJECTION"), (3, "IVR")):
        m = ph == p
        print(f"{tag} {nm:9s} Vtrue {Vt[m][0]:7.2f} -> {Vt[m][-1]:7.2f} mL (range {np.ptp(Vt[m]):.3f}) | pulse V range {np.ptp(V[m]):.3f} | mean offset {np.mean(Vt[m]-V[m]):.2f} mL")
    edv, esv = Vt[ph == 0][-1], Vt[ph == 2][-1]
    print(f"{tag} true-volume EDV {edv:.1f}, ESV {esv:.1f}, SV {edv-esv:.1f} mL, EF {100*(edv-esv)/edv:.0f}%")
