"""Compare the same design points from two folders: relative L2 difference of the filtered apex waveforms (same window as the emulator).
    python3 notebooks/compare_replicates.py --a data/design --b data/design_dt
Read it against the emulator's cross-validated error (0.70): if the replicate difference is similar, the target is dominated by numerical/sensitivity noise.
"""
import argparse
from pathlib import Path
import numpy as np
from emulator import load_waveforms
import tempfile, shutil

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); a = ap.parse_args()
    ra, _, TGa, Ya = load_waveforms(a.a, verbose=False)
    rb, _, TGb, Yb = load_waveforms(a.b, verbose=False)
    n = min(len(TGa), len(TGb))
    common = [r for r in rb if r in set(ra)]
    print("run   rel. L2 difference   norm ratio (b/a)")
    d = []
    for r in common:
        ya, yb = Ya[list(ra).index(r), :n], Yb[list(rb).index(r), :n]
        e = np.linalg.norm(yb - ya) / np.linalg.norm(ya); d.append(e)
        print(f"{r:3d}   {e:8.3f}            {np.linalg.norm(yb)/np.linalg.norm(ya):6.2f}")
    print(f"median difference {np.median(d):.3f} over {len(d)} runs (window {n} ms)")

if __name__ == "__main__": main()
