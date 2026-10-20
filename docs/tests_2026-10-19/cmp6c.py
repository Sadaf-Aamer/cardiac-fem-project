import re, sys, numpy as np
def load(fn):
    d = {}
    for l in open(fn):
        m = re.match(r"step\s+\d+ t=([\d.]+)s wall=\s*[\d.]+s max\|u\|=(\S+) rms\|a\|=(\S+)", l)
        if m: d[round(float(m[1]), 6)] = (float(m[2]), float(m[3]))
    return d
for prefix in ("dt_", "sh_"):
    a, b, c = (load(f"/tmp/dyn/{prefix}{x}.log") for x in ("0.002", "0.001", "0.0005"))
    ts = [t for t in sorted(set(a) & set(b) & set(c)) if t >= 0.01]
    wu = max(abs(b[t][0] - c[t][0]) / c[t][0] for t in ts) * 100
    wa = max(abs(b[t][1] - c[t][1]) / c[t][1] for t in ts) * 100
    r = [(a[t][0] - b[t][0]) / (b[t][0] - c[t][0]) for t in ts if 0.004 <= t <= 0.028 and abs(b[t][0] - c[t][0]) > 1e-5]
    print(prefix, "worst 1ms-vs-0.5ms: u %.1f%%  a %.1f%%   median (2-1)/(1-0.5) ratio for u: %.2f" % (wu, wa, np.median(r)))
