import re
def load(fn):
    d = {}
    for l in open(fn):
        m = re.match(r"step\s+\d+ t=([\d.]+)s wall=\s*[\d.]+s max\|u\|=(\S+) rms\|a\|=(\S+)", l)
        if m: d[round(float(m[1]), 6)] = (float(m[2]), float(m[3]))
    return d
D = {p: [load(f"/tmp/dyn/{p}{x}.log") for x in ("0.002", "0.001", "0.0005")] for p in ("dt_", "sh_")}
a, b, c = D["dt_"]
ts = [t for t in sorted(set(a) & set(b) & set(c) & set(D["sh_"][0]) & set(D["sh_"][1]) & set(D["sh_"][2])) if t >= 0.01]
L = {t: (2*c[t][0] - b[t][0], 2*c[t][1] - b[t][1]) for t in ts}   # Richardson, assumes first order
for name, i in (("u", 0), ("a", 1)):
    for p in ("dt_", "sh_"):
        for k, lab in enumerate(("2ms", "1ms", "0.5ms")):
            e = {t: abs(D[p][k][t][i] - L[t][i]) / abs(L[t][i]) for t in ts}
            w = max(e, key=e.get)
            print(f"{name} {p}{lab:6s} worst vs limit: {100*e[w]:5.1f}% at {w*1e3:4.0f} ms")
print("\nacceleration (m/s2) at selected times: t, limit, dt_0.5ms, sh_0.5ms, sh_1ms, sh_2ms")
for t in ts:
    if round(t*1000) % 4 == 0:
        print(f"{t*1e3:4.0f} {L[t][1]:8.2f} {c[t][1]:8.2f} {D['sh_'][2][t][1]:8.2f} {D['sh_'][1][t][1]:8.2f} {D['sh_'][0][t][1]:8.2f}")
