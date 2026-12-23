"""Test de bout en bout (photo -> code) sous différentes perturbations."""
import sys, numpy as np, pandas as pd
from common import *
from models import load_predictors, read_plate

N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
P = load_predictors(); rows = []
for cname, p in CONDITIONS.items():
    det = seg = 0; stats = {k: dict(ch=0, nch=0, adr=0, full=0) for k in P}
    for i in range(N):
        img, adr, un = sample_plate(500000 + i, p)
        res = process(img)
        if res is None:
            continue
        det += 1
        lines = res[2]
        chars = [c for l in lines for c, _ in l]
        ok_seg = len(lines[0]) == len(adr) and len(lines[1]) == len(un)
        seg += ok_seg
        if not chars:
            continue
        for k, f in P.items():
            a, u = read_plate(lines, f)
            s = stats[k]; s["adr"] += (a == adr); s["full"] += (a == adr and u == un)
            if ok_seg:
                tr = adr + un; s["ch"] += sum(x == y for lu, vrai in ((a, adr), (u, un)) for x, y in zip(lu, vrai)); s["nch"] += len(tr)
    for k, s in stats.items():
        rows.append({"condition": cname, "modèle": k, "détection": det / N, "segmentation": seg / N,
                     "acc. caractère": s["ch"] / max(s["nch"], 1), "code ADR exact": s["adr"] / N,
                     "plaque complète exacte": s["full"] / N})
df = pd.DataFrame(rows).round(3)
df.to_csv("results/robustness.csv", index=False)
print(df.to_string(index=False))
