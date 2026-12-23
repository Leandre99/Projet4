"""Test de bout en bout (photo -> code) sous différentes perturbations. Usage : python robustness.py [nombre de plaques]"""
import sys, pandas as pd
from common import CONDITIONS
from dataset import _pool, _synth
from models import load_predictors, read_plate

def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    P = load_predictors(); rows = []
    jobs = [(500000 + i, p) for p in CONDITIONS.values() for i in range(N)]
    R = _pool(_synth, jobs)                            # (ADR réel, ONU réel, lignes de caractères ou None)
    for c, cname in enumerate(CONDITIONS):
        det = seg = 0; stats = {k: dict(ch=0, nch=0, adr=0, full=0) for k in P}
        for adr, un, lines in R[c * N:(c + 1) * N]:
            if lines is None:
                continue
            det += 1
            ok_seg = len(lines[0]) == len(adr) and len(lines[1]) == len(un)
            seg += ok_seg
            if not any(lines):
                continue
            for k, f in P.items():
                a, u = read_plate(lines, f)
                s = stats[k]; s["adr"] += (a == adr); s["full"] += (a == adr and u == un)
                if ok_seg:
                    s["ch"] += sum(x == y for lu, vrai in ((a, adr), (u, un)) for x, y in zip(lu, vrai)); s["nch"] += len(adr + un)
        for k, s in stats.items():
            rows.append({"condition": cname, "modèle": k, "détection": det / N, "segmentation": seg / N,
                         "acc. caractère": s["ch"] / max(s["nch"], 1), "code ADR exact": s["adr"] / N,
                         "plaque complète exacte": s["full"] / N})
    df = pd.DataFrame(rows).round(3)
    df.to_csv("results/robustness.csv", index=False)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
