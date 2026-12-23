"""Évaluation de bout en bout sur de VRAIES photos, jamais vues à l'entraînement.
Usage : python evaluate_real.py [--folder data/real_test] [--out results/real]
Noms des fichiers : ADR_UN_xxx.jpg (ex. X886_1831_photo01.jpg)."""
import argparse, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             ConfusionMatrixDisplay)
from common import CLASSES, C2I, process
from dataset import list_real, read_image
from models import load_predictors, read_plate

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default="data/real_test")
ap.add_argument("--train-folder", default="data/real")
ap.add_argument("--out", default="results/real")
a = ap.parse_args()

os.makedirs(a.folder, exist_ok=True)
photos, bad = list_real(a.folder)
for f in bad:
    print("nom invalide, photo ignorée :", f)
if not photos:
    sys.exit(f"Aucune photo valide dans {a.folder}. Ajoutez des fichiers nommés ADR_UN_xxx.jpg (ex. X886_1831_photo01.jpg).")

# Une photo présente aussi à l'entraînement fausserait les résultats (seules les copies exactes sont repérées)
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
seen = {md5(f) for f, _, _ in list_real(a.train_folder)[0]}
dup = [f for f, _, _ in photos if md5(f) in seen]
if dup:
    sys.exit("Photos présentes à la fois dans l'entraînement et le test, à retirer d'un des deux dossiers :\n  " + "\n  ".join(dup))

P = load_predictors()
if not P:
    sys.exit("Aucun modèle entraîné : lancez d'abord train.py (et train_cnn.py).")
fail_dir = os.path.join(a.out, "echecs"); os.makedirs(fail_dir, exist_ok=True)
for f in os.listdir(fail_dir):                       # images du lancement précédent
    if f.startswith("echec_"):
        os.remove(os.path.join(fail_dir, f))

def _load(p):
    img = read_image(p[0])
    return img, None if img is None else process(img)

rows, ytrue, ypred = [], [], {k: [] for k in P}
with ThreadPoolExecutor(4) as ex:                    # recherche et découpage de plusieurs photos à la fois
    results = list(ex.map(_load, photos))
for (f, adr, un), (img, res) in zip(photos, results):
    if img is None:
        print("image illisible, ignorée :", f); continue
    row = {"photo": os.path.basename(f), "ADR réel": adr, "ONU réel": un, "détectée": res is not None,
           "segmentée": False}
    lines = res[2] if res else [[], []]
    row["segmentée"] = len(lines[0]) == len(adr) and len(lines[1]) == len(un)
    for line, txt in zip(lines, (adr, un)):          # vérité terrain : lignes bien découpées seulement
        if len(line) == len(txt):
            ytrue += [C2I[c] for c in txt]
    for k, pred in P.items():
        txts = read_plate(lines, pred)
        for line, txt, lu in zip(lines, (adr, un), txts):
            if len(line) == len(txt):              # lu plus court (X non reconnu) : complété par une classe fausse
                lu = lu if len(lu) == len(txt) else ''.join('0' if c == 'X' else 'X' for c in txt)
                ypred[k] += [C2I[c] for c in lu]
        row[f"ADR {k}"], row[f"ONU {k}"] = txts
    rows.append(row)
    if any((row[f"ADR {k}"], row[f"ONU {k}"]) != (adr, un) for k in P):      # à examiner
        out = img.copy()
        if res:
            cv2.polylines(out, [res[1].astype(np.int32)], True, (0, 255, 0), max(2, img.shape[1] // 300))
        cv2.imencode(".jpg", out)[1].tofile(os.path.join(fail_dir, f"echec_{len(rows):03d}_{os.path.splitext(row['photo'])[0]}.jpg"))
if not rows:
    sys.exit("Aucune photo lisible.")

df = pd.DataFrame(rows); summary = {}
for k in P:
    okA, okU = df[f"ADR {k}"] == df["ADR réel"], df[f"ONU {k}"] == df["ONU réel"]
    s = {"détection": df["détectée"].mean(), "segmentation": df["segmentée"].mean(),
         "code ADR exact": okA.mean(), "plaque complète exacte": (okA & okU).mean()}
    if ytrue:
        p, r, f1, _ = precision_recall_fscore_support(ytrue, ypred[k], average="macro", zero_division=0)
        s.update({"acc. caractère": accuracy_score(ytrue, ypred[k]), "precision": p, "recall": r, "f1": f1})
        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay(confusion_matrix(ytrue, ypred[k], labels=range(len(CLASSES))),
                               display_labels=CLASSES).plot(ax=ax, colorbar=False)
        ax.set_title(f"Vraies photos - {k}")
        fig.savefig(os.path.join(a.out, f"confusion_{k.lower()}.png"), dpi=110); plt.close(fig)
    summary[k] = {n: round(float(v), 4) for n, v in s.items()}

df.to_csv(os.path.join(a.out, "details.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump({"photos": len(df), "caractères évalués": len(ytrue), "modèles": summary}, fh, indent=1, ensure_ascii=False)
print(f"{len(df)} photos, {len(ytrue)} caractères évalués (lignes bien segmentées uniquement)")
print(pd.DataFrame(summary).T.to_string())
print("Détails, matrices et photos en échec :", a.out)
