"""Entraîne SVM et Random Forest sur HOG ; évalue (Accuracy/Precision/Recall/F1, matrice de confusion)."""
import json, sys, time, joblib, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             ConfusionMatrixDisplay)
from common import *
from dataset import get_chars

def main():
    subset = ("entrainement",) if "--controle" in sys.argv else ("entrainement", "validation")    # images Roboflow utilisées
    Xtr, ytr = get_chars("train", 1500, 0, TRAIN, subset)
    Xte, yte = get_chars("test", 400, 900000, TRAIN)
    print("train", Xtr.shape, "test", Xte.shape)
    Ftr, Fte = hog_batch(Xtr), hog_batch(Xte)

    models = {"svm": SVC(kernel="rbf", C=10, gamma="scale"),
              "rf": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)}
    res = {}
    for n, m in models.items():
        t = time.time(); m.fit(Ftr, ytr); tt = time.time() - t
        pred = m.predict(Fte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        res[n.upper()] = dict(accuracy=accuracy_score(yte, pred), precision=p, recall=r, f1=f, train_s=tt)
        joblib.dump(m, f"models/{n}.joblib", compress=3)      # GitHub refuse les fichiers de plus de 100 Mo
        fig, ax = plt.subplots(figsize=(6, 6))
        ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=range(11)), display_labels=CLASSES).plot(ax=ax, colorbar=False)
        ax.set_title(f"Matrice de confusion - {n.upper()}"); fig.savefig(f"results/confusion_{n}.png", dpi=110); plt.close(fig)
        print(n.upper(), {k: round(v, 4) for k, v in res[n.upper()].items()})
    json.dump(res, open("results/metrics_ml.json", "w"), indent=1)

if __name__ == "__main__":      # indispensable sous Windows : les processus parallèles relisent ce fichier
    main()
