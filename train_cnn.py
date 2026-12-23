"""CNN (PyTorch) sur imagettes 28x28. Nécessite : pip install torch"""
import json, sys, time, numpy as np, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
from common import *
from dataset import get_chars
from cnn_model import CharCNN, to_tensor, cnn_predict

def main():
    subset = ("entrainement",) if "--controle" in sys.argv else ("entrainement", "validation")    # images Roboflow utilisées
    torch.manual_seed(0)
    Xtr, ytr = get_chars("train", 1500, 0, TRAIN, subset)
    Xte, yte = get_chars("test", 400, 900000, TRAIN)
    net = CharCNN(); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.CrossEntropyLoss()
    Xt, yt = to_tensor(Xtr), torch.tensor(ytr)
    t = time.time()
    for ep in range(15):
        net.train(); perm = torch.randperm(len(Xt)); tot = 0
        for i in range(0, len(Xt), 64):
            idx = perm[i:i + 64]
            x = Xt[idx]
            sh = np.random.randint(-2, 3, 2)                       # petite augmentation : translation
            x = torch.roll(x, shifts=(int(sh[0]), int(sh[1])), dims=(2, 3))
            opt.zero_grad(); loss = lossf(net(x), yt[idx]); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        print(f"epoch {ep+1:2d} loss {tot/len(Xt):.4f}  test acc {accuracy_score(yte, cnn_predict(net, Xte)):.4f}")
    tt = time.time() - t
    pred = cnn_predict(net, Xte)
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    res = json.load(open("results/metrics_ml.json"))
    res["CNN"] = dict(accuracy=accuracy_score(yte, pred), precision=p, recall=r, f1=f, train_s=tt)
    json.dump(res, open("results/metrics_ml.json", "w"), indent=1)
    torch.save(net.state_dict(), "models/cnn.pt")
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(confusion_matrix(yte, pred, labels=range(11)), display_labels=CLASSES).plot(ax=ax, colorbar=False)
    ax.set_title("Matrice de confusion - CNN"); fig.savefig("results/confusion_cnn.png", dpi=110)
    print(res["CNN"])

if __name__ == "__main__":      # indispensable sous Windows : les processus parallèles relisent ce fichier
    main()
