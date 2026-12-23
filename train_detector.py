"""Entraîne le classifieur « plaque / pas plaque » de detector.py -> models/plate.npz
Données : images Roboflow « ADR plates » (data/roboflow/, non fournies), vraies photos de data/real/, plaques générées.
Usage : python train_detector.py [--controle]   (--controle : garde le jeu « validation » pour mesurer, n'écrit rien)"""
import csv, os, sys
import cv2, numpy as np, torch
from common import TRAIN, sample_plate
from dataset import _pool, list_roboflow, read_image, shrink
from detector import MODEL, candidates, feats

def iou(Q, b):
    a, z = Q.min(1), Q.max(1)
    i = np.clip(np.minimum(z[:, 0], b[2]) - np.maximum(a[:, 0], b[0]), 0, None) * \
        np.clip(np.minimum(z[:, 1], b[3]) - np.maximum(a[:, 1], b[1]), 0, None)
    return i / ((z - a).prod(1) + (b[2] - b[0]) * (b[3] - b[1]) - i)

def zones(job):
    """Descripteurs des zones d'une image : (bonnes, mauvaises, recouvrement et rang utiles au contrôle)."""
    kind, src, box = job
    if kind == "gen":
        d = {}; img = sample_plate(src, TRAIN, d)[0]; quad = d["quad"]; box = [*quad.min(0), *quad.max(0)]
    else:
        img0 = read_image(src); img = shrink(img0); box = [v * img.shape[1] / img0.shape[1] for v in box]
    Q = candidates(img)
    if not len(Q):
        return None
    F, u = feats(img, Q), iou(Q, box)
    w = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)
    turned = (Q[:, 0, 0] > Q[:, 1, 0] + .3 * w) | (Q[:, 0, 1] - Q[:, 1, 1] > .8 * w)     # tournée d'un quart de tour
    good, bad = np.where((u > .75) & ~turned)[0], np.where((u < .6) | turned)[0]
    bad = np.random.default_rng(0).permutation(bad)[:220 if kind != "gen" else 40]
    return F[good], F[bad], u, F.astype(np.float16) if kind == "val" else None

def train(pos, neg):
    X, y = np.concatenate([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.float32)
    mu, sd = X.mean(0), X.std(0) + .05
    X, y = torch.tensor((X - mu) / sd), torch.tensor(y)
    w = torch.where(y == 1, .15 * len(neg) / len(pos), 1.0)
    nn = torch.nn
    net = nn.Sequential(nn.Dropout(.3), nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Dropout(.4), nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=3e-2)
    for _ in range(7):
        for b in torch.randperm(len(X)).split(512):
            opt.zero_grad()
            (nn.functional.binary_cross_entropy_with_logits(net(X[b]).ravel(), y[b], reduction="none") * w[b]).mean().backward()
            opt.step()
    net.eval()
    return net, mu, sd

if __name__ == "__main__":
    torch.manual_seed(0); control = "--controle" in sys.argv
    jobs = [("gen", i, None) for i in range(200)]
    for r in list_roboflow(("entrainement",) if control else ("entrainement", "validation")):
        x, y, w, h = r["box"]; jobs.append(("img", "data/roboflow/" + r["fichier"], [x, y, x + w, y + h]))
    for r in csv.DictReader(open("data/boites_real.csv", encoding="utf-8-sig"), delimiter=";"):
        q = np.array([[float(r[f"{c}{k}"]) for c in "xy"] for k in range(4)])
        if os.path.exists("data/real/" + r["fichier"]):
            jobs.append(("img", "data/real/" + r["fichier"], [*q.min(0), *q.max(0)]))
    if control:
        for r in list_roboflow(("validation",)):
            x, y, w, h = r["box"]; jobs.append(("val", "data/roboflow/" + r["fichier"], [x, y, x + w, y + h]))
    R = [(j[0], z) for j, z in zip(jobs, _pool(zones, jobs)) if z]
    pos = np.concatenate([z[0] for k, z in R if k != "val"]); neg = np.concatenate([z[1] for k, z in R if k != "val"])
    print(len(jobs), "images,", len(pos), "bonnes zones,", len(neg), "mauvaises", flush=True)
    net, mu, sd = train(pos, neg)
    if control:
        with torch.no_grad():
            ok = [z[2][int(net(torch.tensor((z[3] - mu) / sd)).argmax())] > .6 for k, z in R if k == "val"]
        print(f"validation : bonne zone en tête sur {np.mean(ok):.1%} de {len(ok)} photos")
    else:
        os.makedirs(os.path.dirname(MODEL), exist_ok=True)
        W = [net[i] for i in (1, 4)]
        np.savez_compressed(MODEL, mu=mu, sd=sd, **{f"w{k}": l.weight.detach().numpy().T for k, l in enumerate(W)},
                            **{f"b{k}": l.bias.detach().numpy() for k, l in enumerate(W)})
        print("enregistré :", MODEL)
