import os, numpy as np, joblib
from common import hog_batch, CLASSES, PW

IX = CLASSES.index("X")

class Predictor:
    """p(imagettes) -> indices de classes ; p.scores(imagettes) -> note de chaque classe."""
    def __init__(self, scores):
        self.scores = scores
    def __call__(self, X):
        return self.scores(X).argmax(1)

def read_plate(lines, p):
    """Lit [ligne ADR, ligne ONU] en respectant la norme : X seulement en tête du code ADR,
    obligatoire s'il y a 4 caractères ; numéro ONU en chiffres uniquement.
    Le X n'est jamais inventé : si le 1er de 4 caractères n'y ressemble pas (X hors des 2 meilleures classes),
    c'est qu'un bout de cadre a été pris pour un caractère, et on retire celui qui est le plus près du bord."""
    out = []
    for k, line in enumerate(lines):
        if not line:
            out.append(""); continue
        s = np.array(p.scores(np.array([c for c, _ in line])), float)
        lead_x = k == 0 and len(line) == 4 and IX in np.argsort(s[0])[-2:]
        if k == 0 and len(line) == 4 and not lead_x:
            left, last = line[0][1][0], line[-1][1]
            s = s[1:] if left < PW - (last[0] + last[2]) else s[:-1]
        s[(1 if k == 0 else 0):, IX] = -np.inf
        idx = s.argmax(1)
        if lead_x:
            idx[0] = IX
        out.append("".join(CLASSES[j] for j in idx))
    return out

def load_predictors():
    """Retourne {nom: Predictor} pour les modèles disponibles."""
    P = {}
    for n in ("svm", "rf"):
        f = f"models/{n}.joblib"
        if os.path.exists(f):
            m = joblib.load(f)
            if hasattr(m, "n_jobs"):
                m.n_jobs = 1          # prédiction sur petits lots : évite le surcoût et les avertissements joblib
            g = m.decision_function if n == "svm" else m.predict_proba
            P[n.upper()] = Predictor(lambda X, g=g: g(hog_batch(X)))
    if os.path.exists("models/cnn.pt"):
        try:
            import torch
            from cnn_model import CharCNN, cnn_scores
            net = CharCNN(); net.load_state_dict(torch.load("models/cnn.pt", map_location="cpu"))
            P["CNN"] = Predictor(lambda X, net=net: cnn_scores(net, X))
        except ImportError:
            pass
    return P
