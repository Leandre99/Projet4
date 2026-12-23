"""Construction du jeu de caractères : plaques synthétiques + (optionnel) vraies photos dans data/real/.
Vraies photos : nommer les fichiers  ADR_UN_nimportequoi.jpg  (ex. X886_1831_cam1.jpg)."""
import os, glob, re, numpy as np, cv2
from sklearn.svm import SVC
from common import *

def build_chars(n_plates, seed0, p):
    X, y = [], []
    for i in range(n_plates):
        img, adr, un = sample_plate(seed0 + i, p)
        res = process(img)
        if res is None:
            continue
        for line, txt in zip(res[2], (adr, un)):
            if len(line) == len(txt):
                for (c, _), ch in zip(line, txt):
                    X.append(c); y.append(C2I[ch])
    return np.array(X, np.uint8), np.array(y)

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def read_image(path):
    """Comme cv2.imread, mais accepte les chemins accentués sous Windows. None si illisible."""
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

def list_real(folder):
    """Retourne ([(chemin, ADR, ONU)], [fichiers au nom invalide]) d'après les noms ADR_UN_xxx.jpg."""
    ok, bad = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*"))):
        stem, ext = os.path.splitext(os.path.basename(f))
        if ext.lower() not in EXTS:
            continue
        m = re.fullmatch(r"(X?\d{2,3})_(\d{4})(_.*)?", stem, re.IGNORECASE)
        if m:
            ok.append((f, m[1].upper(), m[2]))
        else:
            bad.append(f)
    return ok, bad

def build_real(folder="data/real", check=None):
    """Caractères des vraies photos. check(imagettes) -> classes prédites : une ligne n'est gardée que si au moins
    la moitié de ses caractères concordent avec l'étiquette (écarte les zones qui ne sont pas la plaque)."""
    X, y = [], []
    photos, bad = list_real(folder)
    for f in bad:
        print("nom invalide, photo ignorée :", f)
    used = 0
    for f, adr, un in photos:
        img = read_image(f)
        res = process(img) if img is not None else None
        if res is None:
            continue
        n0 = len(X)
        for line, txt in zip(res[2], (adr, un)):
            if len(line) != len(txt):
                continue
            im, lab = [c for c, _ in line], [C2I[ch] for ch in txt]
            if check is not None and np.mean(check(np.array(im)) == np.array(lab)) < .5:
                continue
            X += im; y += lab
        used += len(X) > n0
    if photos:
        print(f"{folder} : {used}/{len(photos)} photos exploitables, {len(X)} caractères")
    return np.array(X, np.uint8), np.array(y, int)

def augment(X, y, times, seed=0):
    """Ajoute à chaque caractère `times` variantes (rotation, inclinaison, échelle, décalage, flou)."""
    r = np.random.default_rng(seed); out, lab = [X], [y]
    for _ in range(times):
        V = []
        for c in X:
            a, sh, sc = np.deg2rad(r.uniform(-8, 8)), r.uniform(-.15, .15), r.uniform(.9, 1.1)
            A = sc * np.array([[np.cos(a), -np.sin(a) + sh], [np.sin(a), np.cos(a)]])
            m = np.array([IMG / 2, IMG / 2]); t = m - A @ m + r.uniform(-1.5, 1.5, 2)
            v = cv2.warpAffine(c, np.column_stack([A, t]), (IMG, IMG))
            V.append(cv2.GaussianBlur(v, (0, 0), r.uniform(.4, 1.0)) if r.random() < .5 else v)
        out.append(np.array(V, np.uint8)); lab.append(y)
    return np.concatenate(out), np.concatenate(lab)

def get_chars(name, n, seed0, p):
    """Caractères synthétiques (mis en cache dans data/) ; pour "train", + vraies photos relues à chaque fois."""
    path = f"data/{name}.npz"
    if os.path.exists(path):
        d = np.load(path); X, y = d["X"], d["y"]
    else:
        X, y = build_chars(n, seed0, p)
        os.makedirs("data", exist_ok=True)
        np.savez_compressed(path, X=X, y=y)
    if name == "train":
        ref = SVC(kernel="rbf", C=10, gamma="scale").fit(hog_batch(X), y)       # contrôle, synthétique seul
        real_X, real_y = build_real(check=lambda c: ref.predict(hog_batch(c)))
        if len(real_X):
            real_X, real_y = augment(real_X, real_y, 9)
            X, y = np.concatenate([X, real_X]), np.concatenate([y, real_y])
    return X, y
