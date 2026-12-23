"""Construction du jeu de caractères : plaques synthétiques + (optionnel) vraies photos dans data/real/.
Vraies photos : nommer les fichiers  ADR_UN_nimportequoi.jpg  (ex. X886_1831_cam1.jpg), + (optionnel) images Roboflow « ADR plates » dans data/roboflow/."""
import csv, os, glob, re, numpy as np, cv2
from multiprocessing import Pool
from sklearn.svm import SVC
from common import *

def _pool(f, jobs):
    """Applique f en parallèle, dans l'ordre (un processus par cœur, deux cœurs laissés libres)."""
    with Pool(max(1, min(6, (os.cpu_count() or 2) - 2)), initializer=cv2.setNumThreads, initargs=(1,)) as p:
        return p.map(f, jobs, chunksize=4)

def _synth(a):
    img, adr, un = sample_plate(*a)
    res = process(img)
    return adr, un, res and res[2]

def build_chars(n_plates, seed0, p):
    X, y = [], []
    for adr, un, lines in _pool(_synth, [(seed0 + i, p) for i in range(n_plates)]):
        if lines is None:
            continue
        for line, txt in zip(lines, (adr, un)):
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

def shrink(img, side=1600):
    """Réduit une grande photo : la recherche de la plaque est plus rapide."""
    k = side / max(img.shape[:2])
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img

def list_roboflow(subset=("entrainement", "validation"), per_group=1):
    """Lignes de data/etiquettes_roboflow.csv dont l'image est présente ; au plus `per_group` par groupe d'images
    presque identiques (même camion)."""
    f, n, out = "data/etiquettes_roboflow.csv", {}, []
    if not (os.path.exists(f) and os.path.isdir("data/roboflow")):
        return out
    for r in csv.DictReader(open(f, encoding="utf-8-sig"), delimiter=";"):
        n[r["groupe"]] = n.get(r["groupe"], 0) + 1
        if r["jeu"] in subset and n[r["groupe"]] <= per_group and os.path.exists("data/roboflow/" + r["fichier"]):
            r["box"] = [float(r[k]) for k in ("x", "y", "largeur", "hauteur")]
            out.append(r)
    return out

def _read_photo(a):
    """Lignes de caractères d'une photo ; box : ne garde que les environs de la plaque."""
    f, box = a
    img = read_image(f)
    if img is None:
        return None
    if box:
        x, y, w, h = box; m = .6 * max(w, h)
        img = img[int(max(0, y - m)):int(y + h + m), int(max(0, x - m)):int(x + w + m)]
    res = process(shrink(img))
    return res and res[2]

def build_real(folder="data/real", check=None, photos=None):
    """Caractères des vraies photos. check(imagettes) -> classes prédites : une ligne n'est gardée que si au moins
    la moitié de ses caractères concordent avec l'étiquette (écarte les zones qui ne sont pas la plaque)."""
    X, y = [], []
    if photos is None:
        photos, bad = list_real(folder)
        for f in bad:
            print("nom invalide, photo ignorée :", f)
        photos = [(f, adr, un, None) for f, adr, un in photos]
    used = 0
    for (f, adr, un, _), lines in zip(photos, _pool(_read_photo, [(p[0], p[3]) for p in photos])):
        if lines is None:
            continue
        n0 = len(X)
        for line, txt in zip(lines, (adr, un)):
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

PER_CLASS = 250                        # vrais caractères gardés au plus par classe

def get_chars(name, n, seed0, p, subset=("entrainement", "validation")):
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
        check = lambda c: ref.predict(hog_batch(c))
        R = [build_real(check=check)]
        rob = list_roboflow(subset, 3)
        if rob:
            R.append(build_real("data/roboflow", check, [("data/roboflow/" + r["fichier"], r["ADR"], r["ONU"], r["box"]) for r in rob]))
        rX, ry = np.concatenate([a for a, _ in R]), np.concatenate([b for _, b in R])
        if len(rX):
            rng = np.random.default_rng(0)             # 0, 1, 2, 3 dominent (30/1202, 33/1203) : on limite chaque chiffre
            i = np.concatenate([rng.permutation(np.where(ry == c)[0])[:PER_CLASS] for c in range(len(CLASSES))])
            rX, ry = augment(rX[i], ry[i], 7)
            X, y = np.concatenate([X, rX]), np.concatenate([y, ry])
    return X, y
