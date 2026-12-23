"""Briques communes : génération de plaques synthétiques, détection, segmentation, descripteurs."""
import os, random
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import hog

CLASSES = list("0123456789X")          # caractères présents sur une plaque ADR / ONU
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG = 28                               # taille des imagettes de caractères
PW, PH = 400, 300                      # taille de la plaque redressée (ratio 4:3)

_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
          "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/impact.ttf",
          "/Library/Fonts/Arial Bold.ttf"]
FONTS = [f for f in _FONTS if os.path.exists(f)]

# ---------------------------------------------------------------- perturbations
BASE  = dict(rot=5, persp=0.02, blur=0.0, gain=(1.0, 1.0), shade=0.0, dirt=0, noise=0.0)
TRAIN = dict(rot=15, persp=0.08, blur=2.0, gain=(0.5, 1.3), shade=0.3, dirt=3, noise=6.0)
CONDITIONS = {
    "propre":              BASE,
    "rotation ±25°":       {**BASE, "rot": 25},
    "flou (σ≤3.5)":        {**BASE, "blur": 3.5},
    "éclairage 0.35-1.5":  {**BASE, "gain": (0.35, 1.5), "shade": 0.4},
    "perspective":         {**BASE, "persp": 0.15},
    "salissures":          {**BASE, "dirt": 8},
    "bruit (σ≤15)":        {**BASE, "noise": 15.0},
    "tout combiné":        dict(rot=20, persp=0.12, blur=3.0, gain=(0.4, 1.4), shade=0.4, dirt=6, noise=12.0),
}

# ---------------------------------------------------------------- génération synthétique
def random_codes(r):
    if r.random() < 0.35:
        adr = "X" + "".join(r.choice("0123456789") for _ in range(3))
    else:
        adr = "".join(r.choice("0123456789") for _ in range(r.choice([2, 3])))
    un = "%04d" % r.randint(1000, 3600)
    return adr, un

def render_plate(adr, un, r):
    fp = r.choice(FONTS)
    img = Image.new("RGB", (PW, PH), (255, r.randint(120, 160), r.randint(0, 30)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, PW - 1, PH - 1], outline=(0, 0, 0), width=10)
    d.line([0, PH // 2, PW, PH // 2], fill=(0, 0, 0), width=10)
    for text, y0 in ((adr, 0), (un, PH // 2)):
        size = int(PH * 0.42)
        font = ImageFont.truetype(fp, size)
        l, t, rr, b = d.textbbox((0, 0), text, font=font)
        if rr - l > PW * 0.82:
            size = int(size * PW * 0.82 / (rr - l)); font = ImageFont.truetype(fp, size)
            l, t, rr, b = d.textbbox((0, 0), text, font=font)
        x = (PW - (rr - l)) / 2 - l
        y = y0 + (PH / 2 - (b - t)) / 2 - t
        d.text((x, y), text, font=font, fill=(0, 0, 0))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def _dirt(plate, n, r):
    out = plate.copy()
    for _ in range(n):
        ov = out.copy()
        c = (r.randint(30, 70), r.randint(60, 100), r.randint(90, 130))   # boue brune (BGR)
        cv2.ellipse(ov, (r.randint(0, PW), r.randint(0, PH)), (r.randint(8, 45), r.randint(8, 30)),
                    r.randint(0, 180), 0, 360, c, -1)
        a = r.uniform(0.3, 0.7)
        out = cv2.addWeighted(ov, a, out, 1 - a, 0)
    return out

def make_scene(plate, r, p, H=480, W=640):
    nr = np.random.default_rng(r.randrange(2 ** 32))
    def _col():                                           # fond bleuté/gris/vert : jamais orange
        b = nr.integers(30, 200)
        return np.array([b + nr.integers(0, 50), b + nr.integers(-20, 30), b - nr.integers(0, 30)], float)
    c1, c2 = _col(), _col()
    g = np.linspace(0, 1, W)[None, :, None]
    bg = (c1 * (1 - g) + c2 * g) * np.ones((H, 1, 1)) + nr.normal(0, 8, (H, W, 3))
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    for _ in range(r.randint(2, 6)):                       # distracteurs non orange
        col = r.choice([(200, 200, 200), (160, 90, 30), (60, 120, 60), (240, 240, 240), (90, 90, 90)])
        x, y = r.randint(0, W - 40), r.randint(0, H - 40)
        cv2.rectangle(bg, (x, y), (x + r.randint(30, 200), y + r.randint(30, 150)), col, -1)
    plate = _dirt(plate, p["dirt"], r) if p["dirt"] else plate
    tw = r.uniform(170, 300); th = tw * 0.75
    cx = r.uniform(tw * 0.8, W - tw * 0.8); cy = r.uniform(th * 0.8, H - th * 0.8)
    ang = np.deg2rad(r.uniform(-p["rot"], p["rot"]))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = []
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        v = R @ np.array([sx * tw / 2, sy * th / 2])
        v += np.array([r.uniform(-1, 1), r.uniform(-1, 1)]) * p["persp"] * tw
        dst.append([cx + v[0], cy + v[1]])
    src = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    wp = cv2.warpPerspective(plate, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(np.full((PH, PW), 255, np.uint8), M, (W, H))[..., None] / 255.0
    out = (bg * (1 - m) + wp * m).astype(np.float32)
    gain = r.uniform(*p["gain"])
    ramp = 1 + p["shade"] * (np.linspace(-1, 1, W)[None, :, None] * r.choice([-1, 1]))
    out = np.clip(out * gain * ramp, 0, 255)
    if p["noise"]:
        out += nr.normal(0, r.uniform(0, p["noise"]), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    s = r.uniform(0, p["blur"])
    if s > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), s)
    return out

def sample_plate(seed, p):
    r = random.Random(seed)
    adr, un = random_codes(r)
    return make_scene(render_plate(adr, un, r), r, p), adr, un

# ---------------------------------------------------------------- détection de la plaque orange
def _order(pts):
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)

def _warps(img, hull):
    """Redressements possibles d'une zone : liste de (plaque PWxPH, quadrilatère)."""
    ap = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
    pts = ap.reshape(-1, 2).astype(np.float32) if len(ap) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    q = _order(pts)
    quads = [q]
    if np.linalg.norm(q[3] - q[0]) > np.linalg.norm(q[1] - q[0]):   # plus haute que large : vue de biais ou couchée
        quads.append(np.roll(q, -1, axis=0))
    dst = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]])
    return [(cv2.warpPerspective(img, cv2.getPerspectiveTransform(k, dst), (PW, PH), flags=cv2.INTER_CUBIC), k)
            for k in quads]

MIN_SIDE = 14          # hauteur minimale d'une plaque (pixels) : en dessous, les chiffres sont illisibles
MAX_CAND = 80          # nombre maximal de zones orange examinées par photo

def _candidates(img):
    """Zones orange de forme compatible avec une plaque, de toute taille : liste de (aire*remplissage, convexité, contour)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masks = [cv2.inRange(hsv, (3, 110, 50), (25, 255, 255)),        # orange courant
             cv2.inRange(hsv, (0, 90, 70), (18, 255, 255))]         # orange rougeâtre ou délavé
    out = []
    # petite fermeture : petites plaques non fusionnées avec leurs voisines ; grande : grosses plaques
    for k in sorted({3, 5, 9, max(5, int(0.014 * max(H, W)))}):
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        for c in (c for m in masks for c in cv2.findContours(cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker),
                                                             cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]):
            a = cv2.contourArea(c)
            if a < MIN_SIDE * MIN_SIDE:
                continue
            hull = cv2.convexHull(c)
            _, (w, h), _ = cv2.minAreaRect(hull)
            if min(w, h) < MIN_SIDE:
                continue
            ar, fill = max(w, h) / min(w, h), cv2.contourArea(hull) / (w * h)
            if 1.0 <= ar <= 2.3 and fill > 0.7:
                out.append((a * fill, a / cv2.contourArea(hull), hull))
    out.sort(key=lambda t: -t[0])
    kept, boxes = [], np.empty((0, 4))
    for o in out:                                      # une même zone ressort de plusieurs masques : une fois suffit
        x, y, w, h = cv2.boundingRect(o[2]); b = np.array([x, y, x + w, y + h], float)
        if len(boxes) and (np.abs(boxes - b).max(1) <= max(1.0, .02 * max(w, h))).any():
            continue
        kept.append(o); boxes = np.vstack([boxes, b])
        if len(kept) == MAX_CAND:
            break
    return kept

def _line_score(boxes, ok):
    """Note de 0 à 1 d'une ligne : nombre de caractères attendu, même hauteur, alignés, assez grands."""
    if not boxes:
        return 0.0
    hs = np.array([b[3] for b in boxes], float); ys = np.array([b[1] + b[3] / 2 for b in boxes])
    regular = hs.std() < .15 * hs.mean() and ys.std() < .15 * hs.mean()
    size = min(1.0, hs.mean() / (.24 * PH))
    return (1.0 if len(boxes) in ok else .3) * (1.0 if regular else .5) * size

def _orangeness(warp):
    """Part de la zone redressée réellement orange et de teinte homogène (0 à 1) : écarte cailloux, herbe, rouille."""
    small = cv2.resize(warp, (PW // 5, PH // 5), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 85, 50), (25, 255, 255)) > 0
    if m.mean() < .3:
        return 0.0
    h, v = hsv[..., 0][m].astype(float), hsv[..., 2][m].astype(float)
    mh, mv = np.median(h), np.median(v)
    same = (np.abs(h - mh) <= 4) & (np.abs(v - mv) <= .3 * mv)
    return float(m.mean() * same.mean())

N_OK = ((2, 3, 4), (4,))                               # caractères attendus : ligne ADR, ligne ONU

def _plausibility(lines):
    return sum(.5 * _line_score([b for _, b in l], ok) for l, ok in zip(lines, N_OK))

def find_plate(img):
    """Retourne (plaque redressée, quadrilatère, lignes de caractères) ou None.
    Parmi les zones orange, garde la plus plausible ; à égalité, la plus convexe."""
    best, bs = None, -1.0
    big = 0.003 * img.shape[0] * img.shape[1]
    todo = []
    for area, solid, hull in _candidates(img):
        for warp, q in _warps(img, hull):
            orange = _orangeness(warp)
            if orange >= .2:
                todo.append((min(1.0, orange / .5), solid, area, warp, q))
    todo.sort(key=lambda t: (-t[0], -t[1]))            # les plus orangées puis les plus convexes d'abord
    for orange, solid, area, warp, q in todo:
        if orange + .02 * solid <= bs:                 # ne peut plus battre la meilleure
            continue
        lines = segment_plate(warp)
        s = _plausibility(lines) * orange
        if s < .35 and (area < big or solid < .7):     # sans contenu de plaque : feu, panneau, rouille, cailloux...
            continue
        s += .02 * solid
        if s > bs:
            best, bs = (warp, q, lines), s
    if best is not None:                               # relecture attentive de la plaque retenue
        best = (best[0], best[1], segment_plate(best[0], thorough=True))
    return best

def detect_plate(img):
    """Retourne (plaque redressée PWxPH, quadrilatère) ou None."""
    r = find_plate(img)
    return None if r is None else r[:2]

# ---------------------------------------------------------------- segmentation des caractères
def _norm_char(bw):
    h, w = bw.shape
    s = int(max(h, w) * 1.3)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bw
    return cv2.resize(sq, (IMG, IMG), interpolation=cv2.INTER_AREA)

def _boxes(sub, edge=False):
    """Boîtes des caractères d'une ligne binarisée, avec séparation des caractères collés.
    edge=True : garde aussi un caractère qui touche le bord gauche ou droit (assez large pour ne pas être le cadre)."""
    lh, lw = sub.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    out = []
    x, y, w, h, a = st.T
    keep = (h >= .35 * lh) & (h <= .98 * lh) & (w >= 3) & (a > .01 * lh * lh)
    keep &= ((x > 0) & (x + w < lw)) | (edge & (w > .35 * h))
    keep[0] = False                                    # 0 = fond
    for i in np.where(keep)[0]:
        x, y, w, h, a = (int(v) for v in st[i])
        comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        k = int(round(w / (.68 * h))) if w > 1.05 * h else 1
        if k > 4:
            continue
        cuts = [0]
        if k > 1:                                      # coupe aux creux de la projection verticale
            prof = (comp > 0).sum(0)
            for c in range(1, k):
                m, d = c * w // k, max(2, w // (5 * k))
                cuts.append(m - d + int(np.argmin(prof[m - d:m + d + 1])))
        cuts.append(w)
        for x0, x1 in zip(cuts, cuts[1:]):
            part = comp[:, x0:x1]
            rows, cols = np.where(part.any(1))[0], np.where(part.any(0))[0]
            if len(cols) >= 3 and len(rows):
                r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
                out.append((part[r0:r1, c0:c1], (int(x + x0 + c0), int(y + r0), int(c1 - c0), int(r1 - r0))))
    if len(out) > 2:                                   # retire vis, charnières, taches : bien plus petites
        hm = np.median([b[3] for _, b in out])
        out = [o for o in out if o[1][3] > .7 * hm and o[1][2] > .1 * hm]
    return sorted(out, key=lambda o: o[1][0])

def _extends(new, old):
    """Vrai si `new` = les caractères de `old` plus d'autres de même taille, alignés et régulièrement espacés."""
    if not len(old) < len(new) <= 4 or len(new) < 3:
        return False
    cx = lambda b: b[0] + b[2] / 2
    if any(min(abs(cx(o) - cx(n)) for n in new) > .3 * o[2] + 2 for o in old):
        return False
    h = np.array([b[3] for b in new], float); y = np.array([b[1] + b[3] / 2 for b in new])
    gap = np.diff([cx(b) for b in new])
    return bool(np.ptp(h) <= .15 * h.mean() and np.ptp(y) <= .15 * h.mean() and gap.max() <= 1.4 * gap.min())

def segment_plate(warp, thorough=False):
    """Retourne [ligne1, ligne2], chaque ligne = liste de (imagette 28x28, bbox) triée de gauche à droite.
    Essaie plusieurs binarisations et garde, pour chaque ligne, la plus plausible (la première à égalité).
    thorough=True : pour la ligne ADR, essaie tout et préfère à égalité la lecture qui a le plus de caractères ;
    un X collé au bord n'est ainsi pas oublié (X338 lu 338)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    red = cv2.GaussianBlur(warp[:, :, 2], (3, 3), 0)   # l'orange y est clair et le noir sombre : meilleur contraste
    to, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    H, W = bw.shape
    prof = (bw[int(.4 * H):int(.6 * H)] > 0).sum(1)
    sep = int(.4 * H) + int(np.argmax(prof))
    if prof.max() < .5 * W:
        sep = H // 2
    rows = np.where((bw[:, int(.1 * W):int(.9 * W)] > 0).mean(1) > .6)[0]       # épaisseur du trait séparateur
    rows = rows[(rows > .35 * H) & (rows < .65 * H)]
    s0, s1 = (rows.min(), rows.max()) if len(rows) else (sep - 4, sep + 4)
    lines = []
    for (y0, y1), ok in zip(((int(.03 * H), s0 - 2), (s1 + 3, H - int(.03 * H))), N_OK):
        best, bs = [], -1.0
        full = thorough and ok is N_OK[0]
        for mx in (int(.04 * W), int(.01 * W)) + ((0,) if full else ()):
            for ch, t in ((gray, "plaque"), (red, 1.0), (gray, 1.0), (red, .85), (gray, .85), (red, "local")):
                sub = ch[y0:y1, mx:W - mx]
                if t == "plaque":
                    b = (sub <= to).astype(np.uint8) * 255
                elif t == "local":
                    b = cv2.adaptiveThreshold(sub, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 71, 12)
                else:
                    o, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    b = (sub <= t * o).astype(np.uint8) * 255
                chars = _boxes(b, edge=mx == 0)
                s = _line_score([c[1] for c in chars], ok)
                if s > bs or (full and s >= bs - .05 and _extends([c[1] for c in chars], [(b[0] - mx, *b[1:]) for _, b in best])):
                    best, bs = [(im, (x + mx, y + y0, w, h)) for im, (x, y, w, h) in chars], s
                if bs == 1.0 and not (full and len(best) < 4):
                    break
            if bs == 1.0 and not (full and len(best) < 4):
                break
        lines.append([(_norm_char(im), box) for im, box in best])
    return lines

def process(img):
    return find_plate(img)

# ---------------------------------------------------------------- descripteurs classiques
def hog_feat(c):
    return hog(c, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2))

def hog_batch(X):
    return np.array([hog_feat(x) for x in X])

# ---------------------------------------------------------------- interprétation du code ADR
_DANGERS = {"2": "émanation de gaz", "3": "inflammabilité (liquide ou gaz)", "4": "inflammabilité (solide)",
            "5": "comburant / peroxyde organique", "6": "toxicité ou risque d'infection",
            "7": "radioactivité", "8": "corrosivité", "9": "risque de réaction violente spontanée",
            "0": "aucun danger secondaire"}

def interpret_adr(code):
    out, c = [], code
    if c.startswith("X"):
        out.append("X : réagit dangereusement avec l'eau (ne pas utiliser d'eau)"); c = c[1:]
    for i, ch in enumerate(c):
        if ch in _DANGERS:
            dbl = " (intensifié)" if i > 0 and ch == c[i - 1] else ""
            out.append(f"{ch} : {_DANGERS[ch]}{dbl}")
    return out
