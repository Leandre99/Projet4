"""Briques communes : génération de plaques synthétiques, détection, segmentation, descripteurs."""
import os, random
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import hog
from detector import best_zones

CLASSES = list("0123456789X")          # caractères présents sur une plaque ADR / ONU
C2I = {c: i for i, c in enumerate(CLASSES)}
IMG = 28                               # taille des imagettes de caractères
PW, PH = 400, 300                      # taille de la plaque redressée (ratio 4:3)

_FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
          "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/impact.ttf",
          "C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/ARIALNB.TTF",      # DIN : proche des vraies plaques
          "/Library/Fonts/Arial Bold.ttf"]
FONTS = [f for f in _FONTS if os.path.exists(f)]

def _font(path, size):
    f = ImageFont.truetype(path, size)
    if "bahnschrift" in path:
        f.set_variation_by_name("Bold")
    return f

# ---------------------------------------------------------------- perturbations
BASE  = dict(rot=5, persp=0.02, blur=0.0, gain=(1.0, 1.0), shade=0.0, dirt=0, noise=0.0)
TRAIN = dict(rot=15, persp=0.08, blur=2.0, gain=(0.5, 1.3), shade=0.3, dirt=3, noise=6.0, width=(60, 300))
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
        font = _font(fp, size)
        l, t, rr, b = d.textbbox((0, 0), text, font=font)
        if rr - l > PW * 0.82:
            size = int(size * PW * 0.82 / (rr - l)); font = _font(fp, size)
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

def make_scene(plate, r, p, H=480, W=640, info=None):
    """info : dictionnaire facultatif, reçoit le quadrilatère réel de la plaque."""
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
    tw = r.uniform(*p.get("width", (170, 300))); th = tw * 0.75
    cx = r.uniform(tw * 0.8, W - tw * 0.8); cy = r.uniform(th * 0.8, H - th * 0.8)
    ang = np.deg2rad(r.uniform(-p["rot"], p["rot"]))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = []
    for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
        v = R @ np.array([sx * tw / 2, sy * th / 2])
        v += np.array([r.uniform(-1, 1), r.uniform(-1, 1)]) * p["persp"] * tw
        dst.append([cx + v[0], cy + v[1]])
    if info is not None:
        info["quad"] = np.float32(dst)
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

def sample_plate(seed, p, info=None):
    r = random.Random(seed)
    adr, un = random_codes(r)
    return make_scene(render_plate(adr, un, r), r, p, info=info), adr, un

# ---------------------------------------------------------------- redressement et choix de la plaque
def _warp(img, q):
    """Plaque redressée PWxPH ; réduction préalable si la plaque est très grande (évite le crénelage)."""
    f = np.linalg.norm(q[1] - q[0]) / PW
    if f > 2:
        img = cv2.resize(img, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA); q = q / f
    dst = np.float32([[0, 0], [PW, 0], [PW, PH], [0, PH]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(np.float32(q), dst), (PW, PH), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)

N_OK = ((2, 3, 4), (4,))                               # caractères attendus : ligne ADR, ligne ONU

def _line_score(boxes, ok):
    """Note de 0 à 1 d'une ligne : nombre attendu, même hauteur, alignés, assez grands, ni trop fins ni trop larges."""
    if not boxes:
        return 0.0
    x, y, w, h = np.array(boxes, float).T
    m, c = h.mean(), y + h / 2
    if len(boxes) > 2:                                 # ligne un peu penchée : on retire la pente
        dx = x - x.mean()
        c = c - dx * (dx @ c) / max(dx @ dx, 1)
    s = (1.0 if len(boxes) in ok else .3) * min(1.0, m / (.24 * PH))
    s *= 1.0 if h.std() < .12 * m and c.std() < .12 * m else .5
    s *= .6 ** int((w < .2 * h).sum()) * .8 ** int((w > 1.0 * h).sum())
    gap = np.diff(x + w / 2)
    if len(gap) > 1 and gap.max() > 2.0 * gap.min():
        s *= .8
    return s

def _plausibility(lines):
    """Note de 0 à 1 des deux lignes ; les caractères ont à peu près la même hauteur en haut et en bas."""
    s = sum(.5 * _line_score([b for _, b in l], ok) for l, ok in zip(lines, N_OK))
    if all(lines):
        h = [np.median([b[3] for _, b in l]) for l in lines]
        s *= 1.0 if min(h) > .75 * max(h) else .8
    return s

def find_plate(img, zones=None):
    """Retourne (plaque redressée, quadrilatère, lignes de caractères) ou None. Parmi les meilleures zones
    du détecteur, garde celle dont le contenu ressemble le plus à deux lignes de caractères."""
    best, bs = None, .1
    for p, q in best_zones(img) if zones is None else zones:
        if p <= bs:                                    # ne peut plus battre la meilleure
            break
        warp = _warp(img, q)
        lines = segment_plate(warp)
        good = _plausibility(lines)
        if good < .9 and p > .5:                       # lecture incomplète : cadrage un peu plus large ou plus serré
            for f in (1.1, .93):
                q2 = q.mean(0) + f * (q - q.mean(0))
                w2 = _warp(img, q2); l2 = segment_plate(w2); g2 = _plausibility(l2)
                if g2 > good + .02:
                    warp, lines, good, q = w2, l2, g2, q2
        s = p * (.2 + .8 * good)
        if s > bs:
            best, bs = (warp, q, lines), s
        if good > .95:                                 # deux lignes parfaites : inutile de chercher plus loin
            break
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
    keep &= ((x > 0) & (x + w < lw)) | (edge & (w > .35 * h) & (a > .2 * w * h))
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
    """Vrai si `new` = les caractères de `old`, inchangés, précédés à gauche d'un ou plusieurs autres
    de même taille, alignés et régulièrement espacés (le X en tête peut toucher le bord de la plaque)."""
    k = len(new) - len(old)
    if k < 1 or not 3 <= len(new) <= 4 or not old:
        return False
    if any(abs(n[i] - o[i]) > .12 * o[3] for n, o in zip(new[k:], old) for i in range(4)):
        return False
    x, y, w, h = np.array(new, float).T
    gap = np.diff(x + w / 2)
    return bool(np.ptp(h) <= .15 * h.mean() and np.ptp(y + h / 2) <= .15 * h.mean() and gap.max() <= 1.4 * gap.min())

def _flatten(ch):
    """Ramène le fond orange à 255 partout : supprime ombres et dégradés, garde les traits sombres."""
    bg = cv2.GaussianBlur(cv2.morphologyEx(ch, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)), (0, 0), 8)
    return np.clip(ch * (255.0 / np.maximum(bg, 1)), 0, 255).astype(np.uint8)

def _no_rules(b):
    """Efface les longs traits droits (cadre, séparateur, charnière d'une plaque pliante) d'une ligne binarisée."""
    h, w = b.shape
    v = cv2.morphologyEx(cv2.dilate(b, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((int(.93 * h), 1), np.uint8))
    r = cv2.morphologyEx(cv2.dilate(b, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, int(.35 * w)), np.uint8))
    return cv2.bitwise_and(b, cv2.bitwise_not(cv2.bitwise_or(v, r)))

def segment_plate(warp):
    """Retourne [ligne1, ligne2], chaque ligne = liste de (imagette 28x28, bbox) triée de gauche à droite.
    Chaque ligne est binarisée de plusieurs façons ; parmi les lectures les plus plausibles, on garde le nombre
    de caractères le plus souvent trouvé. Ligne ADR : un X collé au bord est ajouté s'il prolonge bien la ligne."""
    gray = cv2.GaussianBlur(cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    red = cv2.GaussianBlur(warp[:, :, 2], (3, 3), 0)   # l'orange y est clair et le noir sombre : meilleur contraste
    fred, fgray = _flatten(red), _flatten(gray)
    H, W = gray.shape
    o, _ = cv2.threshold(fgray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (fgray[int(.35 * H):int(.65 * H), int(.1 * W):int(.9 * W)] <= o).mean(1)
    s0 = s1 = int(np.argmax(dark))                     # trait séparateur : rangées sombres d'un seul tenant
    if dark[s0] > .5:
        lim = max(.45, .7 * dark[s0])
        while s0 > 0 and dark[s0 - 1] > lim:
            s0 -= 1
        while s1 < len(dark) - 1 and dark[s1 + 1] > lim:
            s1 += 1
        s0, s1 = s0 + int(.35 * H), s1 + int(.35 * H)
    else:
        s0, s1 = H // 2 - 4, H // 2 + 4
    lines = []
    for (y0, y1), ok in zip(((int(.03 * H), s0 - 2), (s1 + 3, H - int(.03 * H))), N_OK):
        hyp = []                                       # (note, au bord, caractères)
        for mx in (int(.04 * W), int(.01 * W)) + ((0,) if ok is N_OK[0] else ()):
            for ch, ts in ((red, (1.0, .85)), (gray, (1.0,)), (fred, (1.0, .9, 1.1)), (fgray, (1.0, 1.1))):
                sub = ch[y0:y1, mx:W - mx]
                t0, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                for t in ts:
                    b = (sub <= t * t0).astype(np.uint8) * 255
                    clean = _no_rules(b)
                    for bb in (b, clean) if (clean != b).any() else (b,):
                        chars = [(im, (x + mx, y + y0, w, h)) for im, (x, y, w, h) in _boxes(bb, edge=mx == 0)]
                        hyp.append((_line_score([c[1] for c in chars], ok), mx == 0, chars))
        main = [h for h in hyp if not h[1]]
        top = max(h[0] for h in main)
        near = [h for h in main if h[0] >= top - .05]
        votes = {}
        for s, _, c in near:
            votes[len(c)] = votes.get(len(c), 0) + s
        n = max(votes, key=votes.get)
        best = max((h for h in near if len(h[2]) == n), key=lambda h: h[0])
        for h in hyp:
            if h[0] >= best[0] - .05 and ok is N_OK[0] and _extends([c[1] for c in h[2]], [c[1] for c in best[2]]):
                best = h
        lines.append([(_norm_char(im), box) for im, box in best[2]])
    return lines

def process(img, side=1600):
    """Photo -> (plaque redressée, quadrilatère, lignes) ou None. La plaque est cherchée sur une copie réduite
    (plus rapide), puis lue à la résolution d'origine."""
    k = min(1.0, side / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img
    return find_plate(img, [(p, q / k) for p, q in best_zones(small)])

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
