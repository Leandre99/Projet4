"""Recherche de la plaque : zones candidates (couleur orange, cadre noir) puis tri par un classifieur « plaque / pas plaque »
(HOG + couleur, petit réseau à une couche cachée de 64 neurones) appris par train_detector.py."""
import os
import cv2, numpy as np

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "plate.npz")
MIN_SIDE = 14                          # hauteur minimale d'une plaque (pixels) : en dessous, chiffres illisibles
VW, VH = 64, 48                        # vignette examinée par le classifieur (plaque + petite marge)

def _hog(V):
    """HOG de vignettes grises (n, VH, VW) : cellules 8x8, 9 orientations, blocs 2x2 normalisés -> (n, 1260)."""
    V = V.astype(np.float32); n = len(V)
    gx, gy = np.zeros_like(V), np.zeros_like(V)
    gx[:, :, 1:-1] = V[:, :, 2:] - V[:, :, :-2]; gy[:, 1:-1] = V[:, 2:] - V[:, :-2]
    mag = np.hypot(gx, gy); pos = (np.arctan2(gy, gx) % np.pi) * 9 / np.pi
    b0 = np.floor(pos).astype(int); f = pos - b0; b0 %= 9
    cell = (np.arange(VH)[:, None] // 8) * (VW // 8) + np.arange(VW)[None] // 8
    base = (np.arange(n)[:, None, None] * (VH // 8) * (VW // 8) + cell) * 9
    size = n * (VH // 8) * (VW // 8) * 9
    h = np.bincount((base + b0).ravel(), (mag * (1 - f)).ravel(), size) + np.bincount((base + (b0 + 1) % 9).ravel(), (mag * f).ravel(), size)
    h = h.reshape(n, VH // 8, VW // 8, 9)
    b = np.concatenate([h[:, :-1, :-1], h[:, :-1, 1:], h[:, 1:, :-1], h[:, 1:, 1:]], 3)
    b /= np.sqrt((b ** 2).sum(3, keepdims=True) + 100)
    return b.reshape(n, -1).astype(np.float32)

def order(pts):
    s = pts.sum(1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)

def _contours(mask, close=1, open_=0):
    if close > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    if open_:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_, open_), np.uint8))
    return cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]

def _quads(contours):
    """Quadrilatères des contours en forme de plaque ; une demi-plaque (une seule ligne) est complétée vers le haut et le bas."""
    out = []
    for c in contours:
        if len(c) < 4:
            continue
        hull = cv2.convexHull(c)
        a = cv2.contourArea(hull)
        if a < MIN_SIDE * MIN_SIDE * .5:
            continue
        rect = cv2.minAreaRect(hull); w, h = rect[1]
        lo, ar = min(w, h), max(w, h) / max(min(w, h), 1)
        if lo < MIN_SIDE * .5 or ar > 3.8 or a < .72 * w * h:
            continue
        ap = cv2.approxPolyDP(hull, .04 * cv2.arcLength(hull, True), True)
        q = order(ap.reshape(-1, 2).astype(np.float32) if len(ap) == 4 else cv2.boxPoints(rect))
        if ar <= 2.3 and lo >= MIN_SIDE:
            out.append(q)
            if np.linalg.norm(q[3] - q[0]) > 1.6 * np.linalg.norm(q[1] - q[0]):      # couchée ?
                out.append(np.roll(q, -1, axis=0))
        if ar >= 1.7 and np.linalg.norm(q[1] - q[0]) > np.linalg.norm(q[3] - q[0]):
            l, r = (q[3] - q[0]) * 1.08, (q[2] - q[1]) * 1.08
            out += [np.float32([q[0], q[1], q[2] + r, q[3] + l]), np.float32([q[0] - l, q[1] - r, q[2], q[3]])]
    return out

def candidates(img):
    """Toutes les zones possibles, sans doublons : tableau (n, 4, 2)."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    std, red, pale = (cv2.inRange(hsv, a, b) for a, b in (((3, 110, 50), (25, 255, 255)), ((0, 90, 70), (18, 255, 255)),
                                                          ((0, 45, 45), (20, 255, 255))))
    big = max(5, int(.014 * max(H, W)))
    C = [_contours(m, k) for m in (std, red) for k in sorted({3, 5, 9, big})]
    C += [_contours(std), _contours(std, 1, 3)] + [_contours(pale, k) for k in (1, 5, 9)]
    for ch in (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), img[:, :, 2]):        # cadre noir : utile sur une citerne orange
        ch = cv2.GaussianBlur(ch, (3, 3), 0)
        C += [_contours(cv2.adaptiveThreshold(ch, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, b, c))
              for b, c in ((21, 10), (21, 4), (51, 10))]
    Q = [q for c in C for q in _quads(c)]
    if not Q:
        return np.empty((0, 4, 2), np.float32)
    Q = np.array(Q, np.float32)
    side = np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)
    step = np.maximum(1.5, .03 * side)                                       # une même zone ressort souvent plusieurs fois
    key = np.round(Q.reshape(len(Q), 8) / np.exp(np.round(np.log(step) * 2) / 2)[:, None]).astype(int)
    return Q[np.sort(np.unique(key, axis=0, return_index=True)[1])]

def feats(img, quads):
    """Descripteurs des zones : HOG + couleur (a, b de Lab et saturation) sur la zone un peu élargie."""
    m = .06
    dst = np.float32([[VW * m, VH * m], [VW * (1 - m), VH * m], [VW * (1 - m), VH * (1 - m)], [VW * m, VH * (1 - m)]])
    pyr = [img]
    while min(pyr[-1].shape[:2]) > 60:
        pyr.append(cv2.pyrDown(pyr[-1]))
    F, G = np.empty((len(quads), 144), np.float32), np.empty((len(quads), VH, VW), np.uint8)
    for i, q in enumerate(quads):
        l = int(np.clip(np.log2(max(np.linalg.norm(q[1] - q[0]) / VW, 1)), 0, len(pyr) - 1))    # réduction sans crénelage
        v = cv2.warpPerspective(pyr[l], cv2.getPerspectiveTransform(q / 2 ** l, dst), (VW, VH), borderMode=cv2.BORDER_REPLICATE)
        s = cv2.resize(v, (8, 6), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.float32)
        sat = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1:2].astype(np.float32) - 128
        G[i] = cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)
        F[i] = np.concatenate([lab[..., 1:] - 128, sat], 2).ravel() / 128
    return np.hstack([_hog(G), F])

_net = None
def score(F):
    """Probabilité « plaque ADR » de chaque zone."""
    global _net
    if _net is None:
        _net = np.load(MODEL)
    n, x = _net, (F - _net["mu"]) / _net["sd"]
    k = 0
    while f"w{k}" in n:
        x = x @ n[f"w{k}"] + n[f"b{k}"]
        k += 1
        if f"w{k}" in n:
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-np.clip(x.ravel(), -30, 30)))

def best_zones(img, k=6):
    """Les k meilleures zones, sans doublons proches : [(probabilité, quadrilatère)]."""
    Q = candidates(img)
    if not len(Q):
        return []
    s = score(feats(img, Q)); out = []
    for i in np.argsort(-s):
        size = np.linalg.norm(Q[i][1] - Q[i][0])
        if all(np.abs(Q[i] - q).max() > .05 * size for _, q in out):
            out.append((float(s[i]), Q[i]))
            if len(out) == k:
                break
    return out
