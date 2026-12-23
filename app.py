"""Prototype : python app.py photo.jpg [--model svm|rf|cnn]   |   python app.py --webcam"""
import sys, argparse, os, numpy as np, cv2
from common import *
from models import load_predictors, read_plate

ap = argparse.ArgumentParser(); ap.add_argument("image", nargs="?")
ap.add_argument("--model", default="svm"); ap.add_argument("--webcam", action="store_true")
a = ap.parse_args()
P = load_predictors(); f = P[a.model.upper()]

def run(img):
    res = process(img)
    if res is None:
        return img, None
    warp, q, lines = res
    txts = read_plate(lines, f)
    out = img.copy()
    cv2.polylines(out, [q.astype(np.int32)], True, (0, 255, 0), 3)
    cv2.putText(out, f"ADR {txts[0]} / ONU {txts[1]}", (int(q[0][0]), max(25, int(q[0][1]) - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out, txts

if a.webcam:
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ok, fr = cap.read()
        if not ok: break
        out, _ = run(fr); cv2.imshow("ADR (q pour quitter)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
else:
    img = cv2.imread(a.image)
    out, t = run(img)
    if t is None:
        print("Aucune plaque orange détectée."); sys.exit(1)
    print(f"Code de danger (ADR) : {t[0]}\nNuméro ONU           : {t[1]}")
    for s in interpret_adr(t[0]): print("  -", s)
    dst = "results/out_" + os.path.basename(a.image); cv2.imwrite(dst, out); print("Image annotée :", dst)
