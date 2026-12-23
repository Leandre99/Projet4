# Projet 4 – Reconnaissance du code ADR sur plaques orange

Pipeline : photo → détection plaque (HSV + contours + homographie) → segmentation des caractères
(Otsu + composantes connexes) → classification (HOG+SVM, HOG+RF, CNN) → code ADR + n° ONU + interprétation.

## Lancer
    pip install -r requirements.txt
    python train.py          # SVM + RF, métriques, matrices de confusion  (data/ créé automatiquement)
    python train_cnn.py      # CNN PyTorch
    python robustness.py 150 # test de bout en bout par perturbation -> results/robustness.csv
    python app.py photo.jpg --model svm      (ou --webcam)

## Base de données personnelle (à faire par vous – exigé par le sujet)
Prenez/collectez des photos réelles (≥ 150, angles, lumière, saleté), nommées `ADR_UN_xxx.jpg`
(ex. `X886_1831_a.jpg`), et répartissez-les :
- `data/real/` (~70 %) : ajoutées à l'entraînement à chaque lancement de `train.py` / `train_cnn.py` ;
- `data/real_test/` (~30 %) : évaluation uniquement. Ne mettez pas le même camion dans les deux dossiers.

Puis :

    python train.py && python train_cnn.py
    python evaluate_real.py      # -> results/real/ : metrics.json, details.csv, matrices, photos en échec

Les métriques par caractère ne portent que sur les lignes bien segmentées ; « code ADR exact » et
« plaque complète exacte » comptent toutes les photos, y compris celles où la détection échoue.

## Lecture du X
Un X en tête du code (« ne pas utiliser d'eau ») peut toucher le bord de la plaque : `segment_plate(thorough=True)`
relit la plaque retenue pour ne pas l'oublier. `read_plate` applique la norme (X seulement en tête, obligatoire
s'il y a 4 caractères) et n'affiche un X que si le modèle le reconnaît.

## Résultats sur de vraies photos (plaque complète exacte)
| Jeu de test | SVM | RF | CNN |
|---|---|---|---|
| `data/real_test` (39 photos, déjà examinées pendant la mise au point) | 27 (69 %) | 24 (62 %) | 28 (72 %) |
| `data/real_test2` (80 photos nouvelles, programme inchangé) | 47 (59 %) | 44 (55 %) | 48 (60 %) |

Le second jeu est la mesure la plus fiable. Il contient quelques plaques très proches (7 wagons `33/1203` de la même série). Pour la refaire :
`python evaluate_real.py --folder data/real_test2 --train-folder data/real --out results/real2`

## Limites connues / pistes
- Jeu de test réel petit (39 photos, une seule plaque avec X) et déjà examiné : prévoir de nouvelles photos.
- « détection » = une zone a été trouvée, pas forcément la bonne plaque.
- Restent difficiles : plaques très inclinées ou minuscules, polices inhabituelles, fonds orange.
- Pour comparer : OCR de bout en bout (EasyOCR/Tesseract) ou CRNN sans segmentation.

## Crédits photos
Les vraies photos viennent de Wikimedia Commons (certaines réduites à 1920 px). Auteur, licence et lien de chaque
photo : `data/etiquettes_wikimedia.csv`, `data/sources_wikimedia.csv` et `data/etiquettes_test2.csv`.
