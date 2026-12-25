# Projet 4 – Reconnaissance du code ADR sur plaques orange

Pipeline : photo → recherche de la plaque (`detector.py` : zones orange et cadres noirs, puis classifieur
« plaque / pas plaque » sur HOG + couleur) → redressement (homographie) → segmentation des caractères (correction des
ombres, plusieurs binarisations, composantes connexes) → classification (HOG+SVM, HOG+RF, CNN) → code ADR + n° ONU
+ interprétation.

## Lancer
    pip install -r requirements.txt
    python train_detector.py # recherche de la plaque -> models/plate.npz (facultatif, modèle fourni ; demande data/roboflow/)
    python train.py          # SVM + RF, métriques, matrices de confusion  (data/ créé automatiquement)
    python train_cnn.py      # CNN PyTorch
    python robustness.py 150 # test de bout en bout par perturbation -> results/robustness.csv
    python app.py photo.jpg --model svm      (ou --webcam)

## Base de données
205 vraies photos de plaques (Wikimedia Commons), avec le code de chaque plaque :
- `data/real/` (86 photos) : ajoutées à l'entraînement à chaque lancement de `train.py` / `train_cnn.py` ;
- `data/real_test/` (39 photos) : premier test ;
- `data/real_test2/` (80 photos) : test final.

Pour ajouter des photos, les nommer `ADR_ONU_xxx.jpg` (ex. `X886_1831_a.jpg`) et les placer dans `data/real/`
(entraînement) ou `data/real_test/` (test), sans mettre le même véhicule dans les deux dossiers. Puis :

    python train.py && python train_cnn.py
    python evaluate_real.py      # -> results/real/ : metrics.json, details.csv, matrices, photos en échec

Les métriques par caractère ne portent que sur les lignes bien segmentées ; « code ADR exact » et
« plaque complète exacte » comptent toutes les photos, y compris celles où la détection échoue.

## Lecture du X
Un X en tête du code (« ne pas utiliser d'eau ») peut toucher le bord de la plaque : `segment_plate` l'ajoute s'il
prolonge bien la ligne. `read_plate` applique la norme (X seulement en tête, obligatoire s'il y a 4 caractères) et
n'affiche un X que si le modèle le reconnaît.

## Résultats sur de vraies photos (plaque complète exacte)
| Jeu de test | Version | SVM | RF | CNN |
|---|---|---|---|---|
| `data/real_test2` (80 photos) | avant | 47 (59 %) | 44 (55 %) | 48 (60 %) |
| | **actuelle** | 59 (74 %) | 58 (72 %) | **60 (75 %)** |
| `data/real_test` (39 photos) | avant | 27 (69 %) | 24 (62 %) | 28 (72 %) |
| | **actuelle** | 29 (74 %) | 30 (77 %) | **32 (82 %)** |

La version actuelle a été mise au point sur les images Roboflow et les photos d'entraînement (`data/real`), sans regarder les tests. `data/real_test2` est la mesure la plus
fiable ; ses résultats avec la version précédente étaient toutefois connus, et il contient 7 wagons `33/1203` de la même
série. Pour la refaire : `python evaluate_real.py --folder data/real_test2 --train-folder data/real --out results/real2`

Images Roboflow mises de côté (118 photos, un seul exemplaire par camion), entraînement sans elles : CNN 106 (90 %),
SVM 101 (86 %), RF 94 (80 %), contre 46, 45 et 41 avec la version précédente. Ces images ressemblent à celles de
l'entraînement (surtout `30/1202` et `33/1203`) : ce score est optimiste pour d'autres véhicules.

## Images Roboflow (facultatif)
Jeu « ADR plates » (1 070 images), à télécharger au format COCO et à extraire dans `data/roboflow/` ; il n'est pas
redistribué ici. Codes et positions des plaques : `data/etiquettes_roboflow.csv`. La colonne `groupe` réunit les images
presque identiques, pour qu'un même camion ne soit jamais à la fois dans l'entraînement et la validation. Deux photos
présentes aussi dans nos tests ont été écartées. `python train_detector.py --controle` (idem pour `train.py` et
`train_cnn.py`) entraîne sans la partie validation.

## Limites connues / pistes
- Une seule vraie plaque avec X dans les tests : prévoir de nouvelles photos.
- « détection » = une zone a été trouvée, pas forcément la bonne plaque.
- Restent difficiles : plaques très inclinées ou minuscules, polices inhabituelles, fonds orange.
- Pour comparer : OCR de bout en bout (EasyOCR/Tesseract) ou CRNN sans segmentation.

## Crédits photos
Les vraies photos viennent de Wikimedia Commons (certaines réduites à 1920 px). Auteur, licence et lien de chaque
photo : `data/etiquettes_wikimedia.csv`, `data/sources_wikimedia.csv` et `data/etiquettes_test2.csv`.
Images d'entraînement supplémentaires (non redistribuées) : « ADR plates », adam-herold, Roboflow Universe, CC BY 4.0.
