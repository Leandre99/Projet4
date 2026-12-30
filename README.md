Projet 4 : reconnaissance du code de danger ADR

Le programme prend la photo d'un camion ou d'un wagon, cherche la plaque orange et lit les deux numéros : le code de danger en haut et le numéro ONU en bas.

Il trouve d'abord la plaque, la redresse, sépare les caractères puis les reconnaît. Pour la reconnaissance on compare trois modèles : SVM, Random Forest et un CNN.

Installation (il faut Python 3.11 ou plus récent) :

Récupérer le projet, puis l'ouvrir dans VS Code (Fichier > Ouvrir le dossier) :

    git clone https://github.com/Leandre99/Projet4.git

Ouvrir un terminal dans VS Code (Terminal > Nouveau terminal) et créer l'environnement virtuel :

    python -m venv .venv

L'activer sous Windows (PowerShell) :

    .venv\Scripts\Activate.ps1

Si PowerShell refuse à cause de l'exécution des scripts, taper d'abord cette ligne puis recommencer (elle ne vaut que pour ce terminal) :

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

L'activer sous Linux ou Mac :

    source .venv/bin/activate

Quand (.venv) s'affiche au début de la ligne, installer les bibliothèques :

    pip install -r requirements.txt

Dans VS Code, faire aussi Ctrl+Shift+P, "Python: Select Interpreter", et choisir celui du dossier .venv. L'environnement doit être activé à chaque nouveau terminal. Pour en sortir, taper deactivate.

Pour lire une plaque :

    python app.py data/real_test/X338_2988_w136.jpg --model cnn

On peut remplacer cnn par svm ou rf. Le résultat s'affiche dans le terminal et la photo annotée est enregistrée dans le dossier results. Il y a aussi une option --webcam, mais elle n'a pas encore été testée.

Les modèles entraînés sont déjà dans le dossier models. Pour refaire l'entraînement et les tests :

    python train.py
    python train_cnn.py
    python evaluate_real.py
    python robustness.py 150

La base contient 86 vraies photos pour l'entraînement (data/real), 39 pour un premier test (data/real_test) et 134 pour le test final (data/real_test2). Elles viennent de Wikimedia Commons, sauf 46 photos du test final qui viennent de Roboflow. Le nom de chaque photo donne le code de la plaque, par exemple 33_1203_n005.jpg. On a aussi généré des plaques, parce que certains caractères comme le X sont rares.

L'entraînement utilise en plus les images du jeu "ADR plates" de Roboflow et 108 photos de deux autres jeux. Elles sont trop lourdes pour être mises ici. Pour refaire le même entraînement, il faut les télécharger au format COCO et les mettre dans data/roboflow (les 108 photos dans data/roboflow/nouveau). Le script train_detector.py, qui entraîne la recherche de la plaque, en a besoin.

Sur les 134 photos du test final, le CNN lit 107 plaques en entier (80 %), Random Forest 104 et le SVM 102. Sur les 39 autres, c'est 33 pour le CNN, 29 pour Random Forest et 28 pour le SVM.

Le programme a encore du mal avec les plaques très petites, floues ou très penchées. Une seule vraie plaque de test contient un X, il faudrait donc plus de photos de ce type.

Les auteurs, licences et liens des photos sont dans data/etiquettes_wikimedia.csv, data/sources_wikimedia.csv et data/etiquettes_test2.csv. Les jeux Roboflow sont "ADR plates" (adam-herold), "ADR tankers detection" (masters-thesis-yolo-model) et "ADR labels and license plates detection" (masters-thesis-roboflow-model), tous sous licence CC BY 4.0.
