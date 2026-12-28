Projet 4 : reconnaissance du code de danger ADR

Le programme prend la photo d'un camion ou d'un wagon, cherche la plaque orange et lit les deux numéros : le code de danger en haut et le numéro ONU en bas.

Il trouve d'abord la plaque, la redresse, sépare les caractères puis les reconnaît. Pour la reconnaissance on compare trois modèles : SVM, Random Forest et un CNN.

Installation :

    pip install -r requirements.txt

Pour lire une plaque :

    python app.py data/real_test/X338_2988_w136.jpg --model cnn

On peut remplacer cnn par svm ou rf. Le résultat s'affiche dans le terminal et la photo annotée est enregistrée dans le dossier results. Il y a aussi une option --webcam, mais elle n'a pas encore été testée.

Les modèles entraînés sont déjà dans le dossier models. Pour refaire l'entraînement et les tests :

    python train.py
    python train_cnn.py
    python evaluate_real.py
    python robustness.py 150

La base contient 205 vraies photos trouvées sur Wikimedia Commons : 86 pour l'entraînement (data/real), 39 pour un premier test (data/real_test) et 80 pour le test final (data/real_test2). Le nom de chaque photo donne le code de la plaque, par exemple 33_1203_n005.jpg. On a aussi généré des plaques, parce que certains caractères comme le X sont rares.

L'entraînement utilise en plus les images du jeu "ADR plates" de Roboflow. Elles sont trop lourdes pour être mises ici. Pour refaire le même entraînement, il faut les télécharger au format COCO et les mettre dans data/roboflow. Le script train_detector.py, qui entraîne la recherche de la plaque, en a besoin.

Sur les 80 photos du test final, le CNN lit 60 plaques en entier (75 %), le SVM 59 et Random Forest 58. Sur les 39 autres, c'est 32 pour le CNN, 30 pour Random Forest et 29 pour le SVM.

Le programme a encore du mal avec les plaques très petites, floues ou très penchées. Une seule vraie plaque de test contient un X, il faudrait donc plus de photos de ce type.

Les auteurs, licences et liens des photos sont dans data/etiquettes_wikimedia.csv, data/sources_wikimedia.csv et data/etiquettes_test2.csv. Le jeu "ADR plates" est de adam-herold (Roboflow Universe, licence CC BY 4.0).
