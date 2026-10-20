#### \# Vision par webcam

##### 

#### Module de vision du projet de détection de somnolence du conducteur.

#### Il lit les images de la webcam et en extrait les informations utiles

#### aux deux autres modules (CNN et décision).

#### 

#### Fichier : `src/vision.py`

#### 

#### \## Ce qui est fait

#### 

#### 1\. \*\*Détection du visage\*\* avec MediaPipe (FaceLandmarker) : on obtient

#### &#x20;  les points du visage (yeux, bouche, contour).

#### 2\. \*\*EAR\*\* (Eye Aspect Ratio) : un nombre qui mesure l'ouverture d'un œil.

#### &#x20;  Il est plus petit quand l'œil se ferme.

#### 3\. \*\*MAR\*\* (Mouth Aspect Ratio) : un nombre qui mesure l'ouverture de la

#### &#x20;  bouche. Il augmente quand on bâille.

#### 4\. \*\*Extraction des yeux\*\* : chaque œil est recadré puis redimensionné en

#### &#x20;  64×64 pixels, pour être donné au CNN.

#### 5\. \*\*Gestion de l'absence de visage\*\* : si personne n'est détecté, le module

#### &#x20;  renvoie des valeurs vides (`None`) au lieu de planter.

#### 

#### \## Comment l'utiliser

#### 

#### Une seule fonction est à appeler :

#### 

#### ```python

#### from src.vision import process\_frame

#### 

#### result = process\_frame(frame)   # frame : image brute de la webcam (OpenCV, BGR)

#### ```

#### 

#### \## Ce que la fonction renvoie

#### 

#### ```python

#### {

#### &#x20;   "face\_found": True,        # un visage est-il détecté ?

#### &#x20;   "ear": 0.29,               # ouverture des yeux (moyenne des deux yeux)

#### &#x20;   "mar": 0.05,               # ouverture de la bouche

#### &#x20;   "left\_eye": <image>,       # œil gauche du conducteur, 64x64

#### &#x20;   "right\_eye": <image>,      # œil droit du conducteur, 64x64

#### }

#### ```

#### 

#### Les 5 clés sont toujours présentes.

#### 

#### \## Format des images d'yeux

#### 

#### \- taille : 64 × 64 pixels

#### \- niveaux de gris, forme `(64, 64)`, valeurs de 0 à 255

#### \- orientation brute de la caméra (sans effet miroir)

#### \- `left\_eye` / `right\_eye` = œil gauche / droit \*\*du conducteur\*\*,

#### &#x20; pas le côté de l'image

#### 

#### \## Cas particuliers

#### 

#### \- \*\*Aucun visage détecté\*\* : `face\_found` vaut `False` et les 4 autres

#### &#x20; clés valent `None`.

#### \- \*\*Un œil mal recadré\*\* (trop près du bord de l'image) : seule sa clé

#### &#x20; vaut `None`.

#### 

#### Avant d'utiliser les valeurs, il faut donc tester `face\_found`, puis

#### `is not None` pour les images d'yeux.

#### 

#### \## Installation

#### 

#### ```bash

#### python -m venv venv

#### venv\\Scripts\\activate

#### pip install -r requirements.txt

#### ```

#### 

#### Le modèle de détection du visage doit se trouver dans

#### `models/face\_landmarker.task`.

#### 

#### \## Tester le module

#### 

#### Depuis la racine du projet :

#### 

#### ```bash

#### python src/vision.py

#### ```

#### 

#### \- la webcam s'affiche en miroir avec les points du visage, l'EAR et le MAR

#### \- une deuxième fenêtre montre les deux yeux en 64×64

#### \- touche `s` : sauvegarder des exemples d'yeux dans `samples/`

#### \- touche `q` : quitter

#### 

#### Fermer les autres applications qui utilisent la caméra avant de lancer.

