"""
model.py : classification ouvert / ferme d'un oeil (Salma).

Fonction publique : predict_eye_state(img)
    entree : ndarray (64, 64), uint8, niveaux de gris (image de vision.py)
    sortie : {"state": "open" | "closed", "confidence": float entre 0 et 1}

Le modele TFLite est lu avec OpenCV (deja dans requirements.txt) :
pas besoin d'installer TensorFlow pour lancer l'application.
"""

import os

import cv2
import numpy as np

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "models", "eye_model.tflite")

# Charge UNE SEULE FOIS, a l'import. Si le fichier manque, l'erreur est
# attrapee par main.py qui passe en mode EAR seul.
# np.fromfile : fonctionne aussi si le chemin contient des accents (Windows).
_net = cv2.dnn.readNetFromTFLite(np.fromfile(_MODEL_PATH, dtype=np.uint8))


def predict_eye_state(img):
    """Retourne l'etat d'un oeil et la confiance DANS cet etat."""
    if img is None or img.shape != (64, 64) or img.dtype != np.uint8:
        raise ValueError("image attendue : (64, 64) uint8 en niveaux de gris")

    # Pretraitement identique a l'entrainement : float32 entre 0 et 1
    x = img.astype(np.float32) / 255.0
    _net.setInput(x.reshape(1, 1, 64, 64))      # OpenCV : (lot, canal, h, l)
    p_closed = float(_net.forward().ravel()[0])  # sortie sigmoide
    p_closed = min(max(p_closed, 0.0), 1.0)

    if p_closed >= 0.5:
        return {"state": "closed", "confidence": p_closed}
    return {"state": "open", "confidence": 1.0 - p_closed}
