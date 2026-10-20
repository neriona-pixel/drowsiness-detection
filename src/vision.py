"""
vision.py : module de vision (Sofyan)

Fonction publique : process_frame(frame)
Retourne un dictionnaire :
    {
        "face_found": bool,
        "ear": float | None,
        "mar": float | None,
        "left_eye": ndarray 64x64 | None,
        "right_eye": ndarray 64x64 | None,
    }
"""

import os

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

EYE_SIZE = 64  # taille fixée avec l'équipe : 64 x 64

# Chemin du modèle : ../models/face_landmarker.task
_MODEL_PATH = os.path.join( os.path.dirname(os.path.abspath(__file__)),"..", "models", "face_landmarker.task",
)

# Le détecteur est créé une seule fois (pas à chaque image)

_options = mp_vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=_MODEL_PATH),
    running_mode=mp_vision.RunningMode.IMAGE,
    num_faces=1,                              # un seul conducteur
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

_landmarker = mp_vision.FaceLandmarker.create_from_options(_options)


def detect_face_landmarks(frame):

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe attend du RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = _landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None

    face = result.face_landmarks[0]
    points = np.array(
        [(lm.x * w, lm.y * h) for lm in face],
        dtype=np.float32,
    )
    return points

# "left"/"right" = œil du CONDUCTEUR (pas le côté de l'image)
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]    # œil droite du conducteur
LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]    # œil gauche du conducteur

def compute_ear(eye_points):
    """
    Calcule l'EAR d'un œil.

    eye_points : tableau (6, 2), les points p1..p6 dans l'ordre ci-dessus
    retourne : float (≈ 0.25-0.35 yeux ouverts, < 0.2 yeux fermés)
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horizontal = 2.0 * np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.0
    return float(vertical / horizontal)

# Points de la bouche (MediaPipe), lèvre intérieure
MOUTH_IDX = [78, 308, 81, 178, 13, 14, 311, 402]

def compute_mar(mouth_points):
    """
    Calcule le MAR (ouverture de la bouche).

    mouth_points : tableau (8, 2) dans l'ordre de MOUTH_IDX
    retourne : float (bas = bouche fermée, haut = bâillement)
    """
    corner_l, corner_r = mouth_points[0], mouth_points[1]
    v1 = np.linalg.norm(mouth_points[2] - mouth_points[3])
    v2 = np.linalg.norm(mouth_points[4] - mouth_points[5])
    v3 = np.linalg.norm(mouth_points[6] - mouth_points[7])
    horizontal = np.linalg.norm(corner_l - corner_r)
    if horizontal == 0:
        return 0.0
    return float((v1 + v2 + v3) / (3.0 * horizontal))


EYE_MARGIN = 1.5        # côté du carré = taille de l'œil × ce facteur
EYE_GRAYSCALE = True    # True : (64, 64) niveaux de gris / False : (64, 64, 3) BGR


def extract_eye(frame, eye_points):
    """
    Recadre un œil et le redimensionne en 64x64.

    frame : image BGR brute (OpenCV)
    eye_points : tableau (6, 2), points de l'œil en pixels
    retourne : tableau uint8 (64, 64) si EYE_GRAYSCALE, sinon (64, 64, 3) BGR,
               ou None si le recadrage sort de l'image.
    """
    x_min, y_min = eye_points.min(axis=0)
    x_max, y_max = eye_points.max(axis=0)
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    half = max(x_max - x_min, y_max - y_min) * EYE_MARGIN / 2

    x1, y1 = int(round(cx - half)), int(round(cy - half))
    x2, y2 = int(round(cx + half)), int(round(cy + half))

    h, w = frame.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h or (x2 - x1) < 8:
        return None

    crop = frame[y1:y2, x1:x2]
    if EYE_GRAYSCALE:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_AREA)



def process_frame(frame):
    points = detect_face_landmarks(frame)

    if points is None:
        return {
            "face_found": False,
            "ear": None,
            "mar": None,
            "left_eye": None,
            "right_eye": None,
        }

    left_pts = points[LEFT_EYE_IDX]
    right_pts = points[RIGHT_EYE_IDX]

    ear = (compute_ear(left_pts) + compute_ear(right_pts)) / 2
    mar = compute_mar(points[MOUTH_IDX])

    return {
        "face_found": True,
        "ear": float(ear),
        "mar": float(mar),
        "left_eye": extract_eye(frame, left_pts),
        "right_eye": extract_eye(frame, right_pts),
    }


if __name__ == "__main__":
    # Test : EAR, MAR et yeux 64x64 ; touche "s" = sauvegarder, "q" = quitter
    os.makedirs("samples", exist_ok=True)       # AJOUT
    count = 0                                   # AJOUT

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam")
        raise SystemExit

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        points = detect_face_landmarks(frame)      # image brute

        # l'affichage dans la fenetre
        display = frame.copy()
        left_eye = right_eye = None                # AJOUT
        if points is not None:
            ear_left = compute_ear(points[LEFT_EYE_IDX])
            ear_right = compute_ear(points[RIGHT_EYE_IDX])
            ear = (ear_left + ear_right) / 2
            mar = compute_mar(points[MOUTH_IDX])

            # AJOUT : extraction des yeux (image brute, pas la copie dessinée)
            left_eye = extract_eye(frame, points[LEFT_EYE_IDX])
            right_eye = extract_eye(frame, points[RIGHT_EYE_IDX])

            # affichage de tous les points du visage (petits, verts)
            for x, y in points:
                cv2.circle(display, (int(x), int(y)), 1, (0, 255, 0), -1)

            # affichage des points du mar et de ear
            for idx in MOUTH_IDX:
                x, y = points[idx]
                cv2.circle(display, (int(x), int(y)), 3, (0, 0, 255), -1)

            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                x, y = points[idx]
                cv2.circle(display, (int(x), int(y)), 3, (0, 0, 255), -1)

            # affichage du text du mar et de ear
            text = f"EAR={ear:.2f}  MAR={mar:.2f}"
        else:
            text = "Aucun visage"

        display = cv2.flip(display, 1)             # miroir après le dessin
        cv2.putText(display, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Test EAR", display)

        # Fenêtre des yeux : gauche | droit (noir si None), agrandie x3
        blank = np.zeros((EYE_SIZE, EYE_SIZE) + (() if EYE_GRAYSCALE else (3,)),
                         dtype=np.uint8)
        # miroir pour l'AFFICHAGE seulement (left_eye / right_eye restent inchangés)
        left_show = cv2.flip(left_eye, 1) if left_eye is not None else blank
        right_show = cv2.flip(right_eye, 1) if right_eye is not None else blank
        pair = np.hstack([left_show, right_show])
        cv2.imshow("Yeux 64x64 (gauche | droit)",
                   cv2.resize(pair, None, fx=3, fy=3,
                              interpolation=cv2.INTER_NEAREST))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("s") and left_eye is not None and right_eye is not None:
            cv2.imwrite(f"samples/left_{count:03d}.png", left_eye)
            cv2.imwrite(f"samples/right_{count:03d}.png", right_eye)
            count += 1
            print(f"Exemples sauvegardés : {count}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()