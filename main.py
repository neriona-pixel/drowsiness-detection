"""
main.py : boucle principale de l'application (Rayhana).
Lancer depuis la racine du projet :  python main.py      (touche q = quitter)
"""

import time

import cv2

import config
from src.vision import process_frame
from src.decision import DecisionEngine
from src.alert import AlertManager, draw_status

# --- Modele de Salma : optionnel. S'il n'existe pas encore -> mode EAR seul ---
try:
    from src.model import predict_eye_state
    CNN_AVAILABLE = True
except Exception as exc:
    print(f"[main] CNN indisponible ({exc}) -> mode EAR seul")
    predict_eye_state = None
    CNN_AVAILABLE = False


def main():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam (fermer les autres applications qui l'utilisent).")
        return

    engine = DecisionEngine()
    alerts = AlertManager()
    use_cnn = CNN_AVAILABLE and config.USE_CNN
    fps, prev = 0.0, time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()

            # 1. Sofyan : mesures + images des yeux (image brute, jamais en miroir)
            vision = process_frame(frame)

            # 2. Salma : etat de chaque oeil (seulement si l'image existe)
            left = right = None
            if use_cnn and vision["face_found"]:
                try:
                    if vision["left_eye"] is not None:
                        left = predict_eye_state(vision["left_eye"])
                    if vision["right_eye"] is not None:
                        right = predict_eye_state(vision["right_eye"])
                except Exception as exc:
                    print(f"[main] Erreur CNN : {exc} -> mode EAR seul")
                    use_cnn = False
                    left = right = None

            # 3. Rayhana : decision
            info = engine.update(vision, left, right, now)

            # 4. Affichage et alertes (miroir seulement pour l'affichage)
            display = cv2.flip(frame, 1)
            display = alerts.trigger(info["level"], display, now,
                                     info["reason"], info["no_face_alert"])
            display = draw_status(display, info, vision, fps)
            cv2.imshow("Drowsiness Detection", display)

            # FPS lisses
            dt = now - prev
            prev = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        alerts.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()