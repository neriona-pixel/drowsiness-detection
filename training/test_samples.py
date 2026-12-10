"""
Teste src/model.py sur de vraies images de la webcam (Salma).

1. python src/vision.py        (touche s pour sauvegarder, q pour quitter)
2. ranger les images dans samples/open/ et samples/closed/
3. depuis la racine :  python -m training.test_samples
"""
import glob
import time

import cv2

from src.model import predict_eye_state

total = correct = 0
elapsed = 0.0
for label in ("open", "closed"):
    files = sorted(glob.glob(f"samples/{label}/*.png"))
    good = 0
    for path in files:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        t0 = time.perf_counter()
        out = predict_eye_state(img)
        elapsed += time.perf_counter() - t0
        assert out["state"] in ("open", "closed"), out
        assert isinstance(out["confidence"], float), out
        assert 0.0 <= out["confidence"] <= 1.0, out
        good += out["state"] == label
    print(f"{label:6s} : {good}/{len(files)} corrects")
    total += len(files)
    correct += good

if total:
    print(f"Accuracy webcam : {100 * correct / total:.1f} %")
    print(f"Temps moyen par oeil : {1000 * elapsed / total:.1f} ms")
else:
    print("Aucune image dans samples/open/ ou samples/closed/")
