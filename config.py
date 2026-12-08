"""
config.py : tous les seuils du projet (Rayhana).
Modifier ICI uniquement, jamais dans le code des autres fichiers.
"""

# ---------- Yeux ----------
EAR_THRESHOLD = 0.17        # oeil ferme si EAR lisse < seuil (a regler avec calibrate.py)
EAR_SMOOTH_FRAMES = 3       # moyenne glissante sur N images

# ---------- Bouche / baillements ----------
MAR_THRESHOLD = 0.31      # baillement si MAR > seuil (a REGLER avec calibrate.py)
YAWN_MIN_DURATION = 1.5     # secondes pendant lesquelles MAR doit rester haut
YAWN_WINDOW = 300.0         # fenetre de comptage des baillements (5 min)
YAWN_COUNT_L1 = 3           # nombre de baillements dans la fenetre -> niveau 1
YAWN_ALERT_DURATION = 10.0  # secondes d'avertissement apres 3 baillements, puis le compteur repart a 0

# ---------- Niveaux d'alerte ----------
CLOSED_L1 = 1.0             # yeux fermes > 1 s  -> niveau 1
CLOSED_L2 = 2.0             # yeux fermes > 2 s  -> niveau 2
PERCLOS_WINDOW = 60.0       # fenetre glissante du PERCLOS (secondes)
PERCLOS_L2 = 0.30           # PERCLOS > 0.30 -> niveau 2
PERCLOS_WARMUP = 20.0       # le PERCLOS ne declenche qu'apres 20 s de donnees
LEVEL_HOLD = 1.0            # le niveau ne redescend qu'apres 1 s (evite le clignotement)
MAX_GAP = 1.0               # un trou > 1 s entre deux images n'est pas compte dans le PERCLOS

# ---------- CNN (Salma) ----------
USE_CNN = True              # False = EAR seul (plan B)
CNN_CLOSED_THRESHOLD = 0.5  # confiance minimale pour accepter 'closed'

# ---------- Absence de visage ----------
NO_FACE_ALERT = True        # avertir si aucun visage pendant un moment
NO_FACE_DELAY = 3.0         # secondes

# ---------- Alertes ----------
BEEP_COOLDOWN = 2.0         # secondes minimum entre deux bips (niveau 1)

# ---------- Camera ----------
CAMERA_INDEX = 0