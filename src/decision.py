"""
decision.py : moteur de decision (Rayhana).

Entrees  : le dictionnaire de Sofyan (process_frame) + les predictions de Salma
           (predict_eye_state) + l'heure `now` en secondes.
Sortie   : un dictionnaire avec le niveau d'alerte 0 / 1 / 2, la raison et les infos a afficher.
"""

from collections import deque

import config


class DecisionEngine:
    def __init__(self, cfg=config):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.ear_buf = deque(maxlen=self.cfg.EAR_SMOOTH_FRAMES)
        self.closed_since = None          # instant ou les yeux se sont fermes
        self.samples = deque()            # (instant, ferme?) pour le PERCLOS
        self.mar_high_since = None        # instant ou le MAR est devenu haut
        self.yawn_counted = False         # le baillement en cours est deja compte
        self.yawn_times = deque()         # instants des baillements recents
        self.yawn_alert_until = float("-inf")   # fin de l'avertissement 'baillements'
        self.no_face_since = None
        self.level = 0
        self.reason = ""
        self._last_high = None            # dernier instant ou le niveau brut >= niveau courant

    # ------------------------------------------------------------------
    def _pred_closed(self, pred):
        """True si la prediction de Salma dit 'closed' avec assez de confiance."""
        if pred is None:
            return None
        return (pred.get("state") == "closed"
                and pred.get("confidence", 1.0) >= self.cfg.CNN_CLOSED_THRESHOLD)

    def _eyes_closed(self, ear_s, left_pred, right_pred):
        """
        True / False / None (None = aucune information exploitable).
        Regle : ferme = (EAR lisse < seuil) OU (CNN dit ferme).
        CNN : on prend les yeux disponibles ; il faut que TOUS les yeux disponibles
        soient 'closed' (un seul oeil mal classe ne declenche pas).
        """
        ear_closed = None if ear_s is None else ear_s < self.cfg.EAR_THRESHOLD

        cnn_closed = None
        if self.cfg.USE_CNN:
            votes = [v for v in (self._pred_closed(left_pred),
                                 self._pred_closed(right_pred)) if v is not None]
            if votes:
                cnn_closed = all(votes)

        if ear_closed is None and cnn_closed is None:
            return None
        return bool(ear_closed) or bool(cnn_closed)

    def _perclos(self, now):
        """Retourne (perclos, duree_couverte) sur la fenetre glissante."""
        w = self.cfg.PERCLOS_WINDOW
        while self.samples and self.samples[0][0] < now - w:
            self.samples.popleft()
        pts = list(self.samples)
        closed_t = total = 0.0
        for (t0, c0), (t1, _) in zip(pts, pts[1:]):
            dt = min(t1 - t0, self.cfg.MAX_GAP)
            total += dt
            if c0:
                closed_t += dt
        perclos = closed_t / total if total > 0 else 0.0
        return perclos, total

    def _update_yawns(self, mar, now):
        c = self.cfg
        if mar is not None and mar > c.MAR_THRESHOLD:
            if self.mar_high_since is None:
                self.mar_high_since = now
            if (not self.yawn_counted
                    and now - self.mar_high_since >= c.YAWN_MIN_DURATION):
                self.yawn_times.append(now)
                self.yawn_counted = True
        else:
            self.mar_high_since = None
            self.yawn_counted = False
        while self.yawn_times and now - self.yawn_times[0] > c.YAWN_WINDOW:
            self.yawn_times.popleft()

        # 3 baillements recents -> avertissement de YAWN_ALERT_DURATION secondes,
        # puis le compteur repart de zero (sinon l'alerte resterait 5 minutes).
        if len(self.yawn_times) >= c.YAWN_COUNT_L1:
            self.yawn_alert_until = now + c.YAWN_ALERT_DURATION
            self.yawn_times.clear()

    def _apply_hold(self, raw, now, reason=""):
        """Le niveau monte tout de suite, mais ne redescend qu'apres LEVEL_HOLD secondes."""
        if self._last_high is None or raw >= self.level:
            self.level = raw
            self.reason = reason if raw > 0 else ""
            self._last_high = now
        elif now - self._last_high >= self.cfg.LEVEL_HOLD:
            self.level = raw
            self.reason = reason if raw > 0 else ""
        return self.level

    # ------------------------------------------------------------------
    def update(self, vision, left_pred, right_pred, now):
        c = self.cfg
        # ---- 1. Pas de visage ----
        # Visage absent != somnolence : niveau 0, simple message d'information.
        if not vision or not vision.get("face_found"):
            self.closed_since = None
            self.mar_high_since = None
            self.yawn_counted = False
            self.ear_buf.clear()
            if self.no_face_since is None:
                self.no_face_since = now
            absent = now - self.no_face_since
            self.level, self.reason, self._last_high = 0, "", None
            no_face_alert = c.NO_FACE_ALERT and absent >= c.NO_FACE_DELAY
            return {
                "face_found": False, "level": 0, "no_face_alert": no_face_alert,
                "eyes_closed": False, "closed_duration": 0.0, "perclos": 0.0,
                "yawn_count": len(self.yawn_times), "ear_smooth": None, "reason": "",
                "status_text": "VISAGE ABSENT" if no_face_alert else "PAS DE VISAGE",
            }
        self.no_face_since = None

        # ---- 2. EAR lisse ----
        ear = vision.get("ear")
        ear_s = None
        if ear is not None:
            self.ear_buf.append(ear)
            ear_s = sum(self.ear_buf) / len(self.ear_buf)

        # ---- 3. Yeux fermes ? ----
        closed = self._eyes_closed(ear_s, left_pred, right_pred)

        # ---- 4. Duree de fermeture (en secondes) ----
        if closed:
            if self.closed_since is None:
                self.closed_since = now
            closed_duration = now - self.closed_since
        else:
            self.closed_since = None
            closed_duration = 0.0

        # ---- 5. PERCLOS ----
        if closed is not None:
            self.samples.append((now, bool(closed)))
        perclos, covered = self._perclos(now)
        perclos_valid = covered >= c.PERCLOS_WARMUP

        # ---- 6. Baillements ----
        self._update_yawns(vision.get("mar"), now)

        # ---- 7. Niveau et raison ----
        reason = ""
        if closed_duration > c.CLOSED_L2:
            raw, reason = 2, "yeux fermes"
        elif perclos_valid and perclos > c.PERCLOS_L2:
            raw, reason = 2, "PERCLOS eleve"
        elif closed_duration > c.CLOSED_L1:
            raw, reason = 1, "yeux fermes"
        elif now < self.yawn_alert_until:
            raw, reason = 1, "baillements repetes"
        else:
            raw = 0
        level = self._apply_hold(raw, now, reason)

        return {
            "face_found": True, "level": level, "no_face_alert": False,
            "eyes_closed": bool(closed),
            "closed_duration": closed_duration, "perclos": perclos,
            "yawn_count": len(self.yawn_times), "ear_smooth": ear_s,
            "reason": self.reason,
            "status_text": ("NORMAL", "AVERTISSEMENT", "CRITIQUE")[level],
        }