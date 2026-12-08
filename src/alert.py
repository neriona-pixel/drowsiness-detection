"""
alert.py : alertes visuelles et sonores (Rayhana).

Niveau 1 : message orange + bip court (avec delai entre deux bips)
Niveau 2 : bordure rouge + alarme continue
Si aucune sortie audio n'est disponible, l'application continue avec le visuel seul.
"""

import time

import cv2
import numpy as np

import config

try:
    import pygame
    pygame.mixer.init(frequency=22050, size=-16, channels=1)
    _AUDIO = True
except Exception as exc:                       # pas de pygame ou pas de carte son
    print(f"[alert] Son desactive : {exc}")
    _AUDIO = False


def _make_tone(freq, duration, volume=0.5):
    rate, _, channels = pygame.mixer.get_init()
    t = np.linspace(0, duration, int(rate * duration), endpoint=False)
    wave = (np.sin(2 * np.pi * freq * t) * 32767 * volume).astype(np.int16)
    if channels == 2:
        wave = np.column_stack([wave, wave])
    return pygame.sndarray.make_sound(wave)


class AlertManager:
    def __init__(self):
        self.beep = None
        self.alarm = None
        self._alarm_on = False
        self._last_beep = 0.0
        if _AUDIO:
            try:
                self.beep = _make_tone(880, 0.25)
                self.alarm = _make_tone(1200, 0.5, volume=0.8)
            except Exception as exc:
                print(f"[alert] Impossible de creer les sons : {exc}")

    # --------------------------------------------------------------
    def _stop_alarm(self):
        if self._alarm_on and self.alarm is not None:
            self.alarm.stop()
        self._alarm_on = False

    def trigger(self, level, frame, now=None, reason="", no_face=False):
        now = time.time() if now is None else now
        h, w = frame.shape[:2]

        # Visage absent : message jaune, pas d'alarme, pas de bip
        if no_face:
            self._stop_alarm()
            cv2.putText(frame, "VISAGE NON DETECTE : placez-vous face a la camera",
                        (20, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return frame

        if level >= 2:
            if self.alarm is not None and not self._alarm_on:
                self.alarm.play(loops=-1)
            self._alarm_on = True
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 14)
            cv2.putText(frame, f"ALERTE : {reason or 'yeux fermes'}", (20, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        else:
            self._stop_alarm()
            if level == 1:
                if self.beep is not None and now - self._last_beep >= config.BEEP_COOLDOWN:
                    self.beep.play()
                    self._last_beep = now
                cv2.putText(frame, f"ATTENTION : {reason or 'vigilance'}", (20, h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
        return frame

    def close(self):
        self._stop_alarm()
        if _AUDIO:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


def draw_status(frame, info, vision, fps):
    """Affiche FPS, niveau, EAR, MAR, PERCLOS en haut a gauche."""
    colors = {0: (0, 200, 0), 1: (0, 165, 255), 2: (0, 0, 255)}
    ear = vision.get("ear") if vision else None
    mar = vision.get("mar") if vision else None
    lines = [
        f"{info['status_text']}  (niveau {info['level']})",
        f"FPS: {fps:.1f}",
        f"EAR: {ear:.2f}" if ear is not None else "EAR: --",
        f"MAR: {mar:.2f}" if mar is not None else "MAR: --",
        f"PERCLOS: {info['perclos']:.2f}",
        f"Yeux fermes: {info['closed_duration']:.1f} s",
        f"Baillements (5 min): {info['yawn_count']}",
    ]
    y = 28
    for i, text in enumerate(lines):
        if i == 0:
            color = (0, 255, 255) if info.get("no_face_alert") else colors[info["level"]]
        else:
            color = (255, 255, 255)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y += 26
    return frame