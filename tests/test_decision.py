"""Tests du moteur de decision avec des donnees simulees (horodatages injectes)."""
from src.decision import DecisionEngine

HIGH, LOW = 0.30, 0.10      # EAR yeux ouverts / fermes (seuil = 0.22)
FPS = 10


def vis(ear=HIGH, mar=0.10, face=True):
    if not face:
        return {"face_found": False, "ear": None, "mar": None,
                "left_eye": None, "right_eye": None}
    return {"face_found": True, "ear": ear, "mar": mar,
            "left_eye": None, "right_eye": None}


def feed(engine, t, duration, ear=HIGH, mar=0.10, face=True, left=None, right=None):
    """Envoie des images pendant `duration` secondes. Retourne (nouveau_t, dernier_info)."""
    info = None
    for _ in range(int(round(duration * FPS))):
        info = engine.update(vis(ear, mar, face), left, right, t)
        t += 1.0 / FPS
    return t, info


def test_normal():
    e = DecisionEngine()
    t, info = feed(e, 0.0, 10)
    assert info["level"] == 0 and info["status_text"] == "NORMAL"


def test_blink_is_not_alert():
    e = DecisionEngine()
    t, info = feed(e, 0.0, 3)
    t, info = feed(e, t, 0.2, ear=LOW)
    t, info = feed(e, t, 3)
    assert info["level"] == 0


def test_eyes_closed_level1_then_level2():
    e = DecisionEngine()
    t, info = feed(e, 0.0, 3)
    t, info = feed(e, t, 1.3, ear=LOW)
    assert info["level"] == 1
    t, info = feed(e, t, 1.0, ear=LOW)          # total ~2.3 s
    assert info["level"] == 2


def test_level_goes_back_down_after_hold():
    e = DecisionEngine()
    t, _ = feed(e, 0.0, 2)
    t, info = feed(e, t, 2.5, ear=LOW)
    assert info["level"] == 2
    t, info = feed(e, t, 2.0)                   # yeux rouverts > LEVEL_HOLD
    assert info["level"] == 0


def test_perclos_triggers_level2_without_long_closure():
    e = DecisionEngine()
    t = 0.0
    for _ in range(25):                         # cycles de 2 s : 0.7 s ferme -> ~35 %
        t, info = feed(e, t, 1.3)
        t, info = feed(e, t, 0.7, ear=LOW)
    assert info["closed_duration"] < 1.0        # aucune fermeture longue
    assert info["perclos"] > 0.30
    assert info["level"] == 2


def test_perclos_not_used_during_warmup():
    e = DecisionEngine()
    t = 0.0
    for _ in range(3):                          # ~6 s seulement
        t, _ = feed(e, t, 1.3)
        t, info = feed(e, t, 0.7, ear=LOW)
    assert info["level"] == 0


def test_yawns_level1():
    e = DecisionEngine()
    t = 0.0
    for i in range(2):
        t, info = feed(e, t, 5)
        t, info = feed(e, t, 1.7, mar=0.9)
        assert info["yawn_count"] == i + 1
        assert info["level"] == 0
    t, info = feed(e, t, 5)
    t, info = feed(e, t, 1.7, mar=0.9)          # 3e baillement
    assert info["level"] == 1 and info["reason"] == "baillements repetes"


def test_yawn_warning_ends_by_itself():
    e = DecisionEngine()
    t = 0.0
    for i in range(3):
        t, info = feed(e, t, 5)
        t, info = feed(e, t, 1.7, mar=0.9)
    assert info["level"] == 1
    t, info = feed(e, t, 13)                    # > YAWN_ALERT_DURATION + LEVEL_HOLD
    assert info["level"] == 0 and info["yawn_count"] == 0


def test_short_mouth_opening_is_not_a_yawn():
    e = DecisionEngine()
    t, _ = feed(e, 0.0, 2)
    t, info = feed(e, t, 0.8, mar=0.9)
    t, info = feed(e, t, 2)
    assert info["yawn_count"] == 0


def test_no_face_resets_timer_and_does_not_crash():
    e = DecisionEngine()
    t, _ = feed(e, 0.0, 2)
    t, info = feed(e, t, 1.5, ear=LOW)
    t, info = feed(e, t, 0.5, face=False)
    assert info["face_found"] is False
    t, info = feed(e, t, 0.5, ear=LOW)
    assert info["closed_duration"] < 1.0        # le minuteur est reparti de zero


def test_no_face_is_not_drowsiness():
    e = DecisionEngine()
    t, _ = feed(e, 0.0, 1)
    t, info = feed(e, t, 4, face=False)
    assert info["level"] == 0
    assert info["no_face_alert"] is True
    assert info["status_text"] == "VISAGE ABSENT"


def test_no_face_short_gives_no_message():
    e = DecisionEngine()
    t, _ = feed(e, 0.0, 1)
    t, info = feed(e, t, 1, face=False)
    assert info["level"] == 0 and info["no_face_alert"] is False


def test_one_eye_missing_cnn_closed():
    e = DecisionEngine()
    closed = {"state": "closed", "confidence": 0.9}
    t, info = feed(e, 0.0, 1.5, ear=HIGH, left=closed, right=None)
    assert info["eyes_closed"] is True and info["level"] == 1


def test_one_eye_closed_other_open_is_not_closed():
    e = DecisionEngine()
    t, info = feed(e, 0.0, 3, left={"state": "closed", "confidence": 0.9},
                   right={"state": "open", "confidence": 0.9})
    assert info["eyes_closed"] is False and info["level"] == 0


def test_low_confidence_cnn_ignored():
    e = DecisionEngine()
    t, info = feed(e, 0.0, 3, left={"state": "closed", "confidence": 0.3},
                   right={"state": "closed", "confidence": 0.3})
    assert info["eyes_closed"] is False


def test_everything_none_does_not_crash():
    e = DecisionEngine()
    for i in range(20):
        info = e.update({"face_found": True, "ear": None, "mar": None,
                         "left_eye": None, "right_eye": None}, None, None, i / FPS)
    assert info["eyes_closed"] is False and info["level"] == 0


def test_cnn_disabled_uses_ear_only():
    import config
    old = config.USE_CNN
    config.USE_CNN = False
    try:
        e = DecisionEngine()
        closed = {"state": "closed", "confidence": 0.99}
        t, info = feed(e, 0.0, 3, ear=HIGH, left=closed, right=closed)
        assert info["eyes_closed"] is False
    finally:
        config.USE_CNN = old