"""Zentrale Konstanten: Pfade, Fahrzeugphysik, Sensoren, Belohnung."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACK_DIR = ROOT / "strecken"
MODEL_DIR = ROOT / "modelle"

# --------------------------------------------------------------------------- Simulation
PHYS_DT = 1.0 / 60.0          # Physik-Zeitschritt (s)
ACTION_REPEAT = 3             # KI entscheidet alle 3 Physikschritte -> 20 Entscheidungen/s
CTRL_DT = PHYS_DT * ACTION_REPEAT
GRID_CELL = 0.5               # Auflösung der Strecken-Raster (m)
CENTER_DS = 1.0               # Abstand der Mittellinienpunkte (m)


@dataclass
class CarParams:
    """Fahrphysik (SI-Einheiten). Gilt für KI und Spieler gleichermaßen."""
    length: float = 4.4
    width: float = 2.0
    wheelbase: float = 2.6
    v_max: float = 66.0            # theoretische Höchstgeschwindigkeit; praktisch ~57 m/s ≈ 205 km/h
    engine_acc: float = 9.0        # Beschleunigung aus dem Stand (m/s²)
    brake_acc: float = 15.0        # Bremsverzögerung (m/s²)
    reverse_acc: float = 5.0
    reverse_max: float = 8.0
    rolling: float = 0.04          # Roll- und Luftwiderstand (1/s)
    grip: float = 15.0             # maximale Querbeschleunigung (m/s²) ~ 1,5 g
    max_steer: float = math.radians(32)
    steer_speed_ref: float = 22.0  # ab hier wird der maximale Lenkwinkel kleiner (m/s)
    steer_rate: float = 4.0        # wie schnell das Lenkrad folgt (1/s, Vollausschlag in 0,25 s)
    scrub: float = 0.35            # Geschwindigkeitsverlust beim Rutschen
    circle_r: float = 1.05         # Kollisionskreise (zwei pro Auto)
    circle_off: float = 1.2        # Abstand der Kreise von der Fahrzeugmitte
    restitution_car: float = 0.25
    restitution_wall: float = 0.25
    wall_friction: float = 0.55    # Anteil der Tangentialgeschwindigkeit, der beim Wandkontakt bleibt


CAR = CarParams()

# --------------------------------------------------------------------------- Sensoren
RAY_ANGLES_DEG = [-90, -60, -40, -25, -15, -8, -3, 0, 3, 8, 15, 25, 40, 60, 90]
RAY_RANGE = 120.0
RAY_STEPS = 36
LOOKAHEAD = [8, 16, 28, 44, 64, 90, 120]   # Streckenverlauf voraus (m)
N_OPPONENTS = 3                            # nächste Gegner in der Beobachtung
OPP_RANGE = 50.0


def obs_dim() -> int:
    return len(RAY_ANGLES_DEG) + N_OPPONENTS * 7 + 9 + len(LOOKAHEAD) * 3


# --------------------------------------------------------------------------- Belohnung
@dataclass
class RewardParams:
    progress: float = 0.1          # pro Meter Fortschritt entlang der Strecke
    crash: float = -10.0           # Wandkontakt (Training)
    stuck: float = -3.0            # steht oder fährt falsch herum
    car_hit: float = -0.08         # pro m/s Aufprallgeschwindigkeit bei Auto-Kontakt
    overtake: float = 0.5          # pro gewonnener Position in der Trainingsgruppe
    step: float = -0.005           # kleine Zeitstrafe pro Entscheidung

    def to_dict(self):
        return asdict(self)


DEFAULT_REWARD = RewardParams()

# --------------------------------------------------------------------------- Darstellung
CAR_COLORS = [   # bewusst ohne Gelb – Gelb ist dem Spieler vorbehalten
    (230, 57, 70), (69, 123, 230), (46, 196, 182), (235, 235, 240), (155, 93, 229),
    (241, 91, 181), (0, 187, 249), (251, 133, 0), (131, 197, 93), (165, 115, 75),
]
PLAYER_COLOR = (255, 214, 10)


def device_name(pref: str = "auto") -> str:
    import torch
    if pref == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def ensure_dirs():
    TRACK_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
