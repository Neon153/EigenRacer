"""
Eingebaute, bewusst schwere Strecken.

Die Strecken sind als Polygon aus Eckpunkten beschrieben: (x, y, Kurvenradius, Breite).
`_poly` macht daraus Kontrollpunkte mit echten Kreisbögen, sodass Ecken scharf und Haarnadeln
eng werden (eine Catmull-Rom-Kurve durch wenige Punkte wäre überall weich gerundet).
"""
from __future__ import annotations

import math

import numpy as np

from .config import TRACK_DIR
from .track import Track, slug


def _poly(vertices, fill: float = 90.0):
    """Eckpunkte (x, y, Radius, Breite) -> Kontrollpunkte [x, y, Breite] mit Kreisbögen."""
    V = np.array([v[:2] for v in vertices], dtype=float)
    R = [v[2] for v in vertices]
    W = [v[3] for v in vertices]
    n = len(V)
    corners = []
    for i in range(n):
        a = V[i] - V[i - 1]
        b = V[(i + 1) % n] - V[i]
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        turn = math.acos(max(-1.0, min(1.0, float(a @ b))))
        tl = R[i] * math.tan(turn / 2)
        bis = b - a
        nb = np.linalg.norm(bis)
        if nb < 1e-9 or turn < 1e-3:
            corners.append((V[i], V[i], V[i], 0.0))
            continue
        bis /= nb
        center = V[i] + bis * (R[i] / math.cos(turn / 2))
        mid = center - bis * R[i]
        corners.append((V[i] - a * tl, mid, V[i] + b * tl, tl))
    pts = []
    for i in range(n):
        j = (i + 1) % n
        start, end = corners[i][2], corners[j][0]
        seg = np.linalg.norm(V[j] - V[i])
        if corners[i][3] + corners[j][3] > seg + 1e-6:
            raise ValueError(f"Radien an Ecke {i}/{j} zu groß für die Kante ({seg:.0f} m)")
        length = np.linalg.norm(end - start)
        k = int(length // fill)
        for m in range(1, k + 1):
            p = start + (end - start) * m / (k + 1)
            pts.append([p[0], p[1], W[i]])
        t1, mid, t2, _ = corners[j]
        if np.allclose(t1, t2):
            pts.append([t1[0], t1[1], W[j]])
        else:
            pts += [[t1[0], t1[1], W[j]], [mid[0], mid[1], W[j]], [t2[0], t2[1], W[j]]]
    return [[round(x, 1), round(y, 1), w] for x, y, w in pts]


def _serpentine():
    """Bergstraße: sieben Ebenen, sechs Haarnadeln (Radius 19 m), Rückweg mit Wechselkurven."""
    w = 10
    v = []
    y0, dy, xl, xr, levels = 560, 42, 100, 470, 7
    for lvl in range(levels):
        y = y0 - lvl * dy
        right = lvl % 2 == 0
        a, b = (xl, xr) if right else (xr, xl)
        mid = (a + b) / 2
        wig = 9 if lvl % 2 else -9
        if lvl == 0:
            v.append((140, y, 30, w))
        v.append((mid - 60 * (1 if right else -1), y + wig, 70, w))
        v.append((mid + 60 * (1 if right else -1), y - wig, 70, w))
        if lvl < levels - 1:
            v.append((b, y, 20, w))
            v.append((b, y - dy, 20, w))
    ytop = y0 - (levels - 1) * dy
    v += [(620, ytop, 28, w), (665, ytop + 65, 30, w), (615, ytop + 135, 30, w),
          (665, ytop + 205, 30, w), (650, 630, 25, w), (40, 630, 25, w), (40, y0, 25, w)]
    return _poly(v)


BUILTIN = {
    "Kurvenkönig": dict(
        description="Grand-Prix-Kurs: 600-m-Gerade in eine Haarnadel, schnelle S-Kurven, "
                    "enge Schikane, Doppel-Haarnadel. Bestraft spätes Bremsen.",
        points=_poly([
            (80, 80, 45, 14), (700, 80, 16, 13), (700, 150, 16, 12), (560, 150, 22, 12),
            (560, 260, 60, 12), (610, 330, 50, 12), (560, 400, 30, 11), (560, 440, 9, 11),
            (590, 455, 9, 11), (590, 500, 40, 12), (700, 560, 55, 13), (650, 640, 45, 13),
            (230, 640, 18, 12), (200, 600, 18, 12), (200, 450, 16, 12), (150, 450, 16, 12),
            (150, 600, 16, 12), (100, 600, 16, 12), (100, 420, 60, 12), (70, 280, 60, 12),
        ]),
    ),
    "Serpentinen": dict(
        description="Schmale Bergstraße mit sechs Haarnadeln, Wechselkurven auf jeder Ebene "
                    "und kurvigem Rückweg. Kaum eine Stelle für Vollgas.",
        points=_serpentine(),
    ),
    "Hochgeschwindigkeitsring": dict(
        description="Breiter, sehr schneller Ring: 700-m-Gerade in eine enge Haarnadel, "
                    "schnelle Schikanen, eine Schikane mitten auf der Gegengeraden.",
        points=_poly([
            (90, 100, 40, 16), (860, 100, 16, 15), (860, 170, 16, 13), (700, 170, 20, 13),
            (700, 280, 70, 14), (740, 370, 60, 14), (900, 450, 80, 16), (850, 600, 50, 16),
            (520, 600, 25, 14), (500, 575, 12, 12), (460, 575, 12, 12), (440, 600, 25, 14),
            (130, 600, 18, 14), (120, 500, 60, 15), (75, 330, 80, 16),
        ]),
    ),
    "Stadtkurs": dict(
        description="Enger Straßenkurs zwischen Häuserblocks: rechtwinklige Ecken, eine "
                    "Haarnadel am Hafen und ein schneller Knick. Mauern direkt am Fahrbahnrand.",
        points=_poly([
            (80, 90, 14, 11), (360, 90, 12, 10), (360, 250, 12, 10), (560, 250, 12, 10),
            (560, 90, 12, 10), (740, 90, 14, 10), (740, 420, 16, 10), (790, 440, 16, 10),
            (790, 500, 16, 10), (690, 500, 16, 10), (690, 380, 12, 10), (440, 380, 12, 10),
            (440, 520, 12, 10), (210, 520, 30, 11), (150, 470, 30, 10), (150, 330, 25, 10),
            (90, 270, 25, 10),
        ]),
    ),
}


def builtin_tracks() -> list[Track]:
    return [Track(name, d["points"], description=d["description"], builtin=True)
            for name, d in BUILTIN.items()]


def install_builtin(overwrite: bool = False) -> None:
    """Schreibt die eingebauten Strecken nach strecken/, falls sie dort fehlen."""
    TRACK_DIR.mkdir(exist_ok=True)
    for t in builtin_tracks():
        p = TRACK_DIR / f"{slug(t.name)}.json"
        if overwrite or not p.exists():
            t.save(p)
