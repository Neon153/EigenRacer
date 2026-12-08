"""
Rennstrecken: Kontrollpunkte -> geschlossene Catmull-Rom-Kurve (Mittellinie) mit Breite,
Prüfung auf Fahrbarkeit und "Backen" in Raster für die schnelle Simulation:

  sdf    : Abstand zur nächsten Streckenbegrenzung (m), positiv = auf der Strecke
  sfield : Position entlang der Strecke (m ab Start/Ziel) für jede Rasterzelle, -1 = abseits
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import CENTER_DS, GRID_CELL, TRACK_DIR

MIN_WIDTH, MAX_WIDTH = 7.0, 30.0
WALL_GAP = 6.0            # Mindestabstand zwischen zwei Streckenteilen (Platz für die Mauer)


@dataclass
class TrackGrid:
    origin: np.ndarray     # (x0, y0) der Zelle [0,0]
    cell: float
    sdf: np.ndarray        # (H, W) float32
    sfield: np.ndarray     # (H, W) float32


def _catmull_rom_closed(P: np.ndarray, W: np.ndarray, spacing: float = 0.5):
    """Zentripetale Catmull-Rom-Kurve durch alle Punkte (geschlossen). Liefert dichte Punkte + Breiten."""
    n = len(P)
    pts, wid = [], []
    for i in range(n):
        p0, p1, p2, p3 = P[(i - 1) % n], P[i], P[(i + 1) % n], P[(i + 2) % n]
        w1, w2 = W[i], W[(i + 1) % n]

        def tj(ti, a, b):
            return ti + max(np.linalg.norm(b - a), 1e-6) ** 0.5

        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        seg_len = np.linalg.norm(p2 - p1)
        k = max(2, int(math.ceil(seg_len / spacing)))
        t = np.linspace(t1, t2, k, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        u = ((t - t1) / (t2 - t1))[:, 0]
        u = u * u * (3 - 2 * u)                    # weicher Breitenübergang ohne Überschwingen
        pts.append(c)
        wid.append(w1 + (w2 - w1) * u)
    return np.concatenate(pts), np.concatenate(wid)


class Track:
    def __init__(self, name: str, points, start: int = 0, reverse: bool = False,
                 description: str = "", builtin: bool = False):
        self.name = name
        self.points = [list(map(float, p)) for p in points]     # [x, y, breite]
        self.start = int(start)
        self.reverse = bool(reverse)
        self.description = description
        self.builtin = builtin
        self._built = False
        self._grid: TrackGrid | None = None

    # ------------------------------------------------------------------ Geometrie
    def ordered_points(self) -> np.ndarray:
        P = np.array(self.points, dtype=np.float64)
        if len(P) == 0:
            return P.reshape(0, 3)
        P = np.roll(P, -(self.start % len(P)), axis=0)
        if self.reverse:
            P = np.concatenate([P[:1], P[1:][::-1]])
        return P

    def build(self) -> "Track":
        P = self.ordered_points()
        if len(P) < 4:
            raise ValueError("Mindestens 4 Punkte nötig.")
        dense, wd = _catmull_rom_closed(P[:, :2], P[:, 2])
        seg = np.linalg.norm(np.roll(dense, -1, axis=0) - dense, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(cum[-1])
        M = max(16, int(round(L / CENTER_DS)))
        s = np.linspace(0.0, L, M, endpoint=False)
        closed = np.vstack([dense, dense[:1]])
        wclosed = np.concatenate([wd, wd[:1]])
        cx = np.interp(s, cum, closed[:, 0])
        cy = np.interp(s, cum, closed[:, 1])
        hw = np.interp(s, cum, wclosed) / 2.0
        center = np.stack([cx, cy], 1)
        d = np.roll(center, -1, axis=0) - np.roll(center, 1, axis=0)
        tangent = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        ang = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
        dang = np.gradient(ang) / (L / M)
        k = np.ones(5) / 5.0                         # leicht glätten
        curv = np.convolve(np.concatenate([dang[-2:], dang, dang[:2]]), k, mode="valid")
        self.length = L
        self.ds = L / M
        self.center = center
        self.hw = hw
        self.tangent = tangent
        self.normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
        self.curvature = curv
        self.s = s
        self.left = center + self.normal * hw[:, None]
        self.right = center - self.normal * hw[:, None]
        self._built = True
        self._grid = None
        return self

    def ensure_built(self):
        if not self._built:
            self.build()

    def bounds(self, margin: float = 0.0):
        self.ensure_built()
        allp = np.vstack([self.left, self.right])
        lo, hi = allp.min(0) - margin, allp.max(0) + margin
        return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])

    # ------------------------------------------------------------------ Prüfung
    def validate(self) -> tuple[list[tuple[str, tuple]], list[str]]:
        """Liefert (Fehler mit Position, Hinweise). Ohne Fehler ist die Strecke fahrbar."""
        errors, notes = [], []
        if len(self.points) < 4:
            return [("Mindestens 4 Punkte nötig.", (0, 0))], notes
        try:
            self.build()
        except Exception as e:  # noqa: BLE001
            return [(f"Kurve nicht berechenbar: {e}", (0, 0))], notes
        if self.length < 400:
            errors.append((f"Strecke zu kurz ({self.length:.0f} m, mindestens 400 m).", tuple(self.center[0])))
        w = self.hw * 2
        if w.min() < MIN_WIDTH - 0.01 or w.max() > MAX_WIDTH + 0.01:
            errors.append((f"Breite muss zwischen {MIN_WIDTH:.0f} und {MAX_WIDTH:.0f} m liegen.", tuple(self.center[int(np.argmin(w))])))
        # Kurvenradius: innerer Rand darf sich nicht überschlagen
        radius = 1.0 / np.maximum(np.abs(self.curvature), 1e-6)
        bad = np.where(radius < self.hw + 1.0)[0]
        if len(bad):
            i = bad[np.argmin(radius[bad])]
            errors.append((f"Kurve zu eng für die Breite (Radius {radius[i]:.1f} m bei {self.hw[i] * 2:.0f} m Breite).".replace(".", ",", 1),
                           tuple(self.center[i])))
        # Abstand nicht benachbarter Streckenteile: grob mit jedem 4. Punkt suchen, dann genau prüfen
        C, H, M = self.center, self.hw, len(self.center)
        k = 4
        idx = np.arange(0, M, k)
        Cs, Hs = C[idx], H[idx]
        d = np.linalg.norm(Cs[:, None, :] - Cs[None, :, :], axis=2)
        loop = np.abs(idx[:, None] - idx[None, :])
        loop = np.minimum(loop, M - loop) * self.ds
        need = Hs[:, None] + Hs[None, :] + WALL_GAP
        near = loop > np.maximum(40.0, 2.5 * need)
        cand = np.argwhere(near & (d < need + k * self.ds))
        found = None
        if len(cand):
            off = np.arange(-k, k + 1)
            ia = (idx[cand[:, 0]][:, None] + off[None, :]) % M          # (n, 2k+1)
            ib = (idx[cand[:, 1]][:, None] + off[None, :]) % M
            dd = np.linalg.norm(C[ia][:, :, None, :] - C[ib][:, None, :, :], axis=3)
            nn = H[ia][:, :, None] + H[ib][:, None, :] + WALL_GAP
            hit = (dd < nn).any(axis=(1, 2))
            if hit.any():
                a, b = cand[int(np.argmax(hit))]
                found = (int(idx[a]), int(idx[b]))
        if found:
            i, j = found
            p = (C[i] + C[j]) / 2
            errors.append(("Streckenteile liegen zu dicht beieinander oder kreuzen sich.", tuple(p)))
        if not errors:
            notes.append(f"Länge {self.length:.0f} m, Breite {w.min():.0f}–{w.max():.0f} m, "
                         f"engster Radius {radius.min():.0f} m")
        return errors, notes

    # ------------------------------------------------------------------ Raster
    def grid(self) -> TrackGrid:
        if self._grid is None:
            self._grid = self.bake()
        return self._grid

    def bake(self, cell: float = GRID_CELL, margin: float = 4.0) -> TrackGrid:
        self.ensure_built()
        C, HW, S, M = self.center, self.hw, self.s, len(self.center)
        reach = HW.max() + margin
        lo = C.min(0) - reach - 2
        hi = C.max(0) + reach + 2
        Wd = int(math.ceil((hi[0] - lo[0]) / cell))
        Hd = int(math.ceil((hi[1] - lo[1]) / cell))
        best_d = np.full((Hd, Wd), np.inf, dtype=np.float32)
        best_s = np.full((Hd, Wd), -1.0, dtype=np.float32)
        best_hw = np.zeros((Hd, Wd), dtype=np.float32)
        for k in range(M):
            a, b = C[k], C[(k + 1) % M]
            sa = S[k]
            seg = b - a
            sl = float(np.hypot(*seg))
            r = max(HW[k], HW[(k + 1) % M]) + margin
            ix0 = max(0, int((min(a[0], b[0]) - r - lo[0]) / cell))
            ix1 = min(Wd, int((max(a[0], b[0]) + r - lo[0]) / cell) + 1)
            iy0 = max(0, int((min(a[1], b[1]) - r - lo[1]) / cell))
            iy1 = min(Hd, int((max(a[1], b[1]) + r - lo[1]) / cell) + 1)
            gx = lo[0] + (np.arange(ix0, ix1) + 0.5) * cell
            gy = lo[1] + (np.arange(iy0, iy1) + 0.5) * cell
            X, Y = np.meshgrid(gx, gy)
            t = np.clip(((X - a[0]) * seg[0] + (Y - a[1]) * seg[1]) / max(sl * sl, 1e-9), 0.0, 1.0)
            d = np.hypot(X - (a[0] + t * seg[0]), Y - (a[1] + t * seg[1])).astype(np.float32)
            sub_d = best_d[iy0:iy1, ix0:ix1]
            m = d < sub_d
            if m.any():
                sub_d[m] = d[m]
                best_s[iy0:iy1, ix0:ix1][m] = (sa + t * sl)[m]
                hwv = HW[k] + t * (HW[(k + 1) % M] - HW[k])
                best_hw[iy0:iy1, ix0:ix1][m] = hwv[m]
        touched = np.isfinite(best_d)
        sdf = np.where(touched, best_hw - best_d, -10.0).astype(np.float32)
        sfield = np.where(touched, best_s, -1.0).astype(np.float32)
        sfield = np.mod(sfield, self.length, where=sfield >= 0, out=sfield)
        return TrackGrid(origin=lo.astype(np.float32), cell=cell, sdf=sdf, sfield=sfield)

    # ------------------------------------------------------------------ Startaufstellung
    def grid_slot(self, slot: int, s0: float = None, row_gap: float = 9.0):
        """Startplatz `slot` (0 = Pole) hinter s0 (Standard: hinter der Ziellinie)."""
        self.ensure_built()
        if s0 is None:
            s0 = -6.0
        row, col = divmod(slot, 2)
        s = (s0 - row * row_gap - col * row_gap * 0.5) % self.length
        i = int(s / self.ds) % len(self.center)
        side = (0.38 if col == 0 else -0.38) * self.hw[i]
        p = self.center[i] + self.normal[i] * side
        h = math.atan2(self.tangent[i, 1], self.tangent[i, 0])
        return float(p[0]), float(p[1]), h

    # ------------------------------------------------------------------ Speichern
    def to_dict(self) -> dict:
        return {"format": "eigenracer-strecke-v1", "name": self.name, "description": self.description,
                "points": [[round(x, 2), round(y, 2), round(w, 2)] for x, y, w in self.points],
                "start": self.start, "reverse": self.reverse, "builtin": self.builtin}

    @classmethod
    def from_dict(cls, d: dict) -> "Track":
        return cls(d["name"], d["points"], d.get("start", 0), d.get("reverse", False),
                   d.get("description", ""), d.get("builtin", False))

    def save(self, path: Path | None = None) -> Path:
        path = Path(path) if path else TRACK_DIR / f"{slug(self.name)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
        return path

    @classmethod
    def load(cls, path: Path) -> "Track":
        with open(path, "r", encoding="utf-8") as f:
            t = cls.from_dict(json.load(f))
        t.file = Path(path)
        return t


def slug(name: str) -> str:
    """Dateiname aus dem Streckennamen – nur ASCII, damit ZIP, Git und Windows keine Probleme machen."""
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
        name = name.replace(a, b)
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return s or "strecke"


def list_tracks() -> list[Track]:
    """Alle Strecken aus dem Ordner strecken/ (eingebaute zuerst)."""
    TRACK_DIR.mkdir(exist_ok=True)
    out = []
    for p in sorted(TRACK_DIR.glob("*.json")):
        try:
            out.append(Track.load(p))
        except Exception:  # noqa: BLE001 - defekte Dateien überspringen
            pass
    out.sort(key=lambda t: (not t.builtin, t.name.lower()))
    return out


def find_track(name: str) -> Track | None:
    for t in list_tracks():
        if t.name == name:
            return t
    return None
