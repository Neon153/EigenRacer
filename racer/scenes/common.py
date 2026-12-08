"""Gemeinsame Helfer für die Szenen."""
from __future__ import annotations

import functools

import pygame

from .. import ui
from ..config import CAR_COLORS
from ..track import Track

_preview_cache: dict = {}


def track_preview(track: Track, size: tuple[int, int], color=(200, 202, 210), bg=None) -> pygame.Surface:
    """Kleine Streckenansicht (Mittellinie in Streckenbreite) für Listen und Auswahl."""
    key = (track.name, track.length if track._built else 0, size, color, len(track.points), track.reverse, track.start)
    s = _preview_cache.get(key)
    if s is not None:
        return s
    track.ensure_built()
    w, h = size
    s = pygame.Surface(size, pygame.SRCALPHA)
    if bg:
        s.fill(bg)
    x0, y0, x1, y1 = track.bounds(4)
    k = min((w - 8) / (x1 - x0), (h - 8) / (y1 - y0))
    ox = (w - (x1 - x0) * k) / 2 - x0 * k
    oy = (h - (y1 - y0) * k) / 2 - y0 * k
    pts = [(ox + x * k, oy + y * k) for x, y in track.center[::3]]
    lw = max(2, int(2 * float(track.hw.mean()) * k))
    pygame.draw.lines(s, (70, 74, 86), True, pts, lw + 2)
    pygame.draw.lines(s, color, True, pts, max(1, lw - 1))
    sx, sy = pts[0]
    pygame.draw.circle(s, ui.ACCENT, (sx, sy), max(3, lw))
    _preview_cache[key] = s
    return s


def car_color(i: int):
    return CAR_COLORS[i % len(CAR_COLORS)]


@functools.lru_cache(maxsize=1)
def device_info() -> str:
    import torch
    if torch.cuda.is_available():
        try:
            p = torch.cuda.get_device_properties(0)
            return f"GPU: {p.name} ({p.total_memory / 2**30:.0f} GiB)"
        except Exception:
            return "GPU: CUDA"
    return "Keine CUDA-GPU gefunden – Training läuft auf der CPU (deutlich langsamer)"


def model_subtitle(cfg: dict) -> str:
    p = cfg.get("progress", {})
    steps = p.get("steps", 0)
    if not cfg.get("_has_ckpt", True) or steps == 0:
        return "untrainiert"
    parts = [f"{ui.fmt_big(steps)} Schritte", f"{p.get('km', 0):,.0f} km".replace(",", ".")]
    best = cfg.get("best_laps", {})
    if best:
        parts.append(f"{len(best)} Strecke(n) mit Rundenzeit")
    return " · ".join(parts)


def track_subtitle(t: Track) -> str:
    t.ensure_built()
    w = 2 * t.hw
    kind = "eingebaut" if t.builtin else "eigene"
    km = f"{t.length / 1000:.2f}".replace(".", ",")
    return f"{km} km · Breite {w.min():.0f}–{w.max():.0f} m · {kind}"
