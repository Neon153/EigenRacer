"""Zeichnen: Strecke (vorgerendert), Kamera, Autos, Minikarte."""
from __future__ import annotations

import math
import random

import numpy as np
import pygame

from .config import CAR
from .track import Track

GRASS = (38, 66, 42)
GRASS2 = (44, 74, 47)
BARRIER = (92, 96, 104)
BARRIER_DARK = (40, 42, 48)
ASPHALT = (62, 64, 70)
LINE = (225, 225, 225)
CURB_R = (205, 45, 45)
CURB_W = (235, 235, 235)


def _grass_tile(size=128, seed=3):
    rnd = random.Random(seed)
    t = pygame.Surface((size, size))
    t.fill(GRASS)
    for _ in range(size * size // 14):
        x, y = rnd.randrange(size), rnd.randrange(size)
        c = GRASS2 if rnd.random() < 0.6 else (33, 58, 37)
        t.set_at((x, y), c)
    return t


class TrackArt:
    """Strecke einmalig in ein großes Bild zeichnen; danach wird nur noch ausgeschnitten/skaliert."""

    def __init__(self, track: Track, ppm: float = 4.0, margin: float = 40.0, max_px: int = 5000):
        track.ensure_built()
        self.track = track
        x0, y0, x1, y1 = track.bounds(margin)
        ppm = min(ppm, max_px / max(x1 - x0, y1 - y0))
        self.ppm = ppm
        self.x0, self.y0 = x0, y0
        W, H = int((x1 - x0) * ppm) + 1, int((y1 - y0) * ppm) + 1
        self.surf = pygame.Surface((W, H))
        self._draw()
        self.base = self.surf.copy()
        self._cache_key = None
        self._cache = None

    def to_px(self, pts):
        pts = np.asarray(pts, dtype=np.float64)
        return np.stack([(pts[..., 0] - self.x0) * self.ppm, (pts[..., 1] - self.y0) * self.ppm], -1)

    def _draw(self):
        t, s, ppm = self.track, self.surf, self.ppm
        tile = _grass_tile()
        for yy in range(0, s.get_height(), tile.get_height()):
            for xx in range(0, s.get_width(), tile.get_width()):
                s.blit(tile, (xx, yy))
        c, n, hw = t.center, t.normal, t.hw[:, None]
        M = len(c)

        def band(a, b, color):
            A = self.to_px(c + n * a)
            B = self.to_px(c + n * b)
            for i in range(M):
                j = (i + 1) % M
                pygame.draw.polygon(s, color, [A[i], A[j], B[j], B[i]])

        # Mauer (Reifenstapel) außen, dann Asphalt
        band(hw + 1.6, -hw - 1.6, BARRIER_DARK)
        band(hw + 0.9, -hw - 0.9, BARRIER)
        band(hw, -hw, ASPHALT)
        # leichte Fahrspur in der Mitte (dunkler Gummiabrieb)
        band(hw * 0.25, -hw * 0.25, (58, 60, 65))
        # Randsteine in Kurven
        curv = np.abs(t.curvature)
        k = np.convolve(np.r_[curv[-20:], curv, curv[:20]], np.ones(21) / 21, mode="same")[20:-20]
        A_out = self.to_px(c + n * hw)
        A_in = self.to_px(c + n * (hw - 1.1))
        B_out = self.to_px(c - n * hw)
        B_in = self.to_px(c - n * (hw - 1.1))
        ds = t.ds
        for i in range(M):
            if k[i] > 1 / 90:
                j = (i + 1) % M
                col = CURB_R if int(t.s[i] / 2.5) % 2 == 0 else CURB_W
                pygame.draw.polygon(s, col, [A_out[i], A_out[j], A_in[j], A_in[i]])
                pygame.draw.polygon(s, col, [B_out[i], B_out[j], B_in[j], B_in[i]])
        # weiße Randlinien
        L1 = self.to_px(c + n * (hw - 0.35))
        L2 = self.to_px(c - n * (hw - 0.35))
        w = max(1, int(0.25 * ppm))
        straight = k <= 1 / 90
        for P in (L1, L2):
            for i in range(M):
                if straight[i]:
                    pygame.draw.line(s, LINE, P[i], P[(i + 1) % M], w)
        # Start/Ziel: Schachbrett
        cs = 1.2
        tg, nm, w0 = t.tangent[0], t.normal[0], t.hw[0]
        nrow = int(2 * w0 / cs)
        for r in range(2):
            for q in range(nrow):
                col = (240, 240, 240) if (r + q) % 2 == 0 else (25, 25, 25)
                o = c[0] + tg * (r * cs - cs) + nm * (-w0 + q * cs)
                quad = [o, o + tg * cs, o + tg * cs + nm * cs, o + nm * cs]
                pygame.draw.polygon(s, col, self.to_px(quad))
        # Startaufstellung (10 Plätze)
        for slot in range(10):
            x, y, h = t.grid_slot(slot)
            fx, fy = math.cos(h), math.sin(h)
            lx, ly = -fy, fx
            pts = []
            for a, b in ((2.6, 1.3), (2.6, -1.3)):
                pts.append((x + fx * a + lx * b, y + fy * a + ly * b))
            p = self.to_px([(x - fx * 2.4 + lx * 1.3, y - fy * 2.4 + ly * 1.3), pts[0], pts[1],
                            (x - fx * 2.4 - lx * 1.3, y - fy * 2.4 - ly * 1.3)])
            pygame.draw.lines(s, (210, 210, 210), False, p, max(1, int(0.2 * ppm)))
        self.ds = ds

    def reset_marks(self):
        self.surf.blit(self.base, (0, 0))
        self._cache_key = None

    def skid(self, x, y, strength=1.0):
        """Reifenspur auf die Strecke malen (nur im Rennen)."""
        p = self.to_px([(x, y)])[0]
        a = int(40 * strength)
        r = max(1, int(0.35 * self.ppm))
        dot = pygame.Surface((2 * r, 2 * r), pygame.SRCALPHA)
        pygame.draw.circle(dot, (15, 15, 18, a), (r, r), r)
        self.surf.blit(dot, (p[0] - r, p[1] - r))
        self._cache_key = None

    def blit(self, target: pygame.Surface, cam: "Camera"):
        """Sichtbaren Ausschnitt in den Kamera-Bereich zeichnen."""
        vr = cam.view
        target.fill(GRASS, vr)
        z = cam.zoom
        wx0 = cam.cx - vr.w / 2 / z
        wy0 = cam.cy - vr.h / 2 / z
        sx0 = (wx0 - self.x0) * self.ppm
        sy0 = (wy0 - self.y0) * self.ppm
        sw, sh = vr.w / z * self.ppm, vr.h / z * self.ppm
        src = pygame.Rect(int(math.floor(sx0)), int(math.floor(sy0)), int(math.ceil(sw)) + 2, int(math.ceil(sh)) + 2)
        clipped = src.clip(self.surf.get_rect())
        if clipped.w <= 0 or clipped.h <= 0:
            return
        scale = z / self.ppm
        dw, dh = max(1, int(clipped.w * scale)), max(1, int(clipped.h * scale))
        key = (clipped.x, clipped.y, clipped.w, clipped.h, dw, dh)
        if key != self._cache_key:
            sub = self.surf.subsurface(clipped)
            if scale < 0.8:
                self._cache = pygame.transform.smoothscale(sub, (dw, dh))
            else:
                self._cache = pygame.transform.scale(sub, (dw, dh))
            self._cache_key = key
        dx = vr.x + (clipped.x - sx0) * scale
        dy = vr.y + (clipped.y - sy0) * scale
        clip = target.get_clip()
        target.set_clip(vr)
        target.blit(self._cache, (round(dx), round(dy)))
        target.set_clip(clip)


class Camera:
    def __init__(self, view: pygame.Rect, cx=0.0, cy=0.0, zoom=4.0):
        self.view = pygame.Rect(view)
        self.cx, self.cy, self.zoom = cx, cy, zoom

    def fit(self, track: Track, pad=0.92):
        x0, y0, x1, y1 = track.bounds(10)
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.zoom = pad * min(self.view.w / (x1 - x0), self.view.h / (y1 - y0))

    def w2s(self, x, y):
        return (self.view.x + self.view.w / 2 + (x - self.cx) * self.zoom,
                self.view.y + self.view.h / 2 + (y - self.cy) * self.zoom)

    def s2w(self, sx, sy):
        return (self.cx + (sx - self.view.x - self.view.w / 2) / self.zoom,
                self.cy + (sy - self.view.y - self.view.h / 2) / self.zoom)

    def follow(self, x, y, speed, dt, base_zoom=6.0, min_zoom=3.2, look=0.5, vx=0.0, vy=0.0, speed_k=0.045):
        target_zoom = max(min_zoom, base_zoom - speed * speed_k)
        a = 1 - math.exp(-dt * 2.5)
        self.zoom += (target_zoom - self.zoom) * a
        tx, ty = x + vx * look, y + vy * look
        b = 1 - math.exp(-dt * 6.0)
        self.cx += (tx - self.cx) * b
        self.cy += (ty - self.cy) * b


def car_polys(x, y, h, scale=1.0):
    """Eckpunkte von Karosserie und Frontscheibe (Weltkoordinaten)."""
    L, W = CAR.length * scale / 2, CAR.width * scale / 2
    c, s = math.cos(h), math.sin(h)

    def P(a, b):
        return (x + c * a - s * b, y + s * a + c * b)
    body = [P(L, W * 0.75), P(L * 0.85, W), P(-L, W), P(-L, -W), P(L * 0.85, -W), P(L, -W * 0.75)]
    glass = [P(L * 0.45, W * 0.78), P(L * 0.1, W * 0.85), P(L * 0.1, -W * 0.85), P(L * 0.45, -W * 0.78)]
    spoiler = [P(-L * 0.92, W), P(-L * 0.75, W), P(-L * 0.75, -W), P(-L * 0.92, -W)]
    return body, glass, spoiler


def draw_car(surf, cam: Camera, x, y, h, color, outline=(15, 15, 18), label=None, highlight=False, alpha=255):
    z = cam.zoom
    sx, sy = cam.w2s(x, y)
    if not cam.view.inflate(40, 40).collidepoint(sx, sy):
        return
    if z < 1.6:
        pygame.draw.circle(surf, color, (sx, sy), max(2, int(2.2 * z)))
        return
    body, glass, spoiler = car_polys(x, y, h)
    tb = [cam.w2s(*p) for p in body]
    if highlight:
        pygame.draw.polygon(surf, (255, 255, 255), tb, max(2, int(z * 0.5)))
    pygame.draw.polygon(surf, color, tb)
    pygame.draw.polygon(surf, outline, tb, 1)
    dark = tuple(int(v * 0.55) for v in color)
    pygame.draw.polygon(surf, (30, 34, 44), [cam.w2s(*p) for p in glass])
    pygame.draw.polygon(surf, dark, [cam.w2s(*p) for p in spoiler])
    if label and z > 2.5:
        from .ui import text
        text(surf, label, (sx, sy - CAR.length * z * 0.75), 12, (240, 240, 240), True, "center")


class Minimap:
    def __init__(self, track: Track, rect: pygame.Rect):
        self.track, self.rect = track, pygame.Rect(rect)
        track.ensure_built()
        x0, y0, x1, y1 = track.bounds(5)
        self.k = min((self.rect.w - 16) / (x1 - x0), (self.rect.h - 16) / (y1 - y0))
        self.ox = self.rect.x + (self.rect.w - (x1 - x0) * self.k) / 2 - x0 * self.k
        self.oy = self.rect.y + (self.rect.h - (y1 - y0) * self.k) / 2 - y0 * self.k
        self.pts = [self.p(x, y) for x, y in track.center[::4]]

    def p(self, x, y):
        return (self.ox + x * self.k, self.oy + y * self.k)

    def draw(self, surf, cars, bg=True):
        """cars: Liste von (x, y, Farbe, groß?)"""
        if bg:
            s = pygame.Surface(self.rect.size, pygame.SRCALPHA)
            pygame.draw.rect(s, (10, 12, 16, 170), s.get_rect(), border_radius=10)
            surf.blit(s, self.rect)
        pygame.draw.lines(surf, (190, 192, 200), True, self.pts, 3)
        sx, sy = self.p(*self.track.center[0])
        pygame.draw.circle(surf, (255, 255, 255), (sx, sy), 3)
        for x, y, col, big in cars:
            pygame.draw.circle(surf, (0, 0, 0), self.p(x, y), 6 if big else 4)
            pygame.draw.circle(surf, col, self.p(x, y), 5 if big else 3)
