"""Das Rennen: du gegen die KI (oder KI gegen KI), mit Kollisionen, Countdown, Rundenzeiten und Zieleinlauf."""
from __future__ import annotations

import json
import math
import time

import pygame

from .. import models as M
from .. import ui
from ..app import Scene
from ..config import PLAYER_COLOR, ROOT
from ..race import RaceSession
from ..render import Camera, Minimap, TrackArt, draw_car
from .common import car_color

RECORDS = ROOT / "rekorde.json"
ZOOMS = [1.0, 0.7, 1.4]


def load_records() -> dict:
    try:
        return json.loads(RECORDS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_record(track: str, t: float) -> bool:
    rec = load_records()
    if track in rec and rec[track] <= t:
        return False
    rec[track] = round(t, 3)
    RECORDS.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return True


class RaceScene(Scene):
    def __init__(self, app, track, model_name, mode, n_ai, strength, laps, start, on_back=None):
        super().__init__(app)
        self.on_back = on_back
        self.track, self.model_name, self.mode = track, model_name, mode
        self.n_ai, self.strength, self.laps, self.start = n_ai, strength, laps, start
        self.paused = False
        self.zoom_i = 0
        self.follow = 0
        self.record_msg = None
        self.trig_seen = set()
        self.msg = []

    def enter(self):
        self.net = None
        self.ai_best = None
        if self.mode != "zeitfahren" and self.model_name:
            self.net, cfg = M.load_policy(self.model_name)
            self.ai_best = cfg.get("best_laps", {}).get(self.track.name)
        self.art = TrackArt(self.track)
        self._new_session()

    def _new_session(self):
        player = self.mode != "zuschauen"
        n_ai = 0 if self.mode == "zeitfahren" else self.n_ai
        self.s = RaceSession(self.track, self.net, n_ai, player=player, laps=self.laps,
                             strength=self.strength, start=self.start, countdown=3.0)
        self.follow = self.s.player if player else 0
        self.cam = None
        self.art.reset_marks()
        self.paused = False
        self.record_msg = None
        self.finished_at = None
        self.my_best_before = load_records().get(self.track.name)
        self._size = None

    # ------------------------------------------------------------------
    def layout(self, w, h):
        self.ui.clear()
        self.mini = Minimap(self.track, pygame.Rect(w - 250, 16, 234, 234))
        if self.cam:
            self.cam.view = pygame.Rect(0, 0, w, h)
        if self.paused:
            cx, cy = w // 2, h // 2
            for i, (lab, cb) in enumerate([("Weiter", self._resume), ("Neustart", self._restart),
                                           ("Editor" if self.on_back else "Rennmenü", self._back),
                                           ("Hauptmenü", self._menu)]):
                self.ui.add(ui.Button((cx - 130, cy - 70 + i * 54, 260, 44), lab, cb, primary=(i == 0), size=17))
        elif self.s.state == "finished" and self.finished_at and time.time() - self.finished_at > 1.0:
            cx = w // 2
            y = h // 2 - 20 + (120 + 30 * self.s.G) // 2 + 16
            self.ui.add(ui.Button((cx - 270, y, 170, 44), "Nochmal", self._restart, primary=True, size=17))
            self.ui.add(ui.Button((cx - 85, y, 170, 44), "Editor" if self.on_back else "Rennmenü", self._back, size=17))
            self.ui.add(ui.Button((cx + 100, y, 170, 44), "Hauptmenü", self._menu, size=17))

    def _resume(self):
        self.paused = False
        self._size = None

    def _restart(self):
        self._new_session()

    def _back(self):
        if self.on_back:
            self.on_back()
            return
        from .race_setup import RaceSetupScene
        self.app.switch(RaceSetupScene(self.app, model=self.model_name, track=self.track.name))

    def _menu(self):
        from .menu import MenuScene
        self.app.switch(MenuScene(self.app))

    # ------------------------------------------------------------------ Eingabe
    def handle(self, e):
        if self.ui.handle(e):
            return True
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                if self.s.state == "finished":
                    self._back()
                else:
                    self.paused = not self.paused
                    self._size = None
                return True
            if self.paused:
                return False
            if e.key == pygame.K_r and self.s.player >= 0 and self.s.state == "race":
                self.s.reset_player()
                self._flash("Zurückgesetzt – Runde zählt nicht", ui.WARN)
                return True
            if e.key == pygame.K_c:
                self.zoom_i = (self.zoom_i + 1) % len(ZOOMS)
                return True
            if e.key == pygame.K_TAB:
                self.follow = (self.follow + 1) % self.s.G
                return True
            if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.s.state == "finished":
                self._restart()
                return True
        if e.type == pygame.JOYBUTTONDOWN:
            if e.button in (7, 6):          # Start / Back
                self.paused = not self.paused
                self._size = None
            elif e.button == 3 and self.s.player >= 0:   # Y
                self.s.reset_player()
        return False

    def _input(self):
        k = pygame.key.get_pressed()
        steer = (k[pygame.K_RIGHT] or k[pygame.K_d]) - (k[pygame.K_LEFT] or k[pygame.K_a])
        gas = 1.0 if (k[pygame.K_UP] or k[pygame.K_w]) else 0.0
        brake = 1.0 if (k[pygame.K_DOWN] or k[pygame.K_s] or k[pygame.K_SPACE]) else 0.0
        for j in self.app.joysticks.values():
            try:
                ax = j.get_axis(0)
                if abs(ax) > 0.12:
                    steer = math.copysign((abs(ax) - 0.12) / 0.88, ax)
                n = j.get_numaxes()
                for ai, slot in ((5, "gas"), (4, "brake")):
                    if n > ai:
                        v = j.get_axis(ai)
                        if v != 0.0:
                            self.trig_seen.add(ai)
                        if ai in self.trig_seen:
                            val = (v + 1) / 2
                            if slot == "gas":
                                gas = max(gas, val)
                            else:
                                brake = max(brake, val)
                if j.get_numbuttons() > 1:
                    gas = max(gas, float(j.get_button(0)))
                    brake = max(brake, float(j.get_button(1)))
            except pygame.error:
                pass
        thr = gas - brake if brake < 0.05 or gas < 0.05 else -brake
        return float(steer), float(thr)

    # ------------------------------------------------------------------
    def _flash(self, s, col=ui.TEXT, sec=2.5):
        self.msg.append((time.time() + sec, s, col))

    def update(self, dt):
        super().update(dt)
        if self.paused:
            return
        s = self.s
        if s.player >= 0:
            if s.finish[s.player] is None:
                s.set_player_action(*self._input())
            else:
                s.set_player_action(0.0, -0.4)      # nach dem Ziel ausrollen
        before = len(s.events)
        best_before = s.best[s.player] if s.player >= 0 else None
        state_before = s.state
        s.update(dt)
        for _, ev in s.events[before:]:
            self._flash(ev, ui.ACCENT)
        if s.player >= 0:
            b = s.best[s.player]
            if b is not None and b != best_before:
                if save_record(self.track.name, b):
                    self._flash(f"Neuer Streckenrekord: {ui.fmt_time(b)}", ui.GOOD, 3.5)
        if state_before != "finished" and s.state == "finished":
            self.finished_at = time.time()
        if self.finished_at and not self.ui.items and time.time() - self.finished_at > 1.0:
            self._size = None
        # Reifenspuren
        slip = s.slip().tolist()
        sp = s.sim.speed().tolist()
        xs, ys, hs = s.sim.x.tolist(), s.sim.y.tolist(), s.sim.h.tolist()
        for i in range(s.G):
            if slip[i] > 3.0 and sp[i] > 4.0:
                c, sn = math.cos(hs[i]), math.sin(hs[i])
                for side in (-0.8, 0.8):
                    x = xs[i] - c * 1.4 - sn * side
                    y = ys[i] - sn * 1.4 + c * side
                    self.art.skid(x, y, min(1.0, (slip[i] - 3.0) / 6.0 + 0.3))

    # ------------------------------------------------------------------ Zeichnen
    def draw(self, surf):
        w, h = surf.get_size()
        s = self.s
        sim = s.sim
        if self.cam is None:
            self.cam = Camera(pygame.Rect(0, 0, w, h))
            x, y, _ = self.track.grid_slot(max(0, self.follow))
            self.cam.cx, self.cam.cy, self.cam.zoom = x, y, 6.0
        self.cam.view = pygame.Rect(0, 0, w, h)
        f = self.follow
        xs, ys, hs = sim.x.tolist(), sim.y.tolist(), sim.h.tolist()
        z = ZOOMS[self.zoom_i]
        scale = min(w, h) / 800
        # schneller = weiter herausgezoomt, damit Bremspunkte rechtzeitig zu sehen sind
        self.cam.follow(xs[f], ys[f], float(sim.speed()[f]), 1 / 60, base_zoom=8.0 * z * scale,
                        min_zoom=4.2 * z * scale, vx=float(sim.vx[f]), vy=float(sim.vy[f]), look=0.45,
                        speed_k=0.065 * z * scale)
        self.art.blit(surf, self.cam)
        for i in range(s.G):
            col = PLAYER_COLOR if i == s.player else car_color(i)
            draw_car(surf, self.cam, xs[i], ys[i], hs[i], col, label=None if i == s.player else s.names[i],
                     highlight=(i == s.player))
        self._hud(surf)
        if s.state == "countdown":
            self._lights(surf)
        elif s.race_t < 1.2:
            ui.text(surf, "LOS!", (w // 2, h // 3), 72, ui.GOOD, True, "center")
        if self.paused:
            shade = pygame.Surface((w, h), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 150))
            surf.blit(shade, (0, 0))
            ui.text(surf, "PAUSE", (w // 2, h // 2 - 130), 48, ui.ACCENT, True, "center")
        elif s.state == "finished" and self.finished_at:
            self._results(surf)
        self.ui.draw(surf)

    def _lights(self, surf):
        w, h = surf.get_size()
        n_on = min(5, int((3.0 - self.s.countdown) / 0.6) + 1)
        box = pygame.Rect(0, 0, 5 * 64 + 30, 90)
        box.center = (w // 2, h // 3)
        ui.rrect(surf, (15, 15, 18), box, 14)
        for i in range(5):
            c = (box.x + 15 + 32 + i * 64, box.centery)
            pygame.draw.circle(surf, (40, 10, 10), c, 24)
            if i < n_on:
                pygame.draw.circle(surf, (235, 30, 30), c, 24)
                pygame.draw.circle(surf, (255, 120, 120), (c[0] - 7, c[1] - 7), 6)

    def _hud(self, surf):
        w, h = surf.get_size()
        s = self.s
        me = s.player if s.player >= 0 else self.follow
        # Stand links oben
        box = pygame.Rect(16, 16, 300, 150)
        sh = pygame.Surface(box.size, pygame.SRCALPHA)
        ui.rrect(sh, (10, 12, 16, 190), sh.get_rect(), 12)
        surf.blit(sh, box)
        pos = s.position(me)
        if self.mode != "zeitfahren":
            ui.text(surf, f"P{pos}", (box.x + 16, box.y + 8), 54, ui.ACCENT, True)
            ui.text(surf, f"/{s.G}", (box.x + 16 + ui.text_w(f'P{pos}', 54, True) + 4, box.y + 34), 22, ui.DIM, True)
        else:
            ui.text(surf, "ZEIT", (box.x + 16, box.y + 18), 30, ui.ACCENT, True)
        lap = s.lap_of(me) if s.finish[me] is None else s.laps
        ui.text(surf, f"Runde {lap}/{s.laps}", (box.right - 16, box.y + 16), 20, ui.TEXT, True, "topright")
        cur = s.current_lap_time(me)
        ui.text(surf, ui.fmt_time(cur) if s.finish[me] is None else "Im Ziel", (box.right - 16, box.y + 44), 20,
                ui.TEXT, False, "topright")
        ui.text(surf, "Letzte", (box.x + 16, box.y + 86), 14, ui.DIM)
        ui.text(surf, ui.fmt_time(s.last[me]), (box.right - 16, box.y + 86), 15, ui.TEXT, True, "topright")
        ui.text(surf, "Beste", (box.x + 16, box.y + 108), 14, ui.DIM)
        ui.text(surf, ui.fmt_time(s.best[me]), (box.right - 16, box.y + 108), 15, ui.GOOD, True, "topright")
        # Rangliste
        if s.G > 1:
            order = s.order()
            y = box.bottom + 12
            lb = pygame.Rect(16, y, 300, 26 * len(order) + 12)
            sh = pygame.Surface(lb.size, pygame.SRCALPHA)
            ui.rrect(sh, (10, 12, 16, 170), sh.get_rect(), 12)
            surf.blit(sh, lb)
            for k, i in enumerate(order):
                yy = lb.y + 8 + k * 26
                col = PLAYER_COLOR if i == s.player else car_color(i)
                ui.text(surf, f"{k + 1}", (lb.x + 22, yy + 11), 15, ui.DIM, True, "center")
                pygame.draw.circle(surf, col, (lb.x + 46, yy + 11), 7)
                ui.text(surf, s.names[i], (lb.x + 62, yy + 2), 15, ui.TEXT, i == s.player)
                if k == 0:
                    gs = "Führung" if s.finish[i] is None else "Sieger"
                else:
                    gp = s.gap(i)
                    gs = "" if gp is None else f"+{gp:.1f} s"
                ui.text(surf, gs, (lb.right - 14, yy + 2), 14, ui.DIM, anchor="topright")
        # Minikarte
        cars = []
        for i in range(s.G):
            col = PLAYER_COLOR if i == s.player else car_color(i)
            cars.append((float(s.sim.x[i]), float(s.sim.y[i]), col, i == me))
        self.mini.draw(surf, sorted(cars, key=lambda c: c[3]))
        # Tacho
        v = s.speed_kmh(me)
        r = pygame.Rect(w - 230, h - 110, 214, 94)
        sh = pygame.Surface(r.size, pygame.SRCALPHA)
        ui.rrect(sh, (10, 12, 16, 190), sh.get_rect(), 12)
        surf.blit(sh, r)
        ui.text(surf, f"{v:.0f}", (r.right - 70, r.y + 50), 56, ui.TEXT, True, "midright")
        ui.text(surf, "km/h", (r.right - 16, r.y + 60), 16, ui.DIM, False, "midright")
        frac = min(1.0, v / 220)
        bar = pygame.Rect(r.x + 14, r.bottom - 16, r.w - 28, 6)
        ui.rrect(surf, ui.PANEL3, bar, 3)
        bar.w = int(bar.w * frac)
        ui.rrect(surf, ui.ACCENT, bar, 3)
        # Hinweise
        y = h // 2 - 120
        if s.player >= 0 and s.state == "race" and s.wrong_way(s.player):
            ui.text(surf, "FALSCHE RICHTUNG", (w // 2, y), 40, ui.BAD, True, "center")
            y += 50
        now = time.time()
        self.msg = [m for m in self.msg if m[0] > now]
        for _, txt, col in self.msg[-3:]:
            ui.text(surf, txt, (w // 2, y), 22, col, True, "center")
            y += 32
        info = []
        if self.mode == "zuschauen":
            info.append(f"Kamera: {s.names[self.follow]} (Tab wechselt)")
        if self.mode == "zeitfahren":
            rec = load_records().get(self.track.name)
            info.append(f"Dein Rekord: {ui.fmt_time(rec)}")
            if self.ai_best:
                info.append(f"KI-Bestzeit: {ui.fmt_time(self.ai_best)}")
        for i, l in enumerate(info):
            ui.text(surf, l, (w - 16, 262 + i * 22), 15, ui.TEXT, True, "topright")
        ui.text(surf, "Esc Pause · R zurücksetzen · C Zoom", (16, h - 12), 13, (200, 200, 200), anchor="bottomleft")

    def _results(self, surf):
        w, h = surf.get_size()
        s = self.s
        order = s.order()
        bh = 120 + 30 * len(order)
        box = pygame.Rect(0, 0, 640, bh)
        box.center = (w // 2, h // 2 - 20)
        sh = pygame.Surface(box.size, pygame.SRCALPHA)
        ui.rrect(sh, (12, 14, 20, 235), sh.get_rect(), 14)
        surf.blit(sh, box)
        ui.rrect(surf, ui.ACCENT, box, 14, 2)
        if s.player >= 0 and self.mode == "rennen":
            p = s.position(s.player)
            title = "Sieg!" if p == 1 else f"Platz {p} von {s.G}"
        elif self.mode == "zeitfahren":
            title = "Zeitfahren beendet"
        else:
            title = "Rennen beendet"
        ui.text(surf, title, (box.centerx, box.y + 18), 30, ui.ACCENT, True, "midtop")
        y = box.y + 70
        cols = [box.x + 30, box.x + 80, box.x + 300, box.x + 470]
        for lab, x in zip(["", "Fahrer", "Zeit", "Beste Runde"], cols):
            ui.text(surf, lab, (x, y), 14, ui.DIM)
        y += 24
        first = s.finish[order[0]]
        for k, i in enumerate(order):
            me = i == s.player
            col = ui.ACCENT if me else ui.TEXT
            ui.text(surf, f"{k + 1}.", (cols[0], y), 16, col, me)
            pygame.draw.circle(surf, PLAYER_COLOR if me else car_color(i), (cols[1] - 14, y + 10), 6)
            ui.text(surf, s.names[i], (cols[1], y), 16, col, me)
            if s.finish[i] is None:
                t = "fährt noch"
            elif k == 0 or first is None:
                t = ui.fmt_time(s.finish[i])
            else:
                t = f"+{s.finish[i] - first:.2f} s"
            ui.text(surf, t, (cols[2], y), 16, col, me)
            ui.text(surf, ui.fmt_time(s.best[i]), (cols[3], y), 16, col, me)
            y += 30
