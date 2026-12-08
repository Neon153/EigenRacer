"""Hauptmenü mit laufendem KI-Rennen im Hintergrund (falls schon ein Modell trainiert wurde)."""
from __future__ import annotations

import random

import pygame

from .. import models as M
from .. import ui
from ..app import Scene
from ..render import Camera, TrackArt, draw_car
from ..track import list_tracks
from .common import car_color, device_info


class MenuScene(Scene):
    def enter(self):
        self.demo = None
        self.art = None
        self.cam = None
        self.follow = 0
        self.t = 0.0
        try:
            self._start_demo()
        except Exception as ex:  # Demo ist Deko – Fehler nicht dramatisieren
            print("Demo nicht möglich:", ex)
            self.demo = None

    def _start_demo(self):
        from ..race import RaceSession
        tracks = list_tracks()
        if not tracks:
            return
        track = random.choice(tracks)
        models = [m for m in M.list_models() if m.get("_has_ckpt") and m["progress"].get("steps", 0) > 0]
        net = None
        if models:
            net, _ = M.load_policy(models[0]["name"])
            self.demo_model = models[0]["name"]
        else:
            self.demo_model = None
        self.art = TrackArt(track)
        if net is not None:
            self.demo = RaceSession(track, net, n_ai=6, player=False, laps=999, countdown=0.5)
        self.track = track

    def layout(self, w, h):
        self.ui.clear()
        bw, bh = 340, 54
        x = 70
        y = h // 2 - 110
        items = [
            ("KI trainieren", self._train, "Neues Modell anlegen oder ein vorhandenes weitertrainieren."),
            ("Rennen fahren", self._race, "Selbst gegen die trainierte KI fahren – oder den KIs zuschauen."),
            ("Strecken-Editor", self._editor, "Eigene Strecken zeichnen, prüfen und speichern."),
            ("Beenden", self.app.quit, ""),
        ]
        for i, (lab, cb, hlp) in enumerate(items):
            self.ui.add(ui.Button((x, y + i * (bh + 14), bw, bh), lab, cb, primary=(i == 0), help=hlp, size=20))

    def _train(self):
        from .train_setup import TrainSetupScene
        self.app.switch(TrainSetupScene(self.app))

    def _race(self):
        from .race_setup import RaceSetupScene
        self.app.switch(RaceSetupScene(self.app))

    def _editor(self):
        from .editor import EditorScene
        self.app.switch(EditorScene(self.app))

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            self.app.quit()
            return True
        return self.ui.handle(e)

    def update(self, dt):
        self.t += dt
        if self.demo:
            self.demo.update(dt)
            if self.t > 12:
                self.t = 0
                self.follow = (self.follow + 1) % self.demo.G
        super().update(dt)

    def draw(self, surf):
        w, h = surf.get_size()
        surf.fill(ui.BG)
        if self.art:
            if self.cam is None:
                self.cam = Camera(pygame.Rect(0, 0, w, h))
                self.cam.fit(self.track)
            self.cam.view = pygame.Rect(0, 0, w, h)
            if self.demo:
                s = self.demo.sim
                i = self.follow
                x, y, v = float(s.x[i]), float(s.y[i]), float(s.speed()[i])
                self.cam.follow(x, y, v, 1 / 60, base_zoom=4.5, min_zoom=2.8, vx=float(s.vx[i]), vy=float(s.vy[i]))
                self.art.blit(surf, self.cam)
                xs, ys, hs = s.x.tolist(), s.y.tolist(), s.h.tolist()
                for k in range(self.demo.G):
                    draw_car(surf, self.cam, xs[k], ys[k], hs[k], car_color(k))
            else:
                self.cam.fit(self.track)
                self.art.blit(surf, self.cam)
        shade = pygame.Surface((w, h), pygame.SRCALPHA)
        for xx in range(0, 560, 8):
            a = int(225 * max(0.0, 1 - xx / 560) ** 0.8)
            pygame.draw.rect(shade, (10, 11, 15, a), (xx, 0, 8, h))
        surf.blit(shade, (0, 0))
        y = h // 2 - 250
        ui.text(surf, "EIGEN", (70, y), 64, ui.ACCENT, True)
        ui.text(surf, "RACER", (70 + ui.text_w("EIGEN", 64, True), y), 64, ui.TEXT, True)
        ui.text(surf, "Eine KI, die sich das Rennfahren selbst beibringt", (72, y + 84), 18, ui.DIM)
        self.ui.draw(surf)
        foot = device_info()
        if self.demo:
            foot += f"   ·   Im Hintergrund: Modell „{self.demo_model}“ auf „{self.track.name}“"
        elif self.art:
            foot += "   ·   Noch kein trainiertes Modell – starte mit „KI trainieren“"
        ui.help_bar(surf, self.ui.hovered_help() or foot)
