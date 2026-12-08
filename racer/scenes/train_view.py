"""Training läuft: Live-Ansicht der lernenden Autos, Statistik und Lernkurven."""
from __future__ import annotations

import math
import time
import traceback

import pygame
import torch

from .. import models as M
from .. import ui
from ..app import Scene
from ..config import CTRL_DT, RAY_ANGLES_DEG
from ..render import Camera, TrackArt, draw_car
from .common import car_color

SPEEDS = [1, 2, 4, 8, "turbo"]


class TrainScene(Scene):
    def __init__(self, app, model_name: str, tp: M.TrainParams):
        super().__init__(app)
        self.model_name = model_name
        self.tp = tp
        self.trainer = None
        self.gen = None
        self.loading = 2          # erst einen Frame "Lade…" zeigen
        self.speed = "turbo"
        self.view_track = 0
        self.cam_mode = "overview"
        self.follow = 0
        self.arts: dict[int, TrackArt] = {}
        self.cam = None
        self.history: list[dict] = []
        self.acc = 0.0
        self.prev = None
        self.cur = None
        self.t_session = 0.0
        self.new_best: dict[str, float] = {}
        self.drag = None
        self.show_rays = True
        self.error = None
        self.done = False

    # ------------------------------------------------------------------ Start/Stop
    def _init_trainer(self):
        from ..trainer import Trainer
        logs = []
        self.trainer = Trainer(self.model_name, self.tp, log=logs.append)
        for l in logs:
            self.app.info(l)
        self.trainer.live = self.speed != "turbo"
        self.gen = self.trainer.run()
        self.history = M.read_history(self.model_name)
        self.track_groups = {}
        sim = self.trainer.sim
        gt = sim.group_tid.tolist()
        for ti in range(len(self.trainer.tracks)):
            cars = [g * sim.G + k for g in range(sim.E) if gt[g] == ti for k in range(sim.G)]
            self.track_groups[ti] = cars
        self.follow = self.track_groups[0][0] if self.track_groups[0] else 0

    def _finish(self):
        """Training sauber beenden (speichert)."""
        if self.trainer and not self.done:
            self.done = True
            self.trainer.request_stop()
            try:
                for _ in self.gen:
                    pass
            except Exception:
                traceback.print_exc()
                try:
                    self.trainer.save()
                except Exception:
                    traceback.print_exc()

    def leave(self):
        self._finish()

    def _stop(self):
        self._finish()
        from .train_setup import TrainSetupScene
        self.app.info("Training beendet und gespeichert.")
        self.app.switch(TrainSetupScene(self.app, self.model_name))

    def _race(self):
        self._finish()
        from .race_setup import RaceSetupScene
        self.app.switch(RaceSetupScene(self.app, model=self.model_name))

    def _save(self):
        if self.trainer:
            self.trainer.save()
            self.app.info("Zwischenstand gespeichert.")

    def _pause(self):
        if self.trainer:
            self.trainer.paused = not self.trainer.paused

    def _set_speed(self, s):
        self.speed = s
        if self.trainer:
            self.trainer.live = s != "turbo"
        self.acc = 0.0

    def _cycle_track(self, d):
        if not self.trainer:
            return
        n = len(self.trainer.tracks)
        self.view_track = (self.view_track + d) % n
        cars = self.track_groups.get(self.view_track) or [0]
        self.follow = cars[0]
        self.cam = None

    # ------------------------------------------------------------------ Layout
    def layout(self, w, h):
        g = self.ui
        g.clear()
        pw = 430
        self.view = pygame.Rect(0, 56, w - pw, h - 56 - 34)
        self.side = pygame.Rect(w - pw, 56, pw, h - 56 - 34)
        if self.cam:
            self.cam.view = self.view.copy()
        # Werkzeugleiste in der Ansicht
        x, y = self.view.x + 12, self.view.y + 10
        for s in SPEEDS:
            lab = "Turbo" if s == "turbo" else f"Live {s}×"
            bw = 74 if s != "turbo" else 80
            g.add(ui.Button((x, y, bw, 32), lab, lambda s=s: self._set_speed(s), toggle=lambda s=s: self.speed == s, size=14,
                            help="Turbo: so schnell wie möglich lernen (Bild aktualisiert seltener). "
                                 "Live: in Echtzeit zuschauen – lernt dabei viel langsamer." if s == "turbo" else
                                 f"Live-Ansicht mit {s}-facher Geschwindigkeit."))
            x += bw + 6
        x += 10
        g.add(ui.Button((x, y, 104, 32), "Übersicht", lambda: self._cam("overview"), toggle=lambda: self.cam_mode == "overview",
                        size=14, help="Ganze Strecke zeigen. Mausrad = Zoom, rechte Maustaste ziehen = verschieben."))
        x += 110
        g.add(ui.Button((x, y, 104, 32), "Verfolgen", lambda: self._cam("follow"), toggle=lambda: self.cam_mode == "follow",
                        size=14, help="Kamera folgt einem Auto. Auto anklicken, um es auszuwählen; Tab = nächstes Auto."))
        x += 110
        g.add(ui.Button((x, y, 86, 32), "Sensoren", lambda: setattr(self, "show_rays", not self.show_rays),
                        toggle=lambda: self.show_rays, size=14,
                        help="Zeigt die 15 Abstandsstrahlen, mit denen das verfolgte Auto die Strecke „sieht“."))
        self.track_btn_y = y + 42
        g.add(ui.Button((self.view.x + 12, y + 42, 34, 30), "‹", lambda: self._cycle_track(-1), size=18))
        g.add(ui.Button((self.view.x + 12 + 40 + 260, y + 42, 34, 30), "›", lambda: self._cycle_track(1), size=18))
        # Seitenleiste
        S = self.side
        bx = S.x + 16
        bw = (S.w - 32 - 10) // 2
        by = S.bottom - 104
        g.add(ui.Button((bx, by, bw, 40), lambda: "Weiter" if (self.trainer and self.trainer.paused) else "Pause",
                        self._pause, key=pygame.K_SPACE, help="Leertaste"))
        g.add(ui.Button((bx + bw + 10, by, bw, 40), "Speichern", self._save,
                        help="Speichert sofort. Automatisch wird alle 5 Minuten und beim Beenden gespeichert."))
        g.add(ui.Button((bx, by + 50, bw, 40), "Beenden", self._stop, help="Speichert und kehrt zur Trainingsauswahl zurück."))
        g.add(ui.Button((bx + bw + 10, by + 50, bw, 40), "Gegen KI fahren", self._race, primary=True,
                        help="Speichert und öffnet das Rennmenü mit diesem Modell."))
        ph = 96
        nt = min(5, len(self.trainer.tracks) if self.trainer else len(self.tp.tracks))
        top = S.y + 46 + 22 * 8 + 8 + 24 + 20 * nt + 12
        avail = by - 12 - top
        n = max(2, min(4, avail // (ph + 8)))
        ph = (avail - (n - 1) * 8) // n
        self.plots = []
        specs = [("Ø Tempo (km/h)", ui.ACCENT, "{:.0f}", "speed_kmh"),
                 ("Meter pro Unfall", ui.GOOD, "{:.0f}", "m_per_crash"),
                 ("Belohnung pro Entscheidung", ui.BLUE, "{:.3f}", "reward"),
                 ("Bestzeit (s) – angezeigte Strecke", (230, 120, 230), "{:.1f}", "best")][:n]
        for i, (title, col, fmt, key) in enumerate(specs):
            p = g.add(ui.Plot((S.x + 16, top + i * (ph + 8), S.w - 32, ph), title, col, fmt,
                              smooth=0.0 if key == "best" else 0.85))
            p.key = key
            self.plots.append(p)
        self._update_plots()

    def _cam(self, mode):
        self.cam_mode = mode
        if mode == "overview" and self.trainer and self.cam:
            self.cam.fit(self.trainer.tracks[self.view_track])

    def _update_plots(self):
        if not getattr(self, "plots", None):
            return
        rows = self.history
        tname = self.trainer.tracks[self.view_track].name if self.trainer else None
        for p in self.plots:
            xs, ys = [], []
            for r in rows:
                if p.key == "best":
                    v = (r.get("best") or {}).get(tname)
                else:
                    v = r.get(p.key)
                if v is not None:
                    xs.append(r.get("steps", 0))
                    ys.append(min(v, 50000) if p.key == "m_per_crash" else v)
            p.set_data(xs, ys)

    # ------------------------------------------------------------------ Ereignisse
    def handle(self, e):
        if self.ui.handle(e):
            return True
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                self._stop()
                return True
            if e.key == pygame.K_TAB and self.trainer:
                cars = self.track_groups.get(self.view_track) or [0]
                i = cars.index(self.follow) if self.follow in cars else -1
                self.follow = cars[(i + 1) % len(cars)]
                self.cam_mode = "follow"
                return True
            if e.key in (pygame.K_PAGEUP, pygame.K_PAGEDOWN):
                self._cycle_track(1 if e.key == pygame.K_PAGEDOWN else -1)
                return True
            if pygame.K_1 <= e.key <= pygame.K_5:
                self._set_speed(SPEEDS[e.key - pygame.K_1])
                return True
        mpos = getattr(e, "pos", None) or pygame.mouse.get_pos()
        if not self.cam or not self.view.collidepoint(mpos):
            if e.type == pygame.MOUSEBUTTONUP:
                self.drag = None
            return False
        if e.type == pygame.MOUSEWHEEL:
            mx, my = mpos
            wx, wy = self.cam.s2w(mx, my)
            self.cam.zoom = max(0.3, min(16.0, self.cam.zoom * (1.15 ** e.y)))
            if self.cam_mode != "follow":
                self.cam_mode = "free"
                nx, ny = self.cam.s2w(mx, my)
                self.cam.cx += wx - nx
                self.cam.cy += wy - ny
            return True
        if e.type == pygame.MOUSEBUTTONDOWN and e.button in (2, 3):
            self.drag = e.pos
            return True
        if e.type == pygame.MOUSEMOTION and self.drag:
            dx, dy = e.pos[0] - self.drag[0], e.pos[1] - self.drag[1]
            self.cam.cx -= dx / self.cam.zoom
            self.cam.cy -= dy / self.cam.zoom
            self.drag = e.pos
            self.cam_mode = "free"
            return True
        if e.type == pygame.MOUSEBUTTONUP:
            self.drag = None
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.trainer:
            wx, wy = self.cam.s2w(*e.pos)
            sim = self.trainer.sim
            cars = self.track_groups.get(self.view_track) or []
            if cars:
                idx = torch.tensor(cars)
                d = (sim.x[idx].cpu() - wx) ** 2 + (sim.y[idx].cpu() - wy) ** 2
                k = int(torch.argmin(d))
                if float(d[k]) < (8 + 12 / self.cam.zoom) ** 2:
                    self.follow = cars[k]
                    self.cam_mode = "follow"
                    return True
        return False

    # ------------------------------------------------------------------ Schleife
    def _snapshot(self):
        sim = self.trainer.sim
        cars = self.track_groups.get(self.view_track) or []
        if not cars:
            return None
        idx = torch.tensor(cars, device=sim.x.device)
        return (sim.x[idx].cpu(), sim.y[idx].cpu(), sim.h[idx].cpu())

    def update(self, dt):
        super().update(dt)
        if self.error:
            return
        if self.loading > 0:
            self.loading -= 1
            if self.loading == 0:
                try:
                    self._init_trainer()
                    self._size = None
                except Exception as ex:
                    traceback.print_exc()
                    self._fail(ex)
            return
        if not self.trainer or self.done:
            return
        tr = self.trainer
        self.t_session += dt
        t0 = time.time()
        try:
            if self.speed == "turbo":
                ev = next(self.gen)
                self._event(ev)
                self.prev = self.cur = self._snapshot()
                self.acc = 0.0
            else:
                if tr.paused:
                    next(self.gen)
                    return
                self.acc += dt * self.speed / CTRL_DT
                target = tr.env_steps + int(self.acc)
                self.acc -= int(self.acc)
                while tr.env_steps < target and time.time() - t0 < 0.05:
                    before = tr.env_steps
                    ev = next(self.gen)
                    self._event(ev)
                    if tr.env_steps != before:
                        self.prev = self.cur
                        self.cur = self._snapshot()
                if tr.env_steps < target:
                    self.acc = 0.0       # Rechner kommt nicht hinterher
        except StopIteration:
            self.done = True
        except Exception as ex:
            traceback.print_exc()
            self._fail(ex)

    def _fail(self, ex):
        if self.trainer and not self.done:
            try:
                self.trainer.save()          # letzten Stand sichern (Gewichte sind meist noch gültig)
            except Exception:
                traceback.print_exc()
        msg = str(ex)
        if "out of memory" in msg.lower():
            msg = "Grafikspeicher voll – bitte weniger Fahrzeuge gleichzeitig wählen."
        self.error = msg
        self.done = True

        def back():
            from .train_setup import TrainSetupScene
            self.app.switch(TrainSetupScene(self.app, self.model_name))
        self.app.message("Training abgebrochen", msg, (("Zurück", back),))

    def _event(self, ev):
        if not ev:
            return
        self.history.append(ev)
        for k, v in (ev.get("best") or {}).items():
            prev = None
            if len(self.history) > 1:
                prev = (self.history[-2].get("best") or {}).get(k)
            if prev is None or v < prev - 1e-6:
                self.new_best[k] = time.time()
        self._update_plots()

    # ------------------------------------------------------------------ Zeichnen
    def draw(self, surf):
        surf.fill(ui.BG)
        sub = self.trainer.info_text() if self.trainer else ""
        self.header(surf, f"Training: {self.model_name}", sub)
        if not self.trainer:
            ui.text(surf, "Strecken werden vorbereitet und das Netz geladen …", surf.get_rect().center, 20, ui.DIM,
                    anchor="center")
            ui.help_bar(surf, "")
            return
        tr = self.trainer
        sim = tr.sim
        track = tr.tracks[self.view_track]
        art = self.arts.get(self.view_track)
        if art is None:
            art = self.arts[self.view_track] = TrackArt(track)
        if self.cam is None:
            self.cam = Camera(self.view.copy())
            self.cam.fit(track)
            if self.cam_mode != "overview":
                self.cam_mode = "overview"
        self.cam.view = self.view.copy()
        cars = self.track_groups.get(self.view_track) or []
        # Interpolation zwischen den letzten beiden Simulationsschritten (nur Live-Modus)
        if self.cur is None:
            self.prev = self.cur = self._snapshot()
        if self.cur is None:            # auf dieser Strecke fährt keine Gruppe
            art.blit(surf, self.cam)
            ui.text(surf, "Auf dieser Strecke fährt gerade keine Gruppe (mehr Fahrzeuge wählen).",
                    self.view.center, 18, ui.WARN, anchor="center")
            self._draw_side(surf)
            self.ui.draw(surf)
            ui.help_bar(surf, "")
            return
        a = min(1.0, self.acc) if self.speed != "turbo" else 1.0
        X0, Y0, H0 = self.prev if self.prev is not None else self.cur
        X1, Y1, H1 = self.cur
        dh = torch.remainder(H1 - H0 + math.pi, 2 * math.pi) - math.pi
        X = (X0 + (X1 - X0) * a).tolist()
        Y = (Y0 + (Y1 - Y0) * a).tolist()
        Hh = (H0 + dh * a).tolist()
        fi = cars.index(self.follow) if self.follow in cars else 0
        if self.cam_mode == "follow" and cars:
            v = float(sim.speed()[self.follow])
            self.cam.follow(X[fi], Y[fi], v, 1 / 30, base_zoom=6.5, min_zoom=3.5,
                            vx=float(sim.vx[self.follow]), vy=float(sim.vy[self.follow]), look=0.4)
        elif self.cam_mode == "overview":
            self.cam.fit(track)
        art.blit(surf, self.cam)
        clip = surf.get_clip()
        surf.set_clip(self.view)
        G = sim.G
        # Sensorstrahlen des verfolgten Autos
        if self.show_rays and cars and self.cam_mode == "follow" and getattr(sim, "last_rays", None) is not None:
            rays = sim.last_rays[self.follow].cpu().tolist()
            x, y, h = X[fi], Y[fi], Hh[fi]
            ox, oy = x + math.cos(h), y + math.sin(h)
            for ang, d in zip(RAY_ANGLES_DEG, rays):
                a_ = h + math.radians(ang)
                ex, ey = ox + math.cos(a_) * d, oy + math.sin(a_) * d
                f = max(0.0, min(1.0, d / 60))
                col = (int(255 * (1 - f)), int(80 + 175 * f), 80)
                pygame.draw.line(surf, col, self.cam.w2s(ox, oy), self.cam.w2s(ex, ey), 1)
                pygame.draw.circle(surf, col, self.cam.w2s(ex, ey), 3)
        for k, ci in enumerate(cars):
            draw_car(surf, self.cam, X[k], Y[k], Hh[k], car_color(ci // G), highlight=(ci == self.follow and self.cam_mode == "follow"))
        surf.set_clip(clip)
        # Streckenname
        tx = self.view.x + 12 + 40
        r = pygame.Rect(tx, self.track_btn_y, 254, 30)
        ui.rrect(surf, (12, 13, 18), r, 7)
        n = len(tr.tracks)
        ui.text(surf, f"{track.name}  ({self.view_track + 1}/{n})", r.center, 15, ui.TEXT, True, "center")
        # Info zum verfolgten Auto
        if self.cam_mode == "follow" and cars:
            i = self.follow
            g = i // G
            info = f"Auto {i}  ·  Gruppe {g}  ·  {float(sim.speed()[i]) * 3.6:.0f} km/h"
            ui.text(surf, info, (self.view.x + 14, self.view.bottom - 14), 15, ui.TEXT, True, "bottomleft")
        if tr.paused:
            ui.text(surf, "PAUSIERT", self.view.center, 40, ui.ACCENT, True, "center")
        self._draw_side(surf)
        self.ui.draw(surf)
        ui.help_bar(surf, self.ui.hovered_help() or
                    "Tasten: 1–5 Tempo · Tab nächstes Auto · Bild↑/↓ Strecke · Leertaste Pause · Esc Beenden")

    def _draw_side(self, surf):
        S = self.side
        pygame.draw.rect(surf, ui.PANEL, S)
        pygame.draw.line(surf, ui.BORDER, S.topleft, S.bottomleft)
        tr = self.trainer
        st = tr.last_stats or (self.history[-1] if self.history else {})
        x, y = S.x + 16, S.y + 14
        if tr.paused:
            status, col = "Pausiert", ui.WARN
        elif tr.state == "lernen":
            status, col = "Lernschritt …", ui.BLUE
        else:
            status, col = ("Sammelt Erfahrung (Turbo)" if self.speed == "turbo" else f"Live {self.speed}×"), ui.GOOD
        ui.text(surf, status, (x, y), 17, col, True)
        y += 32
        rows = [
            ("Entscheidungen gesamt", ui.fmt_big(tr.total_steps)),
            ("Lernschritte", f"{tr.updates}"),
            ("Tempo der Simulation", f"{ui.fmt_big(st.get('sps', 0))} /s"),
            ("Diese Sitzung", ui.fmt_dur(self.t_session)),
            ("Gefahrene Strecke", f"{tr.km:,.0f} km".replace(",", ".")),
            ("Ø Tempo", f"{st.get('speed_kmh', 0):.0f} km/h"),
            ("Meter pro Unfall", f"{st.get('m_per_crash', 0):,.0f} m".replace(",", ".")),
            ("Berührungen pro km", f"{st.get('hits_per_km', 0):.1f}"),
        ]
        for k, v in rows:
            ui.text(surf, k, (x, y), 15, ui.DIM)
            ui.text(surf, v, (S.right - 16, y), 15, ui.TEXT, True, "topright")
            y += 22
        y += 8
        ui.text(surf, "Bestzeiten (saubere Runde)", (x, y), 15, ui.ACCENT, True)
        y += 24
        now = time.time()
        for t in tr.tracks[:5]:
            v = tr.best.get(t.name)
            fresh = now - self.new_best.get(t.name, 0) < 4
            ui.text(surf, t.name, (x, y), 14, ui.TEXT)
            ui.text(surf, ui.fmt_time(v) + ("  neu!" if fresh else ""), (S.right - 16, y), 14,
                    ui.GOOD if fresh else ui.ACCENT, fresh, "topright")
            y += 20
