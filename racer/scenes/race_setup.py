"""Rennen einrichten: Strecke, KI-Modell, Gegnerzahl, Stärke, Runden, Startplatz."""
from __future__ import annotations

import pygame

from .. import models as M
from .. import ui
from ..app import Scene
from ..track import list_tracks
from .common import model_subtitle, track_preview, track_subtitle

MODES = {"rennen": "Rennen gegen KI", "zeitfahren": "Zeitfahren (allein)", "zuschauen": "KI gegen KI (zuschauen)"}
STARTS = {"last": "Letzter", "random": "Zufällig", "first": "Pole Position"}

_last = {"track": None, "model": None, "mode": "rennen", "n_ai": 5, "strength": 100, "laps": 3, "start": "last"}


class RaceSetupScene(Scene):
    def __init__(self, app, model: str | None = None, track: str | None = None):
        super().__init__(app)
        self.tracks = list_tracks()
        self.models = [m for m in M.list_models()]
        self.opt = dict(_last)
        if model:
            self.opt["model"] = model
        if track:
            self.opt["track"] = track
        names = [t.name for t in self.tracks]
        if self.opt["track"] not in names and names:
            self.opt["track"] = names[0]
        mnames = [m["name"] for m in self.models]
        if self.opt["model"] not in mnames:
            trained = [m["name"] for m in self.models if m["progress"].get("steps", 0) > 0]
            self.opt["model"] = (trained or mnames or [None])[0]

    def layout(self, w, h):
        g = self.ui
        g.clear()
        top, bottom = 72, h - 34 - 70
        L = pygame.Rect(20, top, int((w - 60) * 0.55), bottom - top)
        R = pygame.Rect(L.right + 20, top, w - L.right - 40, bottom - top)
        self.rL, self.rR = L, R
        lw = min(360, L.w // 2 - 20)
        self.tlist = g.add(ui.ListBox((L.x + 12, L.y + 46, lw, L.h - 58), row_h=64, on_select=self._pick_track,
                                      on_double=lambda k: self._start()))
        self.tlist.set_items([(t.name, t.name, track_subtitle(t), track_preview(t, (80, 50))) for t in self.tracks])
        if self.opt["track"]:
            self.tlist.selected = {self.opt["track"]}
        self.preview_rect = pygame.Rect(L.x + 12 + lw + 16, L.y + 46, L.right - (L.x + 12 + lw + 16) - 14, L.h - 58)

        x, cw = R.x + 16, R.w - 32
        mh = max(140, min(260, R.h - 400))
        ui_m = g.add(ui.ListBox((x, R.y + 46, cw, mh), row_h=52, on_select=self._pick_model,
                                help="Gegen welches trainierte Modell du fährst."))
        ui_m.set_items([(m["name"], m["name"], model_subtitle(m)) for m in self.models])
        if self.opt["model"]:
            ui_m.selected = {self.opt["model"]}
        self.mlist = ui_m
        y = R.y + 46 + mh + 16
        g.add(ui.Choice((x, y, cw, 36), "Modus", list(MODES), self.opt["mode"], lambda v: self._set("mode", v),
                        names=MODES, help="Rennen: du gegen die KI · Zeitfahren: allein auf Bestzeit · Zuschauen: nur KIs."))
        y += 50
        self.s_ai = g.add(ui.Slider((x, y, cw, 40), "Gegner", self.opt["n_ai"], lo=1, hi=9, step=1, fmt="{}",
                                    on_change=lambda v: self._set("n_ai", v), help="Anzahl der KI-Autos."))
        y += 54
        self.s_str = g.add(ui.Slider((x, y, cw, 40), "KI-Stärke", self.opt["strength"], lo=50, hi=100, step=5,
                                     fmt=lambda v: f"{v} %", on_change=lambda v: self._set("strength", v),
                                     help="Bei weniger als 100 % hat die KI weniger Motorleistung. Die Fahrweise bleibt die gelernte."))
        y += 54
        g.add(ui.Slider((x, y, cw, 40), "Runden", self.opt["laps"], lo=1, hi=20, step=1, fmt="{}",
                        on_change=lambda v: self._set("laps", v)))
        y += 54
        self.c_start = g.add(ui.Choice((x, y, cw, 36), "Dein Startplatz", list(STARTS), self.opt["start"],
                                       lambda v: self._set("start", v), names=STARTS))
        self.controls_y = y + 54
        g.add(ui.Button((20, h - 34 - 56, 160, 42), "Zurück", self._back, key=pygame.K_ESCAPE))
        g.add(ui.Button((w - 20 - 240, h - 34 - 56, 240, 42), "Los geht's", self._start, primary=True, size=18))
        self._apply_mode()

    def _set(self, k, v):
        self.opt[k] = v
        _last.update(self.opt)
        if k == "mode":
            self._apply_mode()

    def _apply_mode(self):
        m = self.opt["mode"]
        self.s_ai.enabled = m != "zeitfahren"
        self.s_str.enabled = m != "zeitfahren"
        self.c_start.enabled = m == "rennen"

    def _pick_track(self, k):
        self._set("track", k)

    def _pick_model(self, k):
        self._set("model", k)

    def _back(self):
        from .menu import MenuScene
        self.app.switch(MenuScene(self.app))

    def _start(self):
        o = self.opt
        track = next((t for t in self.tracks if t.name == o["track"]), None)
        if track is None:
            self.app.error("Bitte eine Strecke wählen.")
            return
        if o["mode"] != "zeitfahren" and not o["model"]:
            self.app.error("Noch kein Modell vorhanden – zuerst unter „KI trainieren“ eins anlegen und trainieren.")
            return
        errs, _ = track.validate()
        if errs:
            self.app.error(f"Strecke nicht fahrbar: {errs[0][0]}")
            return
        _last.update(o)
        from .race_view import RaceScene
        self.app.switch(RaceScene(self.app, track, o["model"], o["mode"], int(o["n_ai"]),
                                  o["strength"] / 100.0, int(o["laps"]), o["start"]))

    def draw(self, surf):
        surf.fill(ui.BG)
        self.header(surf, "Rennen fahren")
        ui.panel(surf, self.rL, "Strecke")
        ui.panel(surf, self.rR, "Gegner")
        self.ui.draw(surf)
        t = next((t for t in self.tracks if t.name == self.opt["track"]), None)
        P = self.preview_rect
        if t:
            ui.rrect(surf, ui.PANEL2, P, 8)
            img = track_preview(t, (P.w - 20, P.h - 150), color=(215, 217, 225))
            surf.blit(img, img.get_rect(midtop=(P.centerx, P.y + 10)))
            t.ensure_built()
            y = P.bottom - 132
            ui.text(surf, t.name, (P.x + 14, y), 18, ui.TEXT, True)
            r_min = 1 / max(1e-6, float(abs(t.curvature).max()))
            ui.text(surf, f"{t.length:,.0f} m · engster Radius {r_min:.0f} m".replace(",", "."), (P.x + 14, y + 28), 14, ui.DIM)
            for i, line in enumerate(ui.wrap(t.description or "", P.w - 28, 14)[:4]):
                ui.text(surf, line, (P.x + 14, y + 52 + i * 19), 14, ui.FAINT)
        m = next((m for m in self.models if m["name"] == self.opt["model"]), None)
        x = self.rR.x + 16
        y = self.controls_y
        if m and t:
            b = m.get("best_laps", {}).get(t.name)
            s = f"Bestzeit der KI hier (Training): {ui.fmt_time(b)}" if b else "Die KI ist auf dieser Strecke noch keine saubere Runde gefahren."
            ui.text(surf, s, (x, y), 14, ui.ACCENT if b else ui.WARN)
            y += 26
        lines = ["Steuerung: Pfeiltasten oder WASD · R = zurück auf die Strecke",
                 "Esc = Pause · C = Kamera-Zoom · Gamepad: Stick lenkt, Trigger geben Gas/Bremse"]
        for i, l in enumerate(lines):
            if y + i * 20 < self.rR.bottom - 10:
                ui.text(surf, l, (x, y + i * 20), 13, ui.FAINT)
        ui.help_bar(surf, self.ui.hovered_help())
