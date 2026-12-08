"""Training einrichten: Modell wählen/anlegen, Fahrzeuge, Gruppen, Strecken, Lernparameter, Belohnung."""
from __future__ import annotations

from dataclasses import asdict

import pygame

from .. import models as M
from .. import ui
from ..app import Scene
from ..config import DEFAULT_REWARD
from ..track import list_tracks
from .common import device_info, model_subtitle, track_preview, track_subtitle

NET_SIZES = {"klein": (128, 2), "mittel": (256, 3), "groß": (512, 3)}
CAR_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192]


class TrainSetupScene(Scene):
    def __init__(self, app, select: str | None = None):
        super().__init__(app)
        self.select_name = select
        self.tp = M.TrainParams()
        self.tab = "strecken"
        self.net_size = "mittel"
        self.tracks = list_tracks()
        self.models: list[dict] = []

    def enter(self):
        self._refresh_models(self.select_name)

    # ------------------------------------------------------------------ Modelle
    def _refresh_models(self, select=None):
        self.models = M.list_models()
        if select is None and self.models:
            select = self.models[0]["name"]
        self.cur = None
        for m in self.models:
            if m["name"] == select:
                self.cur = m
        if self.cur:
            self.tp = M.TrainParams.from_dict(self.cur.get("train", {}))
        self._size = None   # Layout neu aufbauen

    def _selected(self, key):
        for m in self.models:
            if m["name"] == key:
                self.cur = m
                self.tp = M.TrainParams.from_dict(m.get("train", {}))
        self._size = None

    def _new(self):
        def ok(name):
            if not name:
                return
            hidden, layers = NET_SIZES[self.net_size]
            try:
                tp = M.TrainParams.from_dict(asdict(self.tp))
                M.create_model(name, hidden, layers, tp)
                self._refresh_models(M.safe_name(name))
                self.app.info(f"Modell „{M.safe_name(name)}“ angelegt ({hidden}×{layers}).")
            except Exception as ex:
                self.app.error(str(ex))
        n = len(self.models) + 1
        self.app.ask("Neues Modell", f"Name für das neue Modell (Netzgröße: {self.net_size}).", ok,
                     value=f"Fahrer {n}", ok="Anlegen")

    def _copy(self):
        if not self.cur:
            return
        src = self.cur["name"]

        def ok(name):
            try:
                M.copy_model(src, name)
                self._refresh_models(M.safe_name(name))
            except Exception as ex:
                self.app.error(str(ex))
        self.app.ask("Modell kopieren", f"Name der Kopie von „{src}“:", ok, value=f"{src} Kopie")

    def _rename(self):
        if not self.cur:
            return
        src = self.cur["name"]

        def ok(name):
            try:
                M.rename_model(src, name)
                self._refresh_models(M.safe_name(name))
            except Exception as ex:
                self.app.error(str(ex))
        self.app.ask("Umbenennen", f"Neuer Name für „{src}“:", ok, value=src)

    def _delete(self):
        if not self.cur:
            return
        name = self.cur["name"]

        def yes():
            M.delete_model(name)
            self._refresh_models()
        self.app.confirm("Modell löschen", f"„{name}“ mit allen Gewichten und dem Verlauf endgültig löschen?", yes,
                         yes="Löschen")

    def _start(self):
        if not self.cur:
            self.app.error("Lege zuerst ein Modell an (links „Neu“).")
            return
        if not self.tp.tracks:
            self.app.error("Mindestens eine Strecke auswählen.")
            return
        cfg = M.load_config(self.cur["name"])
        cfg["train"] = asdict(self.tp)
        M.save_config(cfg)
        from .train_view import TrainScene
        self.app.switch(TrainScene(self.app, self.cur["name"], self.tp))

    def _back(self):
        from .menu import MenuScene
        self.app.switch(MenuScene(self.app))

    # ------------------------------------------------------------------ Layout
    def layout(self, w, h):
        g = self.ui
        g.clear()
        top, bottom = 72, h - 34 - 70
        # --- links: Modelle
        L = pygame.Rect(20, top, 380 if w >= 1300 else 320, bottom - top)
        self.rL = L
        self.mlist = g.add(ui.ListBox((L.x + 12, L.y + 46, L.w - 24, L.h - 46 - 150),
                                      on_select=self._selected, on_double=lambda k: self._start(), row_h=52,
                                      help="Doppelklick startet das Training mit diesem Modell."))
        self.mlist.set_items([(m["name"], m["name"], model_subtitle(m)) for m in self.models])
        if self.cur:
            self.mlist.selected = {self.cur["name"]}
        y = L.bottom - 142
        g.add(ui.Choice((L.x + 12, y, L.w - 24, 36), "Netzgröße", list(NET_SIZES), self.net_size,
                        lambda v: setattr(self, "net_size", v),
                        names={k: f"{k} ({a}×{b})" for k, (a, b) in NET_SIZES.items()},
                        help="Gilt für das nächste neue Modell: Neuronen pro Schicht × Schichten. „mittel“ reicht für alle Strecken; "
                             "„groß“ lernt etwas feiner, braucht aber länger. Später nicht änderbar."))
        bw = (L.w - 24 - 10) // 2
        g.add(ui.Button((L.x + 12, y + 46, bw, 38), "Neu", self._new, help="Neues, untrainiertes Modell anlegen."))
        g.add(ui.Button((L.x + 22 + bw, y + 46, bw, 38), "Kopieren", self._copy,
                        help="Kopie des gewählten Modells – z. B. um Einstellungen auszuprobieren, ohne das Original zu verändern."))
        g.add(ui.Button((L.x + 12, y + 92, bw, 38), "Umbenennen", self._rename))
        g.add(ui.Button((L.x + 22 + bw, y + 92, bw, 38), "Löschen", self._delete))

        # --- Mitte: Grundeinstellungen
        mw = max(330, int((w - L.w - 60) * 0.47))
        C = pygame.Rect(L.right + 20, top, mw, bottom - top)
        self.rC = C
        x, cw = C.x + 18, C.w - 36
        yy = C.y + 52
        tp = self.tp

        def sl(label, attr, help, **kw):
            nonlocal yy
            s = g.add(ui.Slider((x, yy, cw, 40), label, getattr(tp, attr),
                                on_change=lambda v, a=attr: setattr(self.tp, a, v), help=help, **kw))
            yy += 56
            return s
        sl("Fahrzeuge gleichzeitig", "n_cars",
           "So viele Autos fahren parallel und sammeln Erfahrung. Mehr = schnelleres Lernen pro Minute "
           "(GPU: 1024–4096 sinnvoll, CPU: 64–256).", values=CAR_VALUES, fmt="{}")
        sl("Autos pro Gruppe", "group_size",
           "Autos, die sich eine Strecke teilen und berühren können. 1 = jeder fährt allein (lernt nur Fahren), "
           "4–6 = lernt auch Überholen und Ausweichen (wichtig für Rennen gegen dich).", lo=1, hi=10, step=1, fmt="{}")
        sl("Episodenlänge", "episode_s",
           "Nach dieser Spielzeit wird eine Gruppe neu an zufälliger Stelle aufgestellt. Länger = mehr ganze Runden.",
           lo=60, hi=600, step=30, fmt=lambda v: f"{v:.0f} s")
        g.add(ui.Choice((x, yy, cw, 36), "Rechengerät", ["auto", "cuda", "cpu"], tp.device,
                        lambda v: setattr(self.tp, "device", v),
                        names={"auto": "Automatisch", "cuda": "GPU (CUDA)", "cpu": "CPU"},
                        help="Automatisch nimmt die Grafikkarte, wenn PyTorch sie findet."))
        yy += 52
        self.summary_y = yy

        # --- rechts: Tabs
        R = pygame.Rect(C.right + 20, top, w - C.right - 40, bottom - top)
        self.rR = R
        tabs = [("strecken", "Strecken"), ("lernen", "Lernverfahren"), ("belohnung", "Belohnung")]
        tw = (R.w - 36 - 20) // 3
        for i, (k, lab) in enumerate(tabs):
            g.add(ui.Button((R.x + 18 + i * (tw + 10), R.y + 12, tw, 34), lab, lambda k=k: self._tab(k),
                            toggle=lambda k=k: self.tab == k, size=15 if tw >= 120 else 13))
        ry = R.y + 60
        rx, rw = R.x + 18, R.w - 36
        if self.tab == "strecken":
            self.tlist = g.add(ui.ListBox((rx, ry, rw, R.bottom - ry - 12), multi=True, row_h=64,
                                          on_select=self._track_toggled,
                                          help="Auf allen markierten Strecken wird gleichzeitig trainiert. "
                                               "Mehrere Strecken = die KI fährt auch auf neuen Strecken besser."))
            items = []
            for t in self.tracks:
                try:
                    items.append((t.name, t.name, track_subtitle(t), track_preview(t, (90, 56))))
                except Exception:
                    items.append((t.name, t.name, "fehlerhaft"))
            self.tlist.set_items(items)
            self.tlist.selected = {n for n in tp.tracks if any(t.name == n for t in self.tracks)}
        elif self.tab == "lernen":
            yy2 = ry

            def sl2(label, attr, help, **kw):
                nonlocal yy2
                g.add(ui.Slider((rx, yy2, rw, 40), label, getattr(self.tp, attr),
                                on_change=lambda v, a=attr: setattr(self.tp, a, v), help=help, **kw))
                yy2 += 52
            sl2("Lernrate", "lr", "Schrittweite beim Anpassen der Gewichte. Zu groß = instabil, zu klein = langsam.",
                lo=1e-5, hi=2e-3, log=True, fmt="{:.1e}")
            sl2("Rollout-Länge", "rollout", "Entscheidungen pro Auto, bevor gelernt wird (×Fahrzeuge = Datenmenge pro Lernschritt).",
                values=[16, 32, 64, 128, 256], fmt="{}")
            sl2("Durchläufe (Epochs)", "epochs", "Wie oft die gesammelten Daten pro Lernschritt verwendet werden.",
                lo=1, hi=10, step=1, fmt="{}")
            sl2("Minibatches", "minibatches", "In so viele Teile werden die Daten pro Durchlauf aufgeteilt.",
                values=[1, 2, 4, 8, 16, 32], fmt="{}")
            sl2("Weitsicht (Gamma)", "gamma", "Wie stark zukünftige Belohnung zählt. 0,995 ≈ 10 s voraus – wichtig fürs rechtzeitige Bremsen.",
                values=[0.98, 0.99, 0.995, 0.997, 0.999], fmt="{}")
            sl2("GAE Lambda", "lam", "Glättung der Vorteilsschätzung (0,95 ist Standard).", values=[0.9, 0.95, 0.97, 0.99], fmt="{}")
            sl2("Clip", "clip", "Wie weit sich die Fahrweise pro Lernschritt höchstens ändern darf.",
                values=[0.1, 0.15, 0.2, 0.25, 0.3], fmt="{}")
            sl2("Entdeckerdrang (Entropie)", "ent_coef", "Belohnt Ausprobieren. Höher = mehr Variation, langsameres Feinschleifen.",
                values=[0.0, 0.0005, 0.001, 0.002, 0.005, 0.01], fmt="{}")
            sl2("KL-Bremse", "target_kl", "Bricht den Lernschritt ab, wenn sich die Politik zu stark ändert (0 = aus).",
                values=[0.0, 0.01, 0.02, 0.03, 0.05, 0.1], fmt="{}")
            g.add(ui.Button((rx, R.bottom - 50, 180, 36), "Standardwerte", self._defaults_learn))
        else:
            yy2 = ry
            rw_ = self.tp.reward

            def sl3(label, key, help, **kw):
                nonlocal yy2
                g.add(ui.Slider((rx, yy2, rw, 40), label, rw_[key],
                                on_change=lambda v, k=key: self.tp.reward.__setitem__(k, v), help=help, **kw))
                yy2 += 52
            sl3("Fortschritt pro Meter", "progress", "Hauptbelohnung: jeder Meter entlang der Strecke in Fahrtrichtung.",
                lo=0.01, hi=0.5, step=0.01, fmt="{:.2f}")
            sl3("Unfall (Wand)", "crash", "Strafe bei Wandkontakt. Das Auto wird danach an derselben Stelle neu gestartet.",
                lo=-50, hi=0, step=1, fmt="{:.0f}")
            sl3("Feststecken / Falschfahren", "stuck", "Strafe, wenn das Auto 3 s steht oder 2 s falsch herum fährt.",
                lo=-20, hi=0, step=0.5, fmt="{:.1f}")
            sl3("Berührung anderer Autos", "car_hit", "Strafe pro m/s Aufprallgeschwindigkeit. Stärker = fairere, vorsichtigere KI.",
                lo=-0.5, hi=0, step=0.01, fmt="{:.2f}")
            sl3("Überholen", "overtake", "Bonus pro gewonnenem Platz in der Gruppe (Verlust = gleich große Strafe).",
                lo=0, hi=3, step=0.1, fmt="{:.1f}")
            sl3("Zeitstrafe pro Entscheidung", "step", "Kleine Strafe pro Schritt – macht Trödeln unattraktiv.",
                lo=-0.05, hi=0, step=0.001, fmt="{:.3f}")
            g.add(ui.Button((rx, R.bottom - 50, 180, 36), "Standardwerte", self._defaults_reward))

        # --- unten
        g.add(ui.Button((20, h - 34 - 56, 160, 42), "Zurück", self._back, key=pygame.K_ESCAPE))
        self.start_btn = g.add(ui.Button((w - 20 - 240, h - 34 - 56, 240, 42), "Training starten", self._start,
                                         primary=True, size=18))
        self.start_btn.enabled = self.cur is not None

    def _tab(self, k):
        self.tab = k
        self._size = None

    def _track_toggled(self, key):
        self.tp.tracks = [t.name for t in self.tracks if t.name in self.tlist.selected]

    def _defaults_learn(self):
        d = M.TrainParams()
        for k in ("lr", "rollout", "epochs", "minibatches", "gamma", "lam", "clip", "ent_coef", "target_kl"):
            setattr(self.tp, k, getattr(d, k))
        self._size = None

    def _defaults_reward(self):
        self.tp.reward = DEFAULT_REWARD.to_dict()
        self._size = None

    # ------------------------------------------------------------------ Zeichnen
    def draw(self, surf):
        surf.fill(ui.BG)
        self.header(surf, "KI trainieren", device_info())
        ui.panel(surf, self.rL, "Modelle")
        ui.panel(surf, self.rC, "Training")
        ui.panel(surf, self.rR)
        if not self.models:
            ui.text(surf, "Noch kein Modell.", (self.rL.centerx, self.rL.y + 120), 16, ui.DIM, anchor="center")
            ui.text(surf, "Unten auf „Neu“ klicken.", (self.rL.centerx, self.rL.y + 144), 15, ui.FAINT, anchor="center")
        self.ui.draw(surf)
        # Zusammenfassung
        tp = self.tp
        G = max(1, int(tp.group_size))
        E = -(-int(tp.n_cars) // G)
        nt = max(1, len(tp.tracks))
        x, y = self.rC.x + 18, self.summary_y
        lines = [
            f"{E * G} Autos in {E} Gruppen à {G}",
            f"{len(tp.tracks)} Strecke(n) → ca. {E // nt} Gruppen pro Strecke",
            f"{tp.rollout * E * G:,} Erfahrungen pro Lernschritt".replace(",", "."),
        ]
        if G == 1:
            lines.append("Ohne Gegner: lernt Fahren, aber kein Überholen")
        if E < nt:
            lines.append("Zu wenige Gruppen für alle Strecken!")
        for i, l in enumerate(lines):
            col = ui.WARN if ("!" in l or "Ohne" in l) else ui.DIM
            ui.text(surf, l, (x, y + i * 22), 15, col)
        if self.cur:
            cfg = self.cur
            yb = y + len(lines) * 22 + 18
            pygame.draw.line(surf, ui.BORDER, (x, yb - 8), (self.rC.right - 18, yb - 8))
            ui.text(surf, f"Modell „{cfg['name']}“", (x, yb), 16, ui.TEXT, True)
            n = cfg["net"]
            p = cfg["progress"]
            info = [f"Netz: {n['hidden']} Neuronen × {n['layers']} Schichten",
                    f"Trainiert: {ui.fmt_big(p.get('steps', 0))} Entscheidungen, " + f"{p.get('km', 0):,.0f} km".replace(",", "."),
                    f"Gefahrene Spielzeit: {ui.fmt_dur(p.get('seconds', 0))}"]
            for i, l in enumerate(info):
                ui.text(surf, l, (x, yb + 26 + i * 21), 14, ui.DIM)
            best = cfg.get("best_laps", {})
            yb2 = yb + 26 + len(info) * 21 + 8
            if best:
                ui.text(surf, "Bestzeiten im Training:", (x, yb2), 14, ui.DIM)
                for i, (k, v) in enumerate(sorted(best.items())):
                    if yb2 + 22 + i * 20 > self.rC.bottom - 20:
                        break
                    ui.text(surf, k, (x + 10, yb2 + 22 + i * 20), 14, ui.TEXT)
                    ui.text(surf, ui.fmt_time(v), (self.rC.right - 18, yb2 + 22 + i * 20), 14, ui.ACCENT, anchor="topright")
        ui.help_bar(surf, self.ui.hovered_help() or "Tipp: Mit dem Mausrad lassen sich Regler fein verstellen.")
