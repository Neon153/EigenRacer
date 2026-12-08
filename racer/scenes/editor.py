"""
Strecken-Editor: Kontrollpunkte setzen/verschieben/löschen oder freihand zeichnen, Breite je Punkt,
Start und Richtung festlegen, live prüfen (Breite, Kurvenradius, Abstände), speichern, Probe fahren.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import pygame

from .. import models as M
from .. import ui
from ..app import Scene
from ..render import Camera
from ..track import MAX_WIDTH, MIN_WIDTH, Track, list_tracks, slug
from .common import track_preview, track_subtitle

ROAD = (70, 72, 80)
ROAD_EDGE = (150, 152, 160)
BG_E = (30, 46, 34)
GRID_C = (38, 56, 42)


class EditorScene(Scene):
    def __init__(self, app, track_name: str | None = None):
        super().__init__(app)
        self.points: list[list[float]] = []
        self.name = "Neue Strecke"
        self.description = ""
        self.start = 0
        self.reverse = False
        self.loaded_from: str | None = None
        self.loaded_builtin = False
        self.tool = "punkte"
        self.sel: int | None = None
        self.hover: int | None = None
        self.drag_point = False
        self.pan = None
        self.free_path: list[tuple[float, float]] = []
        self.undo: list = []
        self.redo: list = []
        self.dirty = False
        self.track: Track | None = None
        self.errors: list = []
        self.notes: list = []
        self.validate_at = 0.0
        self.cam = None
        self.loader = None
        self.default_w = 12.0
        self._pending_track = track_name

    def enter(self):
        self._validate()
        if self._pending_track:
            t = next((t for t in list_tracks() if t.name == self._pending_track), None)
            if t:
                self._load_track(t)

    # ------------------------------------------------------------------ Datenmodell
    def _snap(self):
        return (copy.deepcopy(self.points), self.start, self.reverse)

    def _push(self):
        self.undo.append(self._snap())
        self.undo = self.undo[-150:]
        self.redo.clear()
        self.dirty = True

    def _undo(self):
        if self.undo:
            self.redo.append(self._snap())
            self.points, self.start, self.reverse = self.undo.pop()
            self.sel = None
            self._changed()

    def _redo(self):
        if self.redo:
            self.undo.append(self._snap())
            self.points, self.start, self.reverse = self.redo.pop()
            self.sel = None
            self._changed()

    def _changed(self, validate_delay=0.25):
        """Nach jeder Änderung: Mittellinie neu berechnen, Prüfung leicht verzögert."""
        self.dirty = True
        if len(self.points) >= 4:
            try:
                self.track = Track(self.name, self.points, self.start % max(1, len(self.points)), self.reverse)
                self.track.build()
            except Exception:
                self.track = None
        else:
            self.track = None
        self.validate_at = time.time() + validate_delay
        self._render_key = None

    def _validate(self):
        self.validate_at = 0.0
        if len(self.points) < 4:
            self.errors = [("Mindestens 4 Punkte setzen (Linksklick).", None)]
            self.notes = []
            return
        t = Track(self.name, self.points, self.start % len(self.points), self.reverse)
        self.errors, self.notes = t.validate()
        if t._built:
            self.track = t

    def _load_track(self, t: Track):
        self.points = [list(p) for p in t.points]
        self.name = t.name
        self.description = t.description
        self.start, self.reverse = t.start, t.reverse
        self.loaded_from = t.name
        self.loaded_builtin = t.builtin
        self.undo.clear()
        self.redo.clear()
        self.sel = None
        self._changed(0)
        self._validate()
        self.dirty = False
        self.cam = None
        self._size = None

    # ------------------------------------------------------------------ Befehle
    def _new(self):
        def do():
            self.points = []
            self.name = "Neue Strecke"
            self.description = ""
            self.start, self.reverse = 0, False
            self.loaded_from, self.loaded_builtin = None, False
            self.undo.clear()
            self.redo.clear()
            self.sel = None
            self._changed(0)
            self._validate()
            self.dirty = False
            self._size = None
        if self.dirty and self.points:
            self.app.confirm("Neue Strecke", "Ungespeicherte Änderungen verwerfen?", do, yes="Verwerfen")
        else:
            do()

    def _open_loader(self):
        def do():
            self.loader = True
            self._size = None
        if self.dirty and self.points:
            self.app.confirm("Strecke laden", "Ungespeicherte Änderungen verwerfen?", do, yes="Verwerfen")
        else:
            do()

    def _save(self, then=None):
        name = self.name_in.value.strip() if hasattr(self, "name_in") else self.name
        if not name:
            self.app.error("Bitte einen Namen eingeben.")
            return
        self._validate()
        if self.errors:
            self.app.error("Nicht gespeichert: " + self.errors[0][0])
            return
        existing = {t.name: t for t in list_tracks()}
        same_slug = [t for t in existing.values() if slug(t.name) == slug(name) and t.name != name]
        if (name in existing and existing[name].builtin) or any(t.builtin for t in same_slug):
            self.app.error(f"„{name}“ ist eine eingebaute Strecke und bleibt unverändert – bitte einen anderen Namen wählen.")
            return

        def write():
            t = Track(name, self.points, self.start % len(self.points), self.reverse, self.description, builtin=False)
            t.save()
            self.name = name
            self.loaded_from, self.loaded_builtin = name, False
            self.dirty = False
            self.app.info(f"Strecke „{name}“ gespeichert.")
            if then:
                then()
        if (name in existing or same_slug) and name != self.loaded_from:
            self.app.confirm("Überschreiben?", f"Es gibt schon eine Strecke „{name}“. Überschreiben?", write,
                             yes="Überschreiben")
        else:
            write()

    def _delete(self):
        if not self.loaded_from:
            return
        t = next((t for t in list_tracks() if t.name == self.loaded_from), None)
        if not t:
            return
        if t.builtin:
            self.app.error("Eingebaute Strecken können nicht gelöscht werden.")
            return

        def do():
            try:
                getattr(t, "file").unlink()
            except Exception as ex:
                self.app.error(str(ex))
                return
            self.app.info(f"„{t.name}“ gelöscht.")
            self.loaded_from = None
            self.dirty = True
        self.app.confirm("Strecke löschen", f"„{t.name}“ endgültig löschen?", do, yes="Löschen")

    def _testdrive(self, ai=False):
        def go():
            t = next((t for t in list_tracks() if t.name == self.name), None)
            if t is None:
                return
            model = None
            if ai:
                ms = [m for m in M.list_models() if m["progress"].get("steps", 0) > 0]
                if not ms:
                    self.app.error("Noch kein trainiertes Modell vorhanden.")
                    return
                model = ms[0]["name"]
            from .race_view import RaceScene
            name = t.name
            self.app.switch(RaceScene(self.app, t, model, "zuschauen" if ai else "zeitfahren", 3 if ai else 0,
                                      1.0, 3, "last", on_back=lambda: self.app.switch(EditorScene(self.app, name))))
        if self.dirty or self.loaded_from != (self.name_in.value.strip() if hasattr(self, "name_in") else self.name):
            self._save(then=go)
        else:
            go()

    def _set_start(self):
        if self.sel is None:
            self.app.info("Erst einen Punkt anklicken – dort liegt dann Start/Ziel.")
            return
        self._push()
        # start bezieht sich auf die gespeicherte Punktreihenfolge
        self.start = self.sel
        self._changed()

    def _reverse(self):
        if len(self.points) < 4:
            return
        self._push()
        self.reverse = not self.reverse
        self._changed()

    def _smooth(self):
        if len(self.points) < 4:
            return
        self._push()
        P = np.array(self.points)
        Q = P.copy()
        Q[:, :2] = 0.5 * P[:, :2] + 0.25 * (np.roll(P[:, :2], 1, 0) + np.roll(P[:, :2], -1, 0))
        self.points = Q.tolist()
        self._changed()

    def _scale(self, f):
        if not self.points:
            return
        self._push()
        P = np.array(self.points)
        c = P[:, :2].mean(0)
        P[:, :2] = c + (P[:, :2] - c) * f
        self.points = P.tolist()
        self._changed()

    def _width_all(self):
        if not self.points:
            return
        self._push()
        for p in self.points:
            p[2] = float(self.w_slider.value)
        self._changed()

    def _set_width(self, v):
        self.default_w = float(v)
        if self.sel is not None and self.sel < len(self.points):
            if not getattr(self, "_w_drag_pushed", False):
                self._push()
                self._w_drag_pushed = True
            self.points[self.sel][2] = float(v)
            self._changed()

    def _back(self):
        def go():
            from .menu import MenuScene
            self.app.switch(MenuScene(self.app))
        if self.dirty and self.points:
            self.app.confirm("Editor verlassen", "Ungespeicherte Änderungen verwerfen?", go, yes="Verwerfen")
        else:
            go()

    # ------------------------------------------------------------------ Layout
    def layout(self, w, h):
        g = self.ui
        g.clear()
        pw = 350
        self.view = pygame.Rect(0, 56, w - pw, h - 56 - 34)
        self.side = pygame.Rect(w - pw, 56, pw, h - 56 - 34)
        if self.cam is None:
            self.cam = Camera(self.view.copy(), 300, 300, 1.2)
            if self.track:
                self.cam.fit(self.track, 0.85)
        self.cam.view = self.view.copy()
        S = self.side
        x, cw = S.x + 16, S.w - 32
        y = S.y + 14
        self.name_in = g.add(ui.TextInput((x, y, cw, 38), self.name, "Name der Strecke",
                                          help="Name der Strecke (wird beim Speichern verwendet)."))
        y += 48
        bw3 = (cw - 16) // 3
        g.add(ui.Button((x, y, bw3, 36), "Neu", self._new, size=15))
        g.add(ui.Button((x + bw3 + 8, y, bw3, 36), "Laden", self._open_loader, size=15))
        g.add(ui.Button((x + 2 * (bw3 + 8), y, bw3, 36), "Speichern", self._save, primary=True, size=15,
                        help="Strg+S. Gespeichert wird nur eine fahrbare Strecke."))
        y += 44
        bw2 = (cw - 8) // 2
        g.add(ui.Button((x, y, bw2, 36), "Testfahrt", lambda: self._testdrive(False), size=15,
                        help="Speichert und startet ein Zeitfahren auf dieser Strecke."))
        g.add(ui.Button((x + bw2 + 8, y, bw2, 36), "KI-Probefahrt", lambda: self._testdrive(True), size=15,
                        help="Speichert und lässt das zuletzt trainierte Modell hier fahren (zuschauen)."))
        y += 44
        g.add(ui.Button((x, y, bw2, 32), "Löschen", self._delete, size=14,
                        help="Löscht die geladene Strecke aus dem Ordner strecken/ (nicht bei eingebauten)."))
        y += 48
        ui_lab_y = y
        g.add(ui.Button((x, y + 24, bw2, 34), "Punkte", lambda: self._tool("punkte"), toggle=lambda: self.tool == "punkte",
                        size=15, help="Klick = Punkt einfügen · Ziehen = verschieben · Rechtsklick/Entf = löschen."))
        g.add(ui.Button((x + bw2 + 8, y + 24, bw2, 34), "Freihand", lambda: self._tool("freihand"),
                        toggle=lambda: self.tool == "freihand", size=15,
                        help="Mit gedrückter Maustaste einen Rundkurs malen – wird automatisch geschlossen und in Punkte umgewandelt."))
        self.tool_label_y = ui_lab_y
        y += 72
        selw = self.points[self.sel][2] if (self.sel is not None and self.sel < len(self.points)) else self.default_w
        self.w_slider = g.add(ui.Slider((x, y, cw, 40), "Breite (Punkt)", selw, lo=MIN_WIDTH, hi=MAX_WIDTH, step=0.5,
                                        fmt=lambda v: f"{v:.1f} m", on_change=self._set_width,
                                        help="Breite am ausgewählten Punkt (oder für neue Punkte). Tasten: [ und ]"))
        y += 52
        g.add(ui.Button((x, y, bw2, 32), "Breite für alle", self._width_all, size=14))
        g.add(ui.Button((x + bw2 + 8, y, bw2, 32), "Start hierher", self._set_start, size=14,
                        help="Start/Ziel an den ausgewählten Punkt legen."))
        y += 40
        g.add(ui.Button((x, y, bw2, 32), "Richtung umkehren", self._reverse, size=14, toggle=lambda: self.reverse))
        g.add(ui.Button((x + bw2 + 8, y, bw2, 32), "Glätten", self._smooth, size=14,
                        help="Zieht jeden Punkt etwas zu seinen Nachbarn – entschärft zu enge Kurven."))
        y += 40
        g.add(ui.Button((x, y, bw2, 32), "Größer (+10 %)", lambda: self._scale(1.1), size=14,
                        help="Ganze Strecke vergrößern – hilft bei „zu eng“ oder „zu dicht“."))
        g.add(ui.Button((x + bw2 + 8, y, bw2, 32), "Kleiner (−10 %)", lambda: self._scale(1 / 1.1), size=14))
        y += 46
        self.status_y = y
        g.add(ui.Button((self.view.x + 12, self.view.bottom - 48, 140, 36), "Zurück", self._back))
        self.lui = ui.Group()
        if self.loader:
            self._layout_loader(w, h)

    def _tool(self, t):
        self.tool = t

    def _layout_loader(self, w, h):
        g = self.lui
        box = pygame.Rect(0, 0, 560, min(620, h - 140))
        box.center = (w // 2, h // 2)
        self.loader_box = box
        lst = g.add(ui.ListBox((box.x + 20, box.y + 56, box.w - 40, box.h - 130), row_h=64,
                               on_double=lambda k: self._load_pick(k)))
        tracks = list_tracks()
        self._loader_tracks = {t.name: t for t in tracks}
        lst.set_items([(t.name, t.name, track_subtitle(t), track_preview(t, (90, 56))) for t in tracks])
        self.loader_list = lst
        g.add(ui.Button((box.right - 20 - 300, box.bottom - 56, 140, 38), "Laden",
                        lambda: self._load_pick(lst.selected_one()), primary=True))
        g.add(ui.Button((box.right - 20 - 150, box.bottom - 56, 150, 38), "Abbrechen", self._close_loader))

    def _close_loader(self):
        self.loader = None
        self._size = None

    def _load_pick(self, key):
        if not key:
            return
        t = self._loader_tracks.get(key)
        self.loader = None
        if t:
            self._load_track(t)
            if t.builtin:
                self.app.info("Eingebaute Strecke geladen – zum Speichern bitte einen neuen Namen vergeben.")
        self._size = None

    # ------------------------------------------------------------------ Geometrie-Helfer
    def _hit_point(self, sx, sy):
        best, bd = None, 12 ** 2
        for i, (x, y, _) in enumerate(self.points):
            px, py = self.cam.w2s(x, y)
            d = (px - sx) ** 2 + (py - sy) ** 2
            if d < bd:
                best, bd = i, d
        return best

    def _insert_index(self, wx, wy):
        n = len(self.points)
        if n < 3:
            return n
        best, bd = n, float("inf")
        for i in range(n):
            ax, ay = self.points[i][:2]
            bx, by = self.points[(i + 1) % n][:2]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy or 1e-9
            t = max(0.0, min(1.0, ((wx - ax) * dx + (wy - ay) * dy) / L2))
            d = (ax + t * dx - wx) ** 2 + (ay + t * dy - wy) ** 2
            if d < bd:
                best, bd = i + 1, d
        return best

    def _finish_freehand(self):
        path = self.free_path
        self.free_path = []
        if len(path) < 10:
            return
        P = np.array(path)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        L = seg.sum() + np.linalg.norm(P[-1] - P[0])
        if L < 300:
            self.app.error(f"Gezeichneter Kurs zu kurz ({L:.0f} m) – bitte größer zeichnen (mind. ~400 m).")
            return
        cum = np.concatenate([[0], np.cumsum(seg)])
        spacing = float(np.clip(L / 40, 20, 50))
        s = np.arange(0, cum[-1], spacing)
        xs = np.interp(s, cum, P[:, 0])
        ys = np.interp(s, cum, P[:, 1])
        if len(xs) > 4 and math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) < spacing * 0.6:
            xs, ys = xs[:-1], ys[:-1]
        self._push()
        self.points = [[float(x), float(y), self.default_w] for x, y in zip(xs, ys)]
        self.start, self.reverse = 0, False
        self.sel = None
        self._changed(0)
        self._validate()
        self.tool = "punkte"

    # ------------------------------------------------------------------ Ereignisse
    def handle(self, e):
        if self.loader:
            if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                self._close_loader()
                return True
            self.lui.handle(e)
            return True
        if self.ui.handle(e):
            if e.type == pygame.MOUSEBUTTONUP:
                self._w_drag_pushed = False
            return True
        if e.type == pygame.MOUSEBUTTONUP:
            self._w_drag_pushed = False
        typing = self.ui.typing()
        if e.type == pygame.KEYDOWN and not typing:
            ctrl = e.mod & pygame.KMOD_CTRL
            if e.key == pygame.K_ESCAPE:
                self._back()
            elif ctrl and e.key == pygame.K_z:
                self._undo()
            elif ctrl and e.key == pygame.K_y:
                self._redo()
            elif ctrl and e.key == pygame.K_s:
                self._save()
            elif e.key in (pygame.K_DELETE, pygame.K_BACKSPACE) and self.sel is not None:
                self._push()
                del self.points[self.sel]
                if self.start > self.sel:
                    self.start -= 1
                self.sel = None
                self._changed()
            elif e.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET, pygame.K_MINUS, pygame.K_PLUS,
                           pygame.K_KP_MINUS, pygame.K_KP_PLUS) and self.sel is not None:
                d = 1.0 if e.key in (pygame.K_RIGHTBRACKET, pygame.K_PLUS, pygame.K_KP_PLUS) else -1.0
                self._push()
                p = self.points[self.sel]
                p[2] = float(min(MAX_WIDTH, max(MIN_WIDTH, p[2] + d)))
                self.w_slider.value = p[2]
                self._changed()
            elif e.key == pygame.K_f and self.track:
                self.cam.fit(self.track, 0.85)
            return True
        mpos = getattr(e, "pos", None) or pygame.mouse.get_pos()
        if not self.view.collidepoint(mpos) and e.type != pygame.MOUSEBUTTONUP \
                and not (e.type == pygame.MOUSEMOTION and (self.drag_point or self.pan or self.free_path)):
            return False
        if e.type == pygame.MOUSEWHEEL:
            mx, my = mpos
            if pygame.key.get_mods() & pygame.KMOD_SHIFT and self.hover is not None:
                self._push()
                p = self.points[self.hover]
                p[2] = float(min(MAX_WIDTH, max(MIN_WIDTH, p[2] + e.y * 0.5)))
                if self.hover == self.sel:
                    self.w_slider.value = p[2]
                self._changed()
                return True
            wx, wy = self.cam.s2w(mx, my)
            self.cam.zoom = max(0.15, min(12.0, self.cam.zoom * (1.15 ** e.y)))
            nx, ny = self.cam.s2w(mx, my)
            self.cam.cx += wx - nx
            self.cam.cy += wy - ny
            return True
        if e.type == pygame.MOUSEBUTTONDOWN:
            wx, wy = self.cam.s2w(*e.pos)
            space = pygame.key.get_pressed()[pygame.K_SPACE]
            if e.button == 2 or (e.button == 1 and space):
                self.pan = e.pos
                return True
            if e.button == 3:
                i = self._hit_point(*e.pos)
                if i is not None:
                    self._push()
                    del self.points[i]
                    if self.start > i:
                        self.start -= 1
                    self.sel = None
                    self._changed()
                else:
                    self.pan = e.pos
                return True
            if e.button == 1:
                if self.tool == "freihand":
                    self.free_path = [(wx, wy)]
                    return True
                i = self._hit_point(*e.pos)
                if i is not None:
                    self.sel = i
                    self.w_slider.value = self.points[i][2]
                    self._push()
                    self.drag_point = True
                else:
                    self._push()
                    k = self._insert_index(wx, wy)
                    w_ = self.points[self.sel][2] if self.sel is not None and self.sel < len(self.points) else self.default_w
                    self.points.insert(k, [wx, wy, float(w_)])
                    if k <= self.start and len(self.points) > 1:
                        self.start += 1
                    self.sel = k
                    self.drag_point = True
                    self._changed()
                return True
        if e.type == pygame.MOUSEMOTION:
            if self.pan:
                dx, dy = e.pos[0] - self.pan[0], e.pos[1] - self.pan[1]
                self.cam.cx -= dx / self.cam.zoom
                self.cam.cy -= dy / self.cam.zoom
                self.pan = e.pos
                return True
            if self.free_path:
                wx, wy = self.cam.s2w(*e.pos)
                lx, ly = self.free_path[-1]
                if math.hypot(wx - lx, wy - ly) > 2.0:
                    self.free_path.append((wx, wy))
                return True
            if self.drag_point and self.sel is not None:
                wx, wy = self.cam.s2w(*e.pos)
                self.points[self.sel][0], self.points[self.sel][1] = wx, wy
                self._changed(10.0)       # Prüfung erst beim Loslassen
                return True
            self.hover = self._hit_point(*e.pos)
            return False
        if e.type == pygame.MOUSEBUTTONUP:
            if self.free_path and e.button == 1:
                self._finish_freehand()
            if self.drag_point:
                self.drag_point = False
                self._changed(0)
            self.pan = None
            return True
        return False

    def update(self, dt):
        super().update(dt)
        if self.validate_at and time.time() >= self.validate_at:
            self._validate()
        if hasattr(self, "name_in"):
            self.name = self.name_in.value.strip() or self.name

    # ------------------------------------------------------------------ Zeichnen
    def draw(self, surf):
        surf.fill(ui.BG)
        title = "Strecken-Editor"
        sub = f"{self.name}{' *' if self.dirty else ''}"
        self.header(surf, title, sub)
        V = self.view
        clip = surf.get_clip()
        surf.set_clip(V)
        surf.fill(BG_E, V)
        self._draw_grid(surf)
        self._draw_track(surf)
        self._draw_points(surf)
        if self.free_path:
            pts = [self.cam.w2s(x, y) for x, y in self.free_path]
            if len(pts) > 1:
                pygame.draw.lines(surf, ui.ACCENT, False, pts, 3)
            if len(pts) > 10:
                pygame.draw.line(surf, (120, 120, 120), pts[-1], pts[0], 1)
        if not self.points and not self.free_path:
            ui.text(surf, "Klicke, um Punkte zu setzen – oder wähle „Freihand“ und male einen Rundkurs.",
                    (V.centerx, V.centery), 18, ui.DIM, anchor="center")
            ui.text(surf, "Der Kurs wird automatisch geschlossen. 100 m ≈ " + f"{100 * self.cam.zoom:.0f} Pixel",
                    (V.centerx, V.centery + 28), 15, ui.FAINT, anchor="center")
        self._scale_bar(surf)
        surf.set_clip(clip)
        self._draw_side(surf)
        self.ui.draw(surf)
        if self.loader:
            shade = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            shade.fill((0, 0, 0, 160))
            surf.blit(shade, (0, 0))
            ui.panel(surf, self.loader_box, "Strecke laden")
            self.lui.draw(surf)
        ui.help_bar(surf, self.ui.hovered_help() or
                    "Linksklick Punkt setzen/wählen · Ziehen verschieben · Rechtsklick löschen · Mausrad Zoom · "
                    "Rechts/Mitte ziehen = Ansicht verschieben · Shift+Rad / [ ] Breite · F einpassen · Strg+Z/Y")

    def _draw_grid(self, surf):
        V = self.view
        step = 50.0
        while step * self.cam.zoom < 25:
            step *= 2
        x0, y0 = self.cam.s2w(V.x, V.y)
        x1, y1 = self.cam.s2w(V.right, V.bottom)
        gx = math.floor(x0 / step) * step
        while gx <= x1:
            sx, _ = self.cam.w2s(gx, 0)
            pygame.draw.line(surf, GRID_C, (sx, V.y), (sx, V.bottom))
            gx += step
        gy = math.floor(y0 / step) * step
        while gy <= y1:
            _, sy = self.cam.w2s(0, gy)
            pygame.draw.line(surf, GRID_C, (V.x, sy), (V.right, sy))
            gy += step

    def _scale_bar(self, surf):
        V = self.view
        L = 100.0
        while L * self.cam.zoom < 60:
            L *= 2
        while L * self.cam.zoom > 220 and L > 10:
            L /= 2
        px = L * self.cam.zoom
        x, y = V.right - 20 - px, V.bottom - 24
        pygame.draw.line(surf, ui.TEXT, (x, y), (x + px, y), 2)
        pygame.draw.line(surf, ui.TEXT, (x, y - 5), (x, y + 5), 2)
        pygame.draw.line(surf, ui.TEXT, (x + px, y - 5), (x + px, y + 5), 2)
        ui.text(surf, f"{L:.0f} m", (x + px / 2, y - 6), 13, ui.TEXT, anchor="midbottom")

    def _draw_track(self, surf):
        t = self.track
        if t is None or not t._built:
            if len(self.points) >= 2:
                pts = [self.cam.w2s(x, y) for x, y, _ in self.points]
                pygame.draw.lines(surf, (120, 124, 135), len(pts) > 2, pts, 2)
            return
        cam = self.cam
        step = 2 if t.length < 6000 else 4
        idx = np.arange(0, len(t.center), step)
        L = t.left[idx]
        R = t.right[idx]
        z, vx, vy = cam.zoom, cam.view.x + cam.view.w / 2, cam.view.y + cam.view.h / 2
        Ls = np.stack([vx + (L[:, 0] - cam.cx) * z, vy + (L[:, 1] - cam.cy) * z], 1).tolist()
        Rs = np.stack([vx + (R[:, 0] - cam.cx) * z, vy + (R[:, 1] - cam.cy) * z], 1).tolist()
        n = len(Ls)
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(surf, ROAD, [Ls[i], Ls[j], Rs[j], Rs[i]])
        pygame.draw.lines(surf, ROAD_EDGE, True, Ls, 2)
        pygame.draw.lines(surf, ROAD_EDGE, True, Rs, 2)
        # Mittellinie gestrichelt + Richtungspfeile
        C = t.center
        for k in range(0, len(C), 60):
            a = cam.w2s(*C[k])
            b = cam.w2s(*C[(k + 25) % len(C)])
            pygame.draw.line(surf, (110, 112, 120), a, b, 1)
        for k in range(30, len(C), 120):
            x, y = C[k]
            tx, ty = t.tangent[k]
            nx, ny = -ty, tx
            s = max(3.0, 8 / z)
            tri = [cam.w2s(x + tx * s, y + ty * s), cam.w2s(x - tx * s + nx * s * 0.7, y - ty * s + ny * s * 0.7),
                   cam.w2s(x - tx * s - nx * s * 0.7, y - ty * s - ny * s * 0.7)]
            pygame.draw.polygon(surf, (200, 200, 205), tri)
        # Start/Ziel
        c0, n0, h0 = t.center[0], t.normal[0], t.hw[0]
        a = cam.w2s(*(c0 + n0 * h0))
        b = cam.w2s(*(c0 - n0 * h0))
        pygame.draw.line(surf, (255, 255, 255), a, b, 5)
        pygame.draw.line(surf, (20, 20, 20), a, b, 2)
        ui.text(surf, "START", cam.w2s(*(c0 + n0 * (h0 + 6))), 13, ui.TEXT, True, "center")
        # Fehlerstellen
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6)
        for msg, pos in self.errors:
            if pos is None:
                continue
            p = cam.w2s(*pos)
            r = int(16 + 8 * pulse)
            pygame.draw.circle(surf, ui.BAD, p, r, 3)

    def _draw_points(self, surf):
        n = len(self.points)
        for i, (x, y, w) in enumerate(self.points):
            p = self.cam.w2s(x, y)
            sel = i == self.sel
            if sel:
                pygame.draw.circle(surf, (255, 255, 255), p, max(4, int(w / 2 * self.cam.zoom)), 1)
            col = ui.ACCENT if sel else ((255, 220, 140) if i == self.hover else (235, 235, 240))
            if i == self.start % max(1, n):
                pygame.draw.circle(surf, (40, 40, 40), p, 9)
                pygame.draw.circle(surf, (255, 255, 255), p, 9, 2)
            pygame.draw.circle(surf, (20, 20, 24), p, 7)
            pygame.draw.circle(surf, col, p, 5)

    def _draw_side(self, surf):
        S = self.side
        pygame.draw.rect(surf, ui.PANEL, S)
        pygame.draw.line(surf, ui.BORDER, S.topleft, S.bottomleft)
        x = S.x + 16
        ui.text(surf, "Werkzeug", (x, self.tool_label_y), 14, ui.DIM)
        y = self.status_y
        pygame.draw.line(surf, ui.BORDER, (x, y - 8), (S.right - 16, y - 8))
        t = self.track
        if t is not None and t._built:
            r_min = 1 / max(1e-6, float(np.abs(t.curvature).max()))
            rows = [("Länge", f"{t.length:,.0f} m".replace(",", ".")), ("Punkte", str(len(self.points))),
                    ("Engster Radius", f"{r_min:.0f} m"),
                    ("Breite", f"{2 * t.hw.min():.0f}–{2 * t.hw.max():.0f} m")]
        else:
            rows = [("Punkte", str(len(self.points)))]
        for k, v in rows:
            ui.text(surf, k, (x, y), 15, ui.DIM)
            ui.text(surf, v, (S.right - 16, y), 15, ui.TEXT, True, "topright")
            y += 22
        y += 8
        if self.validate_at:
            ui.text(surf, "Prüfe …", (x, y), 16, ui.DIM, True)
        elif self.errors:
            ui.text(surf, "Nicht fahrbar:", (x, y), 16, ui.BAD, True)
            y += 24
            for msg, _ in self.errors[:4]:
                for line in ui.wrap(msg, S.w - 40, 14):
                    if y > S.bottom - 20:
                        break
                    ui.text(surf, line, (x + 6, y), 14, (240, 170, 170))
                    y += 19
                y += 4
        else:
            r = ui.text(surf, "Fahrbar", (x, y), 16, ui.GOOD, True)
            pygame.draw.lines(surf, ui.GOOD, False, [(r.right + 8, r.centery), (r.right + 13, r.centery + 5),
                                                      (r.right + 22, r.centery - 5)], 3)
            y += 26
            tips = ["Tipp: Eine harte Strecke hat Haarnadeln (Radius 10–20 m), Schikanen und lange Geraden "
                    "davor – dort muss die KI lernen, spät und stark zu bremsen."]
            for line in ui.wrap(tips[0], S.w - 36, 13):
                if y > S.bottom - 20:
                    break
                ui.text(surf, line, (x, y), 13, ui.FAINT)
                y += 18
