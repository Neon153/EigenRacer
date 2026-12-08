"""Hauptfenster, Szenenwechsel und Ereignisschleife."""
from __future__ import annotations

import os
import sys
import traceback

import pygame

from . import ui
from .config import ensure_dirs


class Scene:
    title = ""

    def __init__(self, app: "App"):
        self.app = app
        self.ui = ui.Group()
        self._size = None

    # Lebenszyklus
    def enter(self):
        pass

    def leave(self):
        pass

    def layout(self, w: int, h: int):
        pass

    def handle(self, e) -> bool:
        return self.ui.handle(e)

    def update(self, dt: float):
        self.ui.update(dt)

    def draw(self, surf: pygame.Surface):
        surf.fill(ui.BG)
        self.ui.draw(surf)

    def ensure_layout(self, surf):
        size = surf.get_size()
        if size != self._size:
            self._size = size
            self.layout(*size)

    def header(self, surf, title, sub=""):
        w = surf.get_width()
        pygame.draw.rect(surf, (12, 13, 18), (0, 0, w, 56))
        pygame.draw.line(surf, ui.BORDER, (0, 56), (w, 56))
        ui.text(surf, "EIGEN", (20, 28), 22, ui.ACCENT, True, "midleft")
        x = 20 + ui.text_w("EIGEN", 22, True)
        ui.text(surf, "RACER", (x, 28), 22, ui.TEXT, True, "midleft")
        x += ui.text_w("RACER", 22, True) + 24
        ui.text(surf, title, (x, 28), 18, ui.TEXT, False, "midleft")
        if sub:
            ui.text(surf, sub, (w - 20, 28), 14, ui.DIM, False, "midright")


class App:
    def __init__(self, size=(1360, 840)):
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")   # scharf bei Windows-Skalierung
        pygame.init()
        pygame.joystick.init()
        ensure_dirs()
        from .tracks_builtin import install_builtin
        install_builtin()            # fehlende eingebaute Strecken wiederherstellen
        try:
            info = pygame.display.Info()
            if info.current_w > 0 and info.current_h > 0:
                size = (min(size[0], int(info.current_w * 0.92)), min(size[1], int(info.current_h * 0.88)))
        except Exception:
            pass
        size = (max(1100, size[0]), max(700, size[1]))
        self.screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("EigenRacer – KI lernt Rennfahren")
        self.clock = pygame.time.Clock()
        self.toast = ui.Toast()
        self.dialog: ui.Dialog | None = None
        self.scene: Scene | None = None
        self.running = True
        self.joysticks = {}
        self.fps = 0.0

    # ------------------------------------------------------------------
    def switch(self, scene: Scene):
        if self.scene:
            self.scene.leave()
        self.scene = scene
        scene._size = None
        scene.enter()

    def message(self, title, msg, buttons=(("OK", None),), input_value=None, placeholder=""):
        self.dialog = ui.Dialog(title, msg, buttons, input_value, placeholder)

    def confirm(self, title, msg, on_yes, yes="Ja", no="Abbrechen"):
        self.message(title, msg, ((yes, on_yes), (no, None)))

    def ask(self, title, msg, on_ok, value="", placeholder="", ok="OK"):
        self.message(title, msg, ((ok, on_ok), ("Abbrechen", None)), input_value=value, placeholder=placeholder)

    def error(self, msg):
        self.toast.show(msg, ui.BAD, 5.0)

    def info(self, msg):
        self.toast.show(msg, ui.TEXT, 3.0)

    # ------------------------------------------------------------------
    def run(self, first_scene_cls=None):
        from .scenes.menu import MenuScene
        self.switch((first_scene_cls or MenuScene)(self))
        while self.running:
            dt = min(self.clock.tick(60) / 1000.0, 0.1)
            self.tick(dt)
            pygame.display.flip()
        if self.scene:
            self.scene.leave()
        pygame.quit()

    def tick(self, dt: float):
        """Ein Frame: Ereignisse, Aktualisieren, Zeichnen (ohne flip)."""
        self.fps = self.clock.get_fps()
        self.scene.ensure_layout(self.screen)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.quit()
                continue
            if e.type == pygame.KEYDOWN and e.key == pygame.K_F11:
                try:
                    pygame.display.toggle_fullscreen()
                except pygame.error:
                    pass
                continue
            if e.type == pygame.JOYDEVICEADDED:
                j = pygame.joystick.Joystick(e.device_index)
                self.joysticks[j.get_instance_id()] = j
            elif e.type == pygame.JOYDEVICEREMOVED:
                self.joysticks.pop(e.instance_id, None)
            if self.dialog and not self.dialog.closed:
                self.dialog.handle(e)
                continue
            try:
                self.scene.handle(e)
            except Exception as ex:  # Fehler anzeigen statt abstürzen
                traceback.print_exc()
                self.error(f"Fehler: {ex}")
        if self.dialog and self.dialog.closed:
            self.dialog = None
        try:
            self.scene.ensure_layout(self.screen)
            self.scene.update(dt)
            self.scene.ensure_layout(self.screen)
            self.scene.draw(self.screen)
        except Exception as ex:
            traceback.print_exc()
            self.error(f"Fehler: {ex}")
            from .scenes.menu import MenuScene
            if not isinstance(self.scene, MenuScene):
                self.switch(MenuScene(self))
        self.toast.update(dt)
        self.toast.draw(self.screen)
        if self.dialog:
            self.dialog.draw(self.screen)

    def quit(self):
        self.running = False


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    app = App()
    first = None
    if "--editor" in argv:
        from .scenes.editor import EditorScene
        first = EditorScene
    app.run(first)
