"""Eigene, schlanke Widgets für pygame-ce: Buttons, Regler, Listen, Eingabefelder, Diagramme."""
from __future__ import annotations

import math
import time

import pygame

# --------------------------------------------------------------------------- Farben
BG = (16, 18, 24)
PANEL = (26, 29, 38)
PANEL2 = (34, 38, 50)
PANEL3 = (44, 49, 64)
BORDER = (60, 66, 84)
TEXT = (232, 234, 240)
DIM = (150, 156, 172)
FAINT = (100, 106, 122)
ACCENT = (255, 176, 32)
ACCENT_D = (190, 125, 10)
BLUE = (70, 160, 255)
GOOD = (80, 200, 120)
BAD = (235, 80, 80)
WARN = (240, 200, 60)

_fonts: dict = {}
_FONT_NAMES = "segoeui,dejavusans,arial,liberationsans,helvetica"


def font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    f = _fonts.get(key)
    if f is None:
        try:
            f = pygame.font.SysFont(_FONT_NAMES, size, bold=bold)
        except Exception:
            f = pygame.font.Font(None, int(size * 1.3))
        _fonts[key] = f
    return f


def mono(size: int) -> pygame.font.Font:
    key = ("mono", size)
    f = _fonts.get(key)
    if f is None:
        try:
            f = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", size)
        except Exception:
            f = pygame.font.Font(None, int(size * 1.3))
        _fonts[key] = f
    return f


def text(surf, s, pos, size=16, color=TEXT, bold=False, anchor="topleft", f=None):
    img = (f or font(size, bold)).render(str(s), True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


def text_w(s, size=16, bold=False) -> int:
    return font(size, bold).size(str(s))[0]


def wrap(s: str, width: int, size=15) -> list[str]:
    f = font(size)
    out = []
    for para in str(s).split("\n"):
        words, line = para.split(" "), ""
        for w in words:
            t = (line + " " + w).strip()
            if f.size(t)[0] <= width or not line:
                line = t
            else:
                out.append(line)
                line = w
        out.append(line)
    return out


def rrect(surf, color, rect, r=6, width=0):
    pygame.draw.rect(surf, color, rect, width, border_radius=r)


def fmt_time(t: float | None) -> str:
    if t is None or t != t or t <= 0:
        return "–:––.–––"
    m = int(t // 60)
    return f"{m}:{t - 60 * m:06.3f}"


def fmt_big(n: float) -> str:
    n = float(n)
    for unit, div in (("Mrd", 1e9), ("Mio", 1e6), ("k", 1e3)):
        if abs(n) >= div:
            return f"{n / div:.2f} {unit}".replace(".", ",")
    return f"{n:.0f}"


def fmt_dur(sec: float) -> str:
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


# --------------------------------------------------------------------------- Basis
class Widget:
    help = ""

    def __init__(self, rect=(0, 0, 10, 10)):
        self.rect = pygame.Rect(rect)
        self.visible = True
        self.enabled = True
        self.hover = False

    def handle(self, e) -> bool:
        return False

    def update(self, dt):
        pass

    def draw(self, surf):
        pass


class Group:
    """Sammlung von Widgets mit gemeinsamem Event-Handling und Hilfetext beim Überfahren."""

    def __init__(self):
        self.items: list[Widget] = []
        self.focus: Widget | None = None

    def add(self, w):
        self.items.append(w)
        return w

    def clear(self):
        self.items.clear()
        self.focus = None

    def handle(self, e) -> bool:
        if e.type == pygame.MOUSEMOTION:
            for w in self.items:
                w.hover = w.visible and w.rect.collidepoint(e.pos)
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            hit = None
            for w in self.items:
                if w.visible and w.enabled and w.rect.collidepoint(e.pos):
                    hit = w
            if self.focus is not None and self.focus is not hit and hasattr(self.focus, "blur"):
                self.focus.blur()
            self.focus = hit
        for w in reversed(self.items):
            if w.visible and w.enabled and w.handle(e):
                return True
        return False

    def update(self, dt):
        for w in self.items:
            if w.visible:
                w.update(dt)

    def draw(self, surf):
        for w in self.items:
            if w.visible:
                w.draw(surf)
        for w in self.items:
            if w.visible and hasattr(w, "draw_overlay"):
                w.draw_overlay(surf)

    def hovered_help(self) -> str:
        for w in self.items:
            if w.visible and w.hover and w.help:
                return w.help
        return ""

    def typing(self) -> bool:
        return isinstance(self.focus, TextInput) and self.focus.active


class Label(Widget):
    def __init__(self, rect, s, size=16, color=TEXT, bold=False, align="left"):
        super().__init__(rect)
        self.s, self.size, self.color, self.bold, self.align = s, size, color, bold, align

    def draw(self, surf):
        s = self.s() if callable(self.s) else self.s
        if self.align == "center":
            text(surf, s, self.rect.center, self.size, self.color, self.bold, "center")
        elif self.align == "right":
            text(surf, s, self.rect.midright, self.size, self.color, self.bold, "midright")
        else:
            text(surf, s, self.rect.midleft, self.size, self.color, self.bold, "midleft")


class Button(Widget):
    def __init__(self, rect, label, on_click=None, primary=False, help="", size=16, toggle=None, key=None):
        super().__init__(rect)
        self.label, self.on_click, self.primary, self.help, self.size = label, on_click, primary, help, size
        self.toggle = toggle          # None oder Funktion -> bool (aktiv hervorgehoben)
        self.key = key
        self.down = False

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            self.down = True
            return True
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.down:
            self.down = False
            if self.rect.collidepoint(e.pos) and self.on_click:
                self.on_click()
            return True
        if self.key and e.type == pygame.KEYDOWN and e.key == self.key and self.on_click:
            self.on_click()
            return True
        return False

    def draw(self, surf):
        active = self.toggle() if self.toggle else False
        if not self.enabled:
            bg, fg = PANEL2, FAINT
        elif self.primary:
            bg = ACCENT if not self.hover else (255, 196, 80)
            fg = (20, 20, 20)
        elif active:
            bg, fg = (80, 64, 24), ACCENT
        else:
            bg = PANEL3 if self.hover else PANEL2
            fg = TEXT
        if self.down and self.enabled:
            bg = tuple(max(0, c - 25) for c in bg)
        rrect(surf, bg, self.rect, 7)
        rrect(surf, ACCENT if active else BORDER, self.rect, 7, 1)
        lab = self.label() if callable(self.label) else self.label
        text(surf, lab, self.rect.center, self.size, fg, self.primary or active, "center")


class Checkbox(Widget):
    def __init__(self, rect, label, value=False, on_change=None, help=""):
        super().__init__(rect)
        self.label, self.value, self.on_change, self.help = label, value, on_change, help

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            self.value = not self.value
            if self.on_change:
                self.on_change(self.value)
            return True
        return False

    def draw(self, surf):
        b = pygame.Rect(self.rect.x, self.rect.centery - 9, 18, 18)
        rrect(surf, PANEL3 if self.hover else PANEL2, b, 4)
        rrect(surf, ACCENT if self.value else BORDER, b, 4, 1)
        if self.value:
            pygame.draw.lines(surf, ACCENT, False, [(b.x + 4, b.y + 9), (b.x + 8, b.y + 13), (b.x + 14, b.y + 4)], 3)
        text(surf, self.label, (b.right + 8, self.rect.centery), 15, TEXT if self.enabled else FAINT, anchor="midleft")


class Slider(Widget):
    """Regler über eine Werteliste (values) oder einen Bereich (lo..hi, step)."""

    def __init__(self, rect, label, value, lo=0.0, hi=1.0, step=None, values=None, fmt="{}",
                 on_change=None, help="", log=False):
        super().__init__(rect)
        self.label, self.fmt, self.on_change, self.help = label, fmt, on_change, help
        self.values = values
        self.lo, self.hi, self.step, self.log = lo, hi, step, log
        self.value = value
        self.drag = False

    def _frac(self):
        if self.values:
            try:
                i = self.values.index(self.value)
            except ValueError:
                i = min(range(len(self.values)), key=lambda k: abs(self.values[k] - self.value))
            return i / max(1, len(self.values) - 1)
        if self.log:
            return (math.log(self.value) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (self.value - self.lo) / (self.hi - self.lo)

    def _set_frac(self, f):
        f = min(1.0, max(0.0, f))
        if self.values:
            v = self.values[round(f * (len(self.values) - 1))]
        else:
            if self.log:
                v = math.exp(math.log(self.lo) + f * (math.log(self.hi) - math.log(self.lo)))
            else:
                v = self.lo + f * (self.hi - self.lo)
            if self.step:
                v = round(v / self.step) * self.step
                if isinstance(self.step, int):
                    v = int(v)
            v = min(self.hi, max(self.lo, v))
        if v != self.value:
            self.value = v
            if self.on_change:
                self.on_change(v)

    def _track(self):
        return pygame.Rect(self.rect.x, self.rect.bottom - 12, self.rect.w, 6)

    def handle(self, e):
        tr = self._track()
        hit = self.rect.collidepoint(e.pos) if hasattr(e, "pos") else False
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and hit:
            self.drag = True
            self._set_frac((e.pos[0] - tr.x) / tr.w)
            return True
        if e.type == pygame.MOUSEMOTION and self.drag:
            self._set_frac((e.pos[0] - tr.x) / tr.w)
            return True
        if e.type == pygame.MOUSEBUTTONUP and e.button == 1 and self.drag:
            self.drag = False
            return True
        if e.type == pygame.MOUSEWHEEL and self.hover:
            n = (len(self.values) - 1) if self.values else (
                round((self.hi - self.lo) / self.step) if self.step else 50)
            self._set_frac(self._frac() + e.y / max(1, n))
            return True
        return False

    def draw(self, surf):
        col = TEXT if self.enabled else FAINT
        text(surf, self.label, (self.rect.x, self.rect.y), 15, col)
        v = self.fmt(self.value) if callable(self.fmt) else self.fmt.format(self.value)
        v = v.replace(".", ",")          # deutsches Dezimalkomma
        text(surf, v, (self.rect.right, self.rect.y), 15, ACCENT if self.enabled else FAINT, True, "topright")
        tr = self._track()
        rrect(surf, PANEL3, tr, 3)
        f = self._frac()
        fill = tr.copy()
        fill.w = int(tr.w * f)
        rrect(surf, ACCENT_D if self.enabled else BORDER, fill, 3)
        pygame.draw.circle(surf, ACCENT if (self.hover or self.drag) and self.enabled else TEXT,
                           (tr.x + int(tr.w * f), tr.centery), 8)


class Choice(Widget):
    """Auswahl mit Pfeilen: ‹ Wert ›"""

    def __init__(self, rect, label, options, value, on_change=None, help="", names=None):
        super().__init__(rect)
        self.label, self.options, self.value, self.on_change, self.help = label, options, value, on_change, help
        self.names = names or {}

    def _shift(self, d):
        i = self.options.index(self.value) if self.value in self.options else 0
        self.value = self.options[(i + d) % len(self.options)]
        if self.on_change:
            self.on_change(self.value)

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            self._shift(-1 if e.pos[0] < self.rect.x + self.rect.w * 0.55 and e.pos[0] < self._box().x + 30 else 1)
            return True
        if e.type == pygame.MOUSEWHEEL and self.hover:
            self._shift(-1 if e.y > 0 else 1)
            return True
        return False

    def _box(self):
        return pygame.Rect(self.rect.right - 190, self.rect.y, 190, self.rect.h)

    def draw(self, surf):
        text(surf, self.label, (self.rect.x, self.rect.centery), 15, TEXT if self.enabled else FAINT, anchor="midleft")
        b = self._box()
        rrect(surf, PANEL3 if self.hover else PANEL2, b, 7)
        rrect(surf, BORDER, b, 7, 1)
        text(surf, "‹", (b.x + 14, b.centery), 20, ACCENT, True, "center")
        text(surf, "›", (b.right - 14, b.centery), 20, ACCENT, True, "center")
        text(surf, self.names.get(self.value, str(self.value)), b.center, 15, TEXT, anchor="center")


class TextInput(Widget):
    def __init__(self, rect, value="", placeholder="", max_len=40, on_enter=None, help=""):
        super().__init__(rect)
        self.value, self.placeholder, self.max_len, self.on_enter, self.help = value, placeholder, max_len, on_enter, help
        self.active = False

    def blur(self):
        self.active = False

    def handle(self, e):
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self.active = self.rect.collidepoint(e.pos)
            return self.active
        if not self.active:
            return False
        if e.type == pygame.TEXTINPUT:
            if len(self.value) < self.max_len:
                self.value += e.text
            return True
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_BACKSPACE:
                self.value = self.value[:-1]
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.active = False
                if self.on_enter:
                    self.on_enter(self.value)
            elif e.key == pygame.K_ESCAPE:
                self.active = False
            return True
        return False

    def draw(self, surf):
        rrect(surf, PANEL2, self.rect, 7)
        rrect(surf, ACCENT if self.active else BORDER, self.rect, 7, 1 if not self.active else 2)
        s = self.value or self.placeholder
        col = TEXT if self.value else FAINT
        r = text(surf, s, (self.rect.x + 10, self.rect.centery), 16, col, anchor="midleft")
        if self.active and int(time.time() * 2) % 2 == 0:
            x = r.right + 2 if self.value else self.rect.x + 10
            pygame.draw.line(surf, ACCENT, (x, self.rect.y + 7), (x, self.rect.bottom - 7), 2)


class ListBox(Widget):
    """Liste mit Auswahl (einfach oder mehrfach), Scrollrad und Doppelklick."""

    def __init__(self, rect, items=None, multi=False, on_select=None, on_double=None, row_h=46, help=""):
        super().__init__(rect)
        self.items = items or []     # Liste von (key, titel, untertitel)
        self.multi, self.on_select, self.on_double, self.row_h, self.help = multi, on_select, on_double, row_h, help
        self.selected: set = set()
        self.scroll = 0
        self._last_click = (0, None)

    def set_items(self, items):
        self.items = items
        keys = {k for k, *_ in items}
        self.selected &= keys
        self.scroll = max(0, min(self.scroll, self._max_scroll()))

    def _max_scroll(self):
        return max(0, len(self.items) * self.row_h - self.rect.h)

    def selected_one(self):
        return next(iter(self.selected)) if self.selected else None

    def select(self, key, notify=True):
        if self.multi:
            self.selected ^= {key}
        else:
            self.selected = {key}
        if notify and self.on_select:
            self.on_select(key)

    def handle(self, e):
        if e.type == pygame.MOUSEWHEEL and self.hover:
            self.scroll = max(0, min(self._max_scroll(), self.scroll - e.y * 40))
            return True
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.rect.collidepoint(e.pos):
            i = (e.pos[1] - self.rect.y + self.scroll) // self.row_h
            if 0 <= i < len(self.items):
                key = self.items[i][0]
                now = time.time()
                if self._last_click[1] == key and now - self._last_click[0] < 0.4 and self.on_double:
                    self.on_double(key)
                else:
                    self.select(key)
                self._last_click = (now, key)
            return True
        return False

    def draw(self, surf):
        rrect(surf, PANEL, self.rect, 8)
        clip = surf.get_clip()
        surf.set_clip(self.rect.inflate(-2, -2))
        y = self.rect.y - self.scroll
        mp = pygame.mouse.get_pos()
        for it in self.items:
            key, title, sub = it[0], it[1], (it[2] if len(it) > 2 else "")
            r = pygame.Rect(self.rect.x + 4, y + 2, self.rect.w - 8, self.row_h - 4)
            if r.bottom >= self.rect.y and r.y <= self.rect.bottom:
                sel = key in self.selected
                if sel:
                    rrect(surf, (70, 56, 22), r, 6)
                    rrect(surf, ACCENT, r, 6, 1)
                elif r.collidepoint(mp) and self.rect.collidepoint(mp):
                    rrect(surf, PANEL3, r, 6)
                x = r.x + 10
                icon = it[3] if len(it) > 3 else None
                if icon is not None and r.w >= 330:      # in schmalen Listen ohne Vorschau
                    surf.blit(icon, icon.get_rect(midright=(r.right - 8, r.centery)))
                if self.multi:
                    b = pygame.Rect(x, r.centery - 8, 16, 16)
                    rrect(surf, PANEL2, b, 3)
                    rrect(surf, ACCENT if sel else BORDER, b, 3, 1)
                    if sel:
                        pygame.draw.rect(surf, ACCENT, b.inflate(-8, -8), border_radius=2)
                    x += 26
                if sub:
                    text(surf, title, (x, r.y + 5), 16, TEXT, sel)
                    text(surf, sub, (x, r.y + 25), 13, DIM)
                else:
                    text(surf, title, (x, r.centery), 16, TEXT, sel, "midleft")
            y += self.row_h
        surf.set_clip(clip)
        if self._max_scroll() > 0:
            h = self.rect.h * self.rect.h / (len(self.items) * self.row_h)
            yb = self.rect.y + (self.rect.h - h) * self.scroll / self._max_scroll()
            pygame.draw.rect(surf, BORDER, (self.rect.right - 5, yb, 3, h), border_radius=2)
        rrect(surf, BORDER, self.rect, 8, 1)


class Plot(Widget):
    """Kleines Liniendiagramm für Trainingskurven."""

    def __init__(self, rect, title, color=ACCENT, fmt="{:.1f}", smooth=0.9):
        super().__init__(rect)
        self.title, self.color, self.fmt, self.smooth = title, color, fmt, smooth
        self.xs: list[float] = []
        self.ys: list[float] = []

    def set_data(self, xs, ys):
        self.xs, self.ys = list(xs), list(ys)

    def draw(self, surf):
        rrect(surf, PANEL, self.rect, 8)
        rrect(surf, BORDER, self.rect, 8, 1)
        text(surf, self.title, (self.rect.x + 10, self.rect.y + 6), 14, DIM)
        pts = [(x, y) for x, y in zip(self.xs, self.ys) if y is not None and y == y]
        if len(pts) < 2:
            text(surf, "noch keine Daten", self.rect.center, 13, FAINT, anchor="center")
            return
        sm, s = [], None
        for _, y in pts:
            s = y if s is None else self.smooth * s + (1 - self.smooth) * y
            sm.append(s)
        text(surf, self.fmt.format(sm[-1]), (self.rect.right - 10, self.rect.y + 5), 15, self.color, True, "topright")
        area = pygame.Rect(self.rect.x + 8, self.rect.y + 26, self.rect.w - 16, self.rect.h - 34)
        x0, x1 = pts[0][0], pts[-1][0]
        ys = [y for _, y in pts]
        lo, hi = min(ys), max(ys)
        if hi - lo < 1e-9:
            hi, lo = hi + 1, lo - 1
        pad = (hi - lo) * 0.05
        lo, hi = lo - pad, hi + pad

        def P(x, y):
            return (area.x + (x - x0) / max(x1 - x0, 1e-9) * area.w,
                    area.bottom - (y - lo) / (hi - lo) * area.h)
        step = max(1, len(pts) // area.w)
        raw = [P(x, y) for (x, y) in pts[::step]]
        smp = [P(pts[i][0], sm[i]) for i in range(0, len(pts), step)]
        dimc = tuple(int(c * 0.35 + 30) for c in self.color)
        if len(raw) > 1:
            pygame.draw.lines(surf, dimc, False, raw, 1)
            pygame.draw.lines(surf, self.color, False, smp, 2)
        text(surf, self.fmt.format(hi - pad), (area.x + 2, area.y - 2), 11, FAINT)
        text(surf, self.fmt.format(lo + pad), (area.x + 2, area.bottom - 12), 11, FAINT)


class Toast:
    """Kurze Meldung unten in der Mitte."""

    def __init__(self):
        self.msg, self.t, self.color = "", 0.0, TEXT

    def show(self, msg, color=TEXT, seconds=3.0):
        self.msg, self.t, self.color = msg, seconds, color

    def update(self, dt):
        self.t = max(0.0, self.t - dt)

    def draw(self, surf):
        if self.t <= 0 or not self.msg:
            return
        w, h = surf.get_size()
        lines = wrap(self.msg, min(900, w - 80), 16)
        bw = max(text_w(l, 16) for l in lines) + 40
        bh = 22 * len(lines) + 20
        r = pygame.Rect(0, 0, bw, bh)
        r.midbottom = (w // 2, h - 30)
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        a = int(235 * min(1.0, self.t * 3))
        rrect(s, (20, 22, 30, a), s.get_rect(), 10)
        rrect(s, (*self.color, a), s.get_rect(), 10, 2)
        surf.blit(s, r)
        for i, l in enumerate(lines):
            text(surf, l, (r.centerx, r.y + 10 + 22 * i), 16, self.color, anchor="midtop")


class Dialog:
    """Modaler Dialog: Meldung, Bestätigung oder Texteingabe."""

    def __init__(self, title, message="", buttons=(("OK", None),), input_value=None, placeholder=""):
        self.title, self.message = title, message
        self.group = Group()
        self.result = None
        self.closed = False
        self.input = None
        self._buttons = buttons
        self._input_value, self._placeholder = input_value, placeholder
        self._layout_for = None

    def _layout(self, size):
        if self._layout_for == size:
            return
        self._layout_for = size
        w, h = size
        lines = wrap(self.message, 460, 15) if self.message else []
        bh = 120 + 22 * len(lines) + (56 if self._input_value is not None else 0)
        self.box = pygame.Rect(0, 0, 520, bh)
        self.box.center = (w // 2, h // 2)
        self.lines = lines
        old_val = self.input.value if self.input else self._input_value
        self.group.clear()
        y = self.box.y + 58 + 22 * len(lines)
        if self._input_value is not None:
            self.input = self.group.add(TextInput((self.box.x + 30, y, 460, 38), old_val or "",
                                                  self._placeholder, on_enter=lambda v: self._close(0)))
            self.input.active = True
            self.group.focus = self.input
        n = len(self._buttons)
        bw = 140
        x = self.box.right - 30 - n * bw - (n - 1) * 10
        for i, (lab, _) in enumerate(self._buttons):
            self.group.add(Button((x + i * (bw + 10), self.box.bottom - 54, bw, 36), lab,
                                  lambda i=i: self._close(i), primary=(i == 0)))

    def _close(self, i):
        cb = self._buttons[i][1]
        self.closed = True
        if cb:
            if self.input is not None:
                cb(self.input.value.strip())
            else:
                cb()

    def handle(self, e):
        if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
            self.closed = True
            return True
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.input is None:
            self._close(0)
            return True
        self.group.handle(e)
        return True

    def draw(self, surf):
        self._layout(surf.get_size())
        shade = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        shade.fill((0, 0, 0, 150))
        surf.blit(shade, (0, 0))
        rrect(surf, PANEL, self.box, 12)
        rrect(surf, ACCENT, self.box, 12, 2)
        text(surf, self.title, (self.box.x + 30, self.box.y + 20), 20, TEXT, True)
        for i, l in enumerate(self.lines):
            text(surf, l, (self.box.x + 30, self.box.y + 56 + 22 * i), 15, DIM)
        self.group.draw(surf)


def panel(surf, rect, title=None):
    rrect(surf, PANEL, rect, 10)
    rrect(surf, BORDER, rect, 10, 1)
    if title:
        text(surf, title, (rect.x + 16, rect.y + 12), 17, ACCENT, True)


def help_bar(surf, s):
    """Hilfetext am unteren Rand (zeigt die Erklärung zum Element unter der Maus)."""
    w, h = surf.get_size()
    r = pygame.Rect(0, h - 34, w, 34)
    pygame.draw.rect(surf, (12, 13, 18), r)
    pygame.draw.line(surf, BORDER, r.topleft, r.topright)
    if s:
        text(surf, s, (16, r.centery), 14, DIM, anchor="midleft")
