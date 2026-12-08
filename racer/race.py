"""
Rennen gegen die KI (ohne Oberfläche): Startaufstellung, Countdown, Runden, Positionen, Zieleinlauf.
Physik läuft fest mit 60 Hz, die KI entscheidet wie im Training alle 3 Physikschritte.
"""
from __future__ import annotations

import math
import random

import torch

from .config import ACTION_REPEAT, PHYS_DT
from .sim import RaceSim
from .track import Track


class RaceSession:
    def __init__(self, track: Track, net, n_ai: int, player: bool = True, laps: int = 3,
                 strength: float = 1.0, start: str = "last", countdown: float = 3.0, names=None):
        self.track = track
        self.net = net
        self.has_player = player
        self.G = n_ai + (1 if player else 0)
        if self.G < 1:
            raise ValueError("Mindestens ein Auto nötig.")
        self.sim = RaceSim([track], 1, self.G, "cpu", mode="race", collisions=True, seed=random.randrange(1 << 30))
        self.laps = max(1, int(laps))
        self.L = float(track.length)
        if player:
            self.player = {"last": self.G - 1, "first": 0}.get(start, random.randrange(self.G))
            self.sim.ai_mask[self.player] = False
        else:
            self.player = -1
        # KI-Stärke = Motorleistung (das Fahrverhalten bleibt das gelernte)
        self.strength = strength
        self.sim.power[:] = 1.0
        for i in range(self.G):
            if i != self.player:
                self.sim.power[i] = 0.70 + 0.30 * max(0.0, min(1.0, (strength - 0.5) / 0.5))
        self.names = names or self._make_names()
        self.countdown = countdown
        self.state = "countdown" if countdown > 0 else "race"
        self.race_t = 0.0
        self.acc = 0.0
        self.k = 0
        self.ai_act = torch.zeros(self.G, 2)
        self.player_act = torch.zeros(2)
        self.finish = [None] * self.G         # Zielzeit
        self.finish_order: list[int] = []
        self.best = [None] * self.G
        self.last = [None] * self.G
        self.lap_count = [0] * self.G
        self.marks: list[float] = []          # Zeit, zu der zuerst jemand Meter 10*i erreicht hat
        self.events: list[tuple[float, str]] = []
        self.hits = [0.0] * self.G
        self.walls = [0.0] * self.G
        self.wall_n = [0] * self.G
        self.hit_n = [0] * self.G

    def _make_names(self):
        names, k = [], 1
        for i in range(self.G):
            if i == self.player:
                names.append("Du")
            else:
                names.append(f"KI {k}")
                k += 1
        return names

    # ------------------------------------------------------------------
    def set_player_action(self, steer: float, throttle: float):
        self.player_act[0] = max(-1.0, min(1.0, steer))
        self.player_act[1] = max(-1.0, min(1.0, throttle))

    def reset_player(self):
        if self.player >= 0:
            m = torch.zeros(self.G, dtype=torch.bool)
            m[self.player] = True
            self.sim.respawn(m)

    def update(self, dt: float, max_steps: int = 12):
        if self.state == "countdown":
            self.countdown -= dt
            if self.countdown <= 0:
                self.state = "race"
            return
        self.acc += dt
        n = 0
        while self.acc >= PHYS_DT and n < max_steps:
            self.acc -= PHYS_DT
            self._phys_step()
            n += 1
        if n == max_steps:
            self.acc = 0.0

    @torch.no_grad()
    def _phys_step(self):
        sim = self.sim
        if self.k % ACTION_REPEAT == 0 and self.net is not None:
            obs = sim.observe()
            self.ai_act = self.net.act(obs, deterministic=True)
        self.k += 1
        act = self.ai_act.clone()
        if self.player >= 0:
            act[self.player] = self.player_act
        _, _, _, _, _, info = sim.step(act, substeps=1, compute_obs=False)
        self.race_t += PHYS_DT
        hits, walls = info["hits"].tolist(), info["wall"].tolist()
        for i in range(self.G):
            self.hits[i] += hits[i]
            self.walls[i] += walls[i]
            self.hit_n[i] += hits[i] > 1.0
            self.wall_n[i] += walls[i] > 1.0
        ld = info["lap_done"]
        if ld.any():
            for i in ld.nonzero().flatten().tolist():
                t = float(info["lap_time"][i])
                self.last[i] = t
                if self.best[i] is None or t < self.best[i]:
                    self.best[i] = t
        dist = sim.dist.tolist()
        for i in range(self.G):
            if self.finish[i] is None and dist[i] >= self.laps * self.L:
                self.finish[i] = self.race_t
                self.finish_order.append(i)
                self.events.append((self.race_t, f"{self.names[i]} im Ziel als P{len(self.finish_order)}"))
        dmax = max(dist)
        while dmax >= 10.0 * len(self.marks):
            self.marks.append(self.race_t)
        if self.state == "race":
            if self.player >= 0 and self.finish[self.player] is not None:
                self.state = "finished"
            elif self.player < 0 and all(f is not None for f in self.finish):
                self.state = "finished"

    # ------------------------------------------------------------------ Abfragen
    def order(self) -> list[int]:
        """Reihenfolge der Autos (Platz 1 zuerst)."""
        dist = self.sim.dist.tolist()
        rest = [i for i in range(self.G) if self.finish[i] is None]
        rest.sort(key=lambda i: -dist[i])
        return self.finish_order + rest

    def position(self, i) -> int:
        return self.order().index(i) + 1

    def lap_of(self, i) -> int:
        d = float(self.sim.dist[i])
        return max(1, min(self.laps, int(math.floor(d / self.L)) + 1))

    def current_lap_time(self, i) -> float | None:
        if not bool(self.sim.lap_valid[i]):
            return None
        return float(self.sim.lap_t[i])

    def gap(self, i) -> float | None:
        """Rückstand auf den Führenden in Sekunden."""
        if self.finish[i] is not None and self.finish_order:
            return self.finish[i] - self.finish[self.finish_order[0]]
        d = float(self.sim.dist[i])
        k = int(d // 10)
        if k < 0 or k >= len(self.marks):
            return None
        return max(0.0, self.race_t - self.marks[k])

    def wrong_way(self, i) -> bool:
        return float(self.sim.wrong_t[i]) > 0.6

    def slip(self):
        s = self.sim
        c, sn = torch.cos(s.h), torch.sin(s.h)
        return (-s.vx * sn + s.vy * c).abs()

    def speed_kmh(self, i) -> float:
        return float(self.sim.speed()[i]) * 3.6
