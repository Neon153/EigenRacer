"""
Trainingsschleife (PPO) als Generator, damit die Oberfläche flüssig bleibt:

    tr = Trainer("Max")
    for event in tr.run():      # liefert regelmäßig die Kontrolle zurück
        ...zeichnen...          # event ist None oder ein Statistik-Dict nach jedem Lernschritt

tr.live = True   -> nach jeder Entscheidung zurückgeben (zum Zuschauen in Echtzeit)
tr.live = False  -> Turbo: rechnet ~0,1 s am Stück, dann kurz zurück an die Oberfläche
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict

import numpy as np
import torch

from . import models as M
from .config import CTRL_DT, device_name
from .ppo import Rollout, RewardScaler, compute_gae, ppo_update
from .sim import RaceSim
from .track import find_track


class Trainer:
    def __init__(self, model_name: str, train: M.TrainParams | None = None, log=print):
        self.log = log
        self.cfg = M.load_config(model_name)
        if train is not None:
            self.cfg["train"] = asdict(train)
        self.tp = M.TrainParams.from_dict(self.cfg["train"])
        tp = self.tp
        self.device = torch.device(device_name(tp.device))
        tracks, missing = [], []
        for n in tp.tracks:
            t = find_track(n)
            (tracks if t else missing).append(t or n)
        if missing:
            log(f"Strecke(n) nicht gefunden, übersprungen: {', '.join(missing)}")
        if not tracks:
            raise ValueError("Keine Trainingsstrecke ausgewählt.")
        self.tracks = tracks
        G = max(1, int(tp.group_size))
        E = max(1, math.ceil(int(tp.n_cars) / G))
        if E < len(tracks):
            log(f"Hinweis: nur {E} Gruppen für {len(tracks)} Strecken – mehr Fahrzeuge oder kleinere Gruppen wählen.")
        self.max_steps = max(50, int(tp.episode_s / CTRL_DT))
        self.sim = RaceSim(tracks, E, G, self.device, mode="train", reward=tp.reward_params(),
                           max_steps=self.max_steps, seed=int(time.time()) % 100000)
        # Episoden versetzt starten, damit nicht alle Gruppen gleichzeitig neu beginnen
        self.sim.ep_steps = np.random.randint(0, self.max_steps, E)
        self.N = self.sim.N

        self.net = M.build_net(self.cfg).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=tp.lr, eps=1e-5)
        self.rscale = RewardScaler(self.N, tp.gamma, self.device)
        ck = M.load_checkpoint(self.cfg["name"], self.device)
        if ck:
            self.net.load_state_dict(ck["model"])
            if "opt" in ck:
                try:
                    self.opt.load_state_dict(ck["opt"])
                except Exception:
                    log("Optimierer-Zustand passt nicht, starte ihn neu.")
            for g in self.opt.param_groups:
                g["lr"] = tp.lr
            if "rscale" in ck:
                self.rscale.load_state_dict(ck["rscale"])
        self.ro = Rollout(tp.rollout, self.N, self.sim.obs_dim, 2, self.device)

        self.live = False
        self.live_steps_per_yield = 1
        self.stop_requested = False
        self.paused = False
        self.autosave_s = 300.0
        self.history_buf: list[dict] = []
        self.last_stats: dict = {}
        self.best = dict(self.cfg.get("best_laps", {}))
        self.track_names = [t.name for t in tracks]
        self._t_start = time.time()
        self._session_steps = 0
        p = self.cfg["progress"]
        self.total_steps = int(p.get("steps", 0))
        self.updates = int(p.get("updates", 0))
        self.km = float(p.get("km", 0.0))
        self.seconds = float(p.get("seconds", 0.0))
        self.recent_laps: list[tuple[str, float]] = []
        self.env_steps = 0          # Entscheidungen seit Start dieser Sitzung (pro Auto gezählt einmal)
        self.state = "sammeln"      # oder "lernen"

    # ------------------------------------------------------------------
    def info_text(self) -> str:
        n = self.net.n_params()
        return (f"{self.N} Fahrzeuge in {self.sim.E} Gruppen à {self.sim.G}, {len(self.tracks)} Strecke(n), "
                f"Gerät {self.device.type.upper()}, Netz {n/1e3:.0f} k Parameter")

    def request_stop(self):
        self.stop_requested = True

    def save(self):
        p = self.cfg["progress"]
        p["steps"], p["updates"] = self.total_steps, self.updates
        p["km"] = round(self.km, 2)
        p["seconds"] = round(self.seconds, 1)
        self.cfg["best_laps"] = self.best
        self.cfg["train"] = asdict(self.tp)
        M.save_checkpoint(self.cfg, self.net, self.opt, {"rscale": self.rscale.state_dict()})
        M.append_history(self.cfg["name"], self.history_buf)
        self.history_buf = []

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _policy(self, obs):
        on = self.net.norm(obs)
        d = self.net.dist(on)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.net.value(on)

    def run(self):
        tp, sim, ro, net = self.tp, self.sim, self.ro, self.net
        obs = sim.observe()
        last_save = time.time()
        t_yield = time.time()
        acc = self._new_acc()
        while not self.stop_requested:
            t_roll = time.time()
            for t in range(tp.rollout):
                while self.paused and not self.stop_requested:
                    yield None
                net.norm.update(obs)
                act, logp, val = self._policy(obs)
                nobs, r, term, trunc, fobs, info = sim.step(act)
                self._accumulate(acc, r, info)
                rs = self.rscale(r, term | trunc)
                if fobs is not None and trunc.any():
                    fv = net.value(net.norm(fobs))
                    rs = rs + tp.gamma * fv * trunc.float()
                ro.obs[t], ro.act[t], ro.logp[t], ro.val[t] = obs, act, logp, val
                ro.rew[t], ro.done[t] = rs, (term | trunc).float()
                obs = nobs
                self.env_steps += 1
                if self.live:
                    if (t + 1) % max(1, self.live_steps_per_yield) == 0:
                        yield None
                elif time.time() - t_yield > 0.08:
                    t_yield = time.time()
                    yield None
                if self.stop_requested:
                    break
            if self.stop_requested:
                break
            t_upd = time.time()
            self.state = "lernen"
            with torch.no_grad():
                last_val = net.value(net.norm(obs))
            adv, ret = compute_gae(ro, last_val, tp.gamma, tp.lam)
            upd = ppo_update(net, self.opt, ro, adv, ret, epochs=tp.epochs, minibatches=tp.minibatches,
                             clip=tp.clip, vf_coef=tp.vf_coef, ent_coef=tp.ent_coef, max_grad=tp.max_grad,
                             target_kl=tp.target_kl)
            while True:          # Lernschritt in Häppchen, damit die Oberfläche nicht einfriert
                try:
                    next(upd)
                except StopIteration as e:
                    st = e.value
                    break
                if time.time() - t_yield > 0.05:
                    t_yield = time.time()
                    yield None
            now = time.time()
            steps = tp.rollout * self.N
            self.total_steps += steps
            self._session_steps += steps
            self.updates += 1
            self.seconds += steps * CTRL_DT
            row = self._finish_acc(acc, st, steps, now - t_roll, now - t_upd)
            self.history_buf.append(row)
            self.last_stats = row
            acc = self._new_acc()
            self.state = "sammeln"
            if now - last_save > self.autosave_s:
                self.save()
                last_save = now
            t_yield = time.time()
            yield row
        self.save()

    # ------------------------------------------------------------------ Statistik
    def _new_acc(self):
        z = lambda: torch.zeros((), device=self.device)  # noqa: E731
        return {"rew": z(), "n": 0, "crash": z(), "stuck": z(), "speed": z(), "hits": z(),
                "lap_done": [], "lap_time": []}

    def _accumulate(self, acc, r, info):
        """Nur Tensor-Operationen – ausgewertet wird einmal pro Lernschritt (spart GPU-Wartezeit)."""
        acc["rew"] += r.sum()
        acc["n"] += r.numel()
        acc["crash"] += info["crash"].sum()
        acc["stuck"] += info["stuck"].sum()
        acc["speed"] += info["speed"].sum()
        acc["hits"] += (info["hits"] > 0.5).sum()
        acc["lap_done"].append(info["lap_done"])
        acc["lap_time"].append(info["lap_time"])

    def _finish_acc(self, acc, st, steps, dt_total, dt_upd):
        for k in ("rew", "crash", "stuck", "speed", "hits"):
            acc[k] = float(acc[k])
        acc["dist"] = acc["speed"] * CTRL_DT
        acc["laps"] = 0
        if acc["lap_done"]:
            ld = torch.stack(acc["lap_done"])
            lt = torch.stack(acc["lap_time"])
            idx = ld.nonzero()
            if len(idx):
                times = lt[ld].tolist()
                tids = self.sim.tid[idx[:, 1]].tolist()
                for lt_, ti in zip(times, tids):
                    name = self.track_names[ti]
                    acc["laps"] += 1
                    self.recent_laps.append((name, lt_))
                    if name not in self.best or lt_ < self.best[name]:
                        self.best[name] = round(lt_, 2)
                self.recent_laps = self.recent_laps[-50:]
        km = acc["dist"] / 1000.0
        self.km += km
        n = max(acc["n"], 1)
        return {
            "t": round(time.time(), 1),
            "steps": self.total_steps,
            "upd": self.updates,
            "sps": round(steps / max(dt_total, 1e-6)),
            "upd_s": round(dt_upd, 3),
            "reward": round(acc["rew"] / n, 4),
            "speed_kmh": round(acc["speed"] / n * 3.6, 1),
            "crash_per_km": round(acc["crash"] / max(km, 1e-3), 3),
            "m_per_crash": round(acc["dist"] / max(acc["crash"], 1), 1),
            "stuck": int(acc["stuck"]),
            "laps": acc["laps"],
            "hits_per_km": round(acc["hits"] / max(km, 1e-3), 2),
            "best": dict(self.best),
            **{k: round(v, 5) for k, v in st.items()},
        }
