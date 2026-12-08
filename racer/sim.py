"""
Vektorisierte Rennsimulation in PyTorch: viele Autos gleichzeitig, auf GPU oder CPU.

Aufbau:
  * E Gruppen ("Rennen") mit je G Autos -> N = E*G Autos. Autos einer Gruppe fahren auf derselben
    Strecke und können sich berühren; Gruppen sind voneinander unabhängig.
  * Fahrphysik: Einspurmodell mit Lenkverzögerung, Motor/Bremse, Grip-Grenze (Reibkreis),
    Rutschen bei zu viel Querbeschleunigung.
  * Sensoren: 15 Abstandsstrahlen (Sphere Tracing im Abstandsfeld der Strecke), die drei nächsten
    Gegner, eigener Fahrzustand, Streckenverlauf voraus.
  * Training: Wandkontakt = Unfall (Strafe, Neustart an derselben Stelle).
    Rennen: Wandkontakt = Abprallen mit Geschwindigkeitsverlust.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .config import (ACTION_REPEAT, CAR, LOOKAHEAD, N_OPPONENTS, OPP_RANGE, PHYS_DT,
                     RAY_ANGLES_DEG, RAY_RANGE, RAY_STEPS, RewardParams, obs_dim)
from .track import Track


class TrackSet:
    """Alle Strecken als gepolsterte Tensoren auf dem Rechengerät."""

    def __init__(self, tracks: list[Track], device):
        self.tracks = tracks
        self.device = device
        grids = [t.grid() for t in tracks]
        T = len(tracks)
        Hm = max(g.sdf.shape[0] for g in grids)
        Wm = max(g.sdf.shape[1] for g in grids)
        sdf = torch.full((T, Hm, Wm), -10.0)
        sf = torch.full((T, Hm, Wm), -1.0)
        for i, g in enumerate(grids):
            h, w = g.sdf.shape
            sdf[i, :h, :w] = torch.from_numpy(g.sdf)
            sf[i, :h, :w] = torch.from_numpy(g.sfield)
        self.sdf = sdf.to(device).reshape(-1)
        self.sfield = sf.to(device).reshape(-1)
        self.Hm, self.Wm = Hm, Wm
        self.cell = grids[0].cell
        self.origin = torch.tensor([[float(g.origin[0]), float(g.origin[1])] for g in grids], dtype=torch.float32, device=device)
        self.size = torch.tensor([list(g.sdf.shape) for g in grids], dtype=torch.long, device=device)  # (H, W)
        Mm = max(len(t.center) for t in tracks)
        center = torch.zeros(T, Mm, 2)
        tangent = torch.zeros(T, Mm, 2)
        normal = torch.zeros(T, Mm, 2)
        hw = torch.ones(T, Mm)
        for i, t in enumerate(tracks):
            m = len(t.center)
            center[i, :m] = torch.from_numpy(t.center).float()
            tangent[i, :m] = torch.from_numpy(t.tangent).float()
            normal[i, :m] = torch.from_numpy(t.normal).float()
            hw[i, :m] = torch.from_numpy(t.hw).float()
        self.center = center.to(device)
        self.tangent = tangent.to(device)
        self.normal = normal.to(device)
        self.hw = hw.to(device)
        self.Mm = Mm
        self.M = torch.tensor([len(t.center) for t in tracks], dtype=torch.long, device=device)
        self.length = torch.tensor([t.length for t in tracks], dtype=torch.float32, device=device)
        self.ds = self.length / self.M.float()

    def _flat(self, tid, x, y):
        # Außerhalb des Rasters wird auf den Rand geklemmt; der Rand liegt immer neben der
        # Fahrbahn (Rand-Puffer beim Backen bzw. Polsterung) und gilt daher als Wand.
        o = self.origin[tid]
        ix = ((x - o[..., 0]) * (1.0 / self.cell)).floor().clamp(0, self.Wm - 1).long()
        iy = ((y - o[..., 1]) * (1.0 / self.cell)).floor().clamp(0, self.Hm - 1).long()
        return tid * (self.Hm * self.Wm) + iy * self.Wm + ix

    def sdf_at(self, tid, x, y):
        return self.sdf[self._flat(tid, x, y)]

    def s_at(self, tid, x, y):
        return self.sfield[self._flat(tid, x, y)]

    def raycast(self, tid, ox, oy, dx, dy, max_range, steps):
        """Sphere Tracing: Länge bis zur Wand für viele Strahlen gleichzeitig (alles in Rasterzellen)."""
        inv = 1.0 / self.cell
        o = self.origin[tid]
        gx = (ox - o[..., 0]) * inv
        gy = (oy - o[..., 1]) * inv
        dxg, dyg = dx, dy
        base = tid * (self.Hm * self.Wm)
        t = torch.zeros_like(gx)
        rmax = max_range * inv
        Wm1, Hm1 = self.Wm - 1, self.Hm - 1
        for _ in range(steps):
            ix = torch.addcmul(gx, dxg, t).clamp_(0, Wm1).long()
            iy = torch.addcmul(gy, dyg, t).clamp_(0, Hm1).long()
            d = self.sdf[base + iy * self.Wm + ix]
            # Schrittweite = Abstand zur Wand (in Zellen); an der Wand bleibt der Strahl stehen
            t = torch.where(d < 0.3, t, (t + (d * inv).clamp_(min=1.0)).clamp_(max=rmax))
        return t * self.cell

    def sdf_grad(self, tid, x, y):
        e = self.cell
        gx = self.sdf_at(tid, x + e, y) - self.sdf_at(tid, x - e, y)
        gy = self.sdf_at(tid, x, y + e) - self.sdf_at(tid, x, y - e)
        n = torch.sqrt(gx * gx + gy * gy).clamp_min(1e-6)
        return gx / n, gy / n

    def index(self, tid, s):
        """Index des Mittellinienpunkts bei Streckenposition s (mit Umlauf)."""
        i = torch.floor(s / self.ds[tid]).long()
        return torch.remainder(i, self.M[tid])

    def table(self, tab, tid, idx):
        return tab[tid, idx]


class RaceSim:
    """
    mode="train": Wandkontakt = Unfall (terminiert), feste Episodenlänge, zufällige Startorte.
    mode="race":  Wandkontakt = Abprallen; Startaufstellung hinter der Ziellinie.
    """

    def __init__(self, tracks: list[Track], n_groups: int, group_size: int, device="cpu",
                 mode: str = "train", reward: RewardParams | None = None, max_steps: int = 1800,
                 collisions: bool = True, seed: int = 0):
        self.device = torch.device(device)
        self.ts = TrackSet(tracks, self.device)
        self.E, self.G = n_groups, group_size
        self.N = self.E * self.G
        self.mode = mode
        self.rw = reward or RewardParams()
        self.max_steps = max_steps
        self.collisions = collisions and group_size > 1
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        dev = self.device
        N = self.N
        z = lambda: torch.zeros(N, device=dev)  # noqa: E731
        self.group_tid = (torch.arange(self.E, device=dev) % len(tracks)).long()
        self.tid = self.group_tid.repeat_interleave(self.G)
        self.x, self.y, self.h = z(), z(), z()
        self.vx, self.vy, self.omega = z(), z(), z()
        self.steer, self.thr = z(), z()
        self.s, self.dist = z(), z()
        self.lap_t = z()
        self.lap_valid = torch.zeros(N, dtype=torch.bool, device=dev)
        self.laps = torch.zeros(N, dtype=torch.long, device=dev)
        self.stuck_t, self.wrong_t = z(), z()
        self.hit_acc = z()          # Aufprallstärke Auto-Auto in diesem Schritt (m/s)
        self.wall_acc = z()         # Aufprallstärke Wand (nur Rennen; im Training = Unfall)
        self.crash_flag = torch.zeros(N, dtype=torch.bool, device=dev)
        self.ep_steps = np.zeros(self.E, dtype=np.int64)          # auf der CPU: keine GPU-Synchronisation
        self.rank = torch.zeros(N, dtype=torch.long, device=dev)
        self.ai_mask = torch.ones(N, dtype=torch.bool, device=dev)   # im Rennen: Spieler = False
        self.power = torch.ones(N, device=dev)                         # Motorleistung je Auto (KI-Stärke)
        self.ray_ang = torch.tensor([math.radians(a) for a in RAY_ANGLES_DEG], device=dev)
        self.look = torch.tensor(LOOKAHEAD, dtype=torch.float32, device=dev)
        self.obs_dim = obs_dim()
        self.reset_groups(torch.ones(self.E, dtype=torch.bool, device=dev))

    # ------------------------------------------------------------------ Hilfen
    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.device)

    def speed(self):
        return torch.sqrt(self.vx ** 2 + self.vy ** 2)

    def _place(self, mask, s, lateral, speed):
        """
        Setzt die markierten Autos auf Streckenposition s (Tensor der Länge N) mit seitlichem Versatz
        (Anteil der Halbbreite) und Tempo. Ohne boolesches Indizieren -> keine GPU-Synchronisation.
        """
        tid = self.tid
        idx = self.ts.index(tid, s)
        c = self.ts.center[tid, idx]
        n = self.ts.normal[tid, idx]
        t = self.ts.tangent[tid, idx]
        hw = self.ts.hw[tid, idx]
        p = c + n * (lateral * hw).unsqueeze(1)
        w = lambda new, old: torch.where(mask, new, old)  # noqa: E731
        zero = torch.zeros_like(self.x)
        self.x, self.y = w(p[:, 0], self.x), w(p[:, 1], self.y)
        self.h = w(torch.atan2(t[:, 1], t[:, 0]), self.h)
        self.vx, self.vy = w(t[:, 0] * speed, self.vx), w(t[:, 1] * speed, self.vy)
        self.omega = w(zero, self.omega)
        self.steer = w(zero, self.steer)
        self.thr = w(zero, self.thr)
        self.s = w(torch.remainder(s, self.ts.length[tid]), self.s)
        self.stuck_t = w(zero, self.stuck_t)
        self.wrong_t = w(zero, self.wrong_t)
        self.lap_valid = self.lap_valid & ~mask
        self.lap_t = w(zero, self.lap_t)

    def reset_groups(self, gmask):
        """Neue Episode für die markierten Gruppen (gmask: bool je Gruppe, CPU oder Gerät)."""
        gmask = torch.as_tensor(gmask, dtype=torch.bool).to(self.device)
        cmask = gmask.repeat_interleave(self.G)
        L = self.ts.length[self.group_tid]
        if self.mode == "train":
            s0 = self._rand(self.E) * L
        else:
            s0 = torch.full_like(L, -6.0)
        slot = torch.arange(self.G, device=self.device).repeat(self.E)
        s0c = s0.repeat_interleave(self.G)
        row = torch.div(slot, 2, rounding_mode="floor").float()
        col = (slot % 2).float()
        s = s0c - row * 9.0 - col * 4.5
        lateral = torch.where(col == 0, torch.full_like(s, 0.38), torch.full_like(s, -0.38))
        if self.G == 1:
            lateral = (self._rand(self.N) - 0.5) * 0.8
        speed = self._rand(self.N) * 12.0 if self.mode == "train" else torch.zeros_like(s)
        self._place(cmask, s, lateral, speed)
        # Training: Abstand zum Gruppenstart; Rennen: Abstand zur Ziellinie (Startplätze negativ)
        self.dist = torch.where(cmask, (s - s0c) if self.mode == "train" else s, self.dist)
        self.laps = torch.where(cmask, torch.zeros_like(self.laps), self.laps)
        self.crash_flag = self.crash_flag & ~cmask
        gm = gmask.cpu().numpy()
        self.ep_steps[gm] = 0
        self._update_rank()

    def respawn(self, mask):
        """Nach Unfall/Feststecken: zurück auf die Mittellinie an derselben Stelle, Stillstand."""
        zero = torch.zeros_like(self.x)
        self._place(mask, self.s, zero, zero)

    def _update_rank(self):
        if self.G == 1:
            self.rank.zero_()
            return
        d = self.dist.view(self.E, self.G)
        order = torch.argsort(-d, dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(self.G, device=self.device).expand(self.E, self.G))
        self.rank = rank.reshape(-1)

    # ------------------------------------------------------------------ Physik
    def _circles(self):
        c, s = torch.cos(self.h), torch.sin(self.h)
        o = CAR.circle_off
        fx, fy = self.x + c * o, self.y + s * o
        rx, ry = self.x - c * o, self.y - s * o
        return torch.stack([torch.stack([fx, fy], -1), torch.stack([rx, ry], -1)], 1)  # (N, 2, 2)

    def _substep(self, act):
        dt = PHYS_DT
        p = CAR
        st_cmd, thr = act[:, 0], act[:, 1]
        self.steer = self.steer + (st_cmd - self.steer).clamp(-p.steer_rate * dt, p.steer_rate * dt)
        self.thr = thr
        c, s = torch.cos(self.h), torch.sin(self.h)
        vf = self.vx * c + self.vy * s
        vr = -self.vx * s + self.vy * c
        # Längsdynamik
        vmax = p.v_max * self.power
        drive = thr * p.engine_acc * self.power * (1.0 - (torch.minimum(vf.clamp(min=0), vmax) / vmax) ** 2)
        braking = (thr < 0) & (vf > 0.5)
        reverse = (thr < 0) & (vf <= 0.5)
        a = torch.where(thr > 0, drive, torch.zeros_like(vf))
        a = torch.where(braking, thr * p.brake_acc, a)
        a = torch.where(reverse, thr * p.reverse_acc, a)
        a = a - p.rolling * vf
        vf_new = vf + a * dt
        vf_new = torch.where(braking & (vf_new < 0), torch.zeros_like(vf_new), vf_new)
        vf_new = vf_new.clamp(min=-p.reverse_max)
        # Lenkung (Einspurmodell), Gierrate durch Grip begrenzt
        delta = self.steer * p.max_steer / (1.0 + vf_new.abs() / p.steer_speed_ref)
        omega = vf_new / p.wheelbase * torch.tan(delta)
        omax = 1.15 * p.grip / vf_new.abs().clamp_min(3.0)
        omega = torch.maximum(torch.minimum(omega, omax), -omax)
        self.omega = omega
        h_new = self.h + omega * dt
        # Geschwindigkeit bleibt im Weltsystem, Fahrzeug dreht sich -> Querschlupf
        vwx = vf_new * c - vr * s
        vwy = vf_new * s + vr * c
        c2, s2 = torch.cos(h_new), torch.sin(h_new)
        vf2 = vwx * c2 + vwy * s2
        vr2 = -vwx * s2 + vwy * c2
        lat_grip = p.grip * (1.0 - 0.45 * (a.abs() / p.brake_acc).clamp(max=1.0) ** 2)
        red = torch.minimum(vr2.abs(), lat_grip * dt)
        vr2 = vr2 - torch.sign(vr2) * red
        vf2 = vf2 - torch.sign(vf2) * p.scrub * vr2.abs() * dt
        self.vx = vf2 * c2 - vr2 * s2
        self.vy = vf2 * s2 + vr2 * c2
        self.h = torch.remainder(h_new + math.pi, 2 * math.pi) - math.pi
        self.x = self.x + self.vx * dt
        self.y = self.y + self.vy * dt
        self._walls()
        if self.collisions:
            self._car_collisions()

    def _walls(self):
        p = CAR
        circ = self._circles()                                   # (N, 2, 2)
        tid2 = self.tid.unsqueeze(1).expand(-1, 2)
        d = self.ts.sdf_at(tid2, circ[..., 0], circ[..., 1])      # (N, 2)
        pen = p.circle_r - d
        contact = pen > 0
        if self.mode == "train":
            self.crash_flag |= contact.any(1)
            return
        if not contact.any():
            return
        nx, ny = self.ts.sdf_grad(tid2, circ[..., 0], circ[..., 1])
        w = contact.float()
        pen = pen.clamp(min=0, max=3.0) * w
        px = (nx * pen).sum(1) / w.sum(1).clamp_min(1)
        py = (ny * pen).sum(1) / w.sum(1).clamp_min(1)
        any_c = contact.any(1)
        self.x = torch.where(any_c, self.x + px, self.x)
        self.y = torch.where(any_c, self.y + py, self.y)
        mnx = (nx * w).sum(1)
        mny = (ny * w).sum(1)
        mn = torch.sqrt(mnx ** 2 + mny ** 2).clamp_min(1e-6)
        mnx, mny = mnx / mn, mny / mn
        vn = self.vx * mnx + self.vy * mny
        hit = any_c & (vn < 0)
        vtx, vty = self.vx - vn * mnx, self.vy - vn * mny
        nvx = vtx * p.wall_friction - p.restitution_wall * vn * mnx
        nvy = vty * p.wall_friction - p.restitution_wall * vn * mny
        self.vx = torch.where(hit, nvx, self.vx)
        self.vy = torch.where(hit, nvy, self.vy)
        self.wall_acc = self.wall_acc + torch.where(hit, -vn, torch.zeros_like(vn))

    def _car_collisions(self):
        p = CAR
        E, G = self.E, self.G
        circ = self._circles().view(E, G, 2, 2)                      # (E, G, 2 Kreise, xy)
        diff = circ[:, :, None, :, None, :] - circ[:, None, :, None, :, :]   # (E,G,G,2,2,2)
        dist = torch.sqrt((diff ** 2).sum(-1)).clamp_min(1e-4)       # (E,G,G,2,2)
        ov = (2 * p.circle_r - dist).view(E, G, G, 4)
        best, bi = ov.max(-1)                                        # stärkste Überlappung je Paar
        eye = torch.eye(G, dtype=torch.bool, device=self.device)
        best = best.masked_fill(eye, -1.0)
        coll = best > 0
        if self.device.type == "cpu" and not coll.any():
            return
        dv = diff.view(E, G, G, 4, 2)
        n = torch.gather(dv, 3, bi[..., None, None].expand(E, G, G, 1, 2)).squeeze(3)
        n = n / torch.sqrt((n ** 2).sum(-1, keepdim=True)).clamp_min(1e-4)   # zeigt von j nach i
        vel = torch.stack([self.vx, self.vy], -1).view(E, G, 2)
        vrel = ((vel[:, :, None, :] - vel[:, None, :, :]) * n).sum(-1)       # (E,G,G)
        cf = coll.float()
        J = torch.where(vrel < 0, -(1 + p.restitution_car) * vrel / 2, torch.zeros_like(vrel)) * cf
        push = (best.clamp(min=0) / 2 * cf).unsqueeze(-1) * n
        dvel = (J.unsqueeze(-1) * n).sum(2)
        dpos = push.sum(2)
        self.vx = self.vx + dvel[..., 0].reshape(-1)
        self.vy = self.vy + dvel[..., 1].reshape(-1)
        self.x = self.x + dpos[..., 0].reshape(-1)
        self.y = self.y + dpos[..., 1].reshape(-1)
        self.hit_acc = self.hit_acc + (J * 2).sum(2).reshape(-1)
        # leichte Drehung beim seitlichen Treffer
        self.h = self.h + (dvel[..., 1] * torch.cos(self.h.view(E, G)) -
                           dvel[..., 0] * torch.sin(self.h.view(E, G))).reshape(-1) * 0.004

    # ------------------------------------------------------------------ Schritt
    @torch.no_grad()
    def step(self, action: torch.Tensor, substeps: int = ACTION_REPEAT, compute_obs: bool = True):
        """
        action: (N, 2) in [-1, 1] = (Lenkung, Gas/Bremse).
        Rückgabe: obs, reward, terminated, truncated, final_obs (oder None), info
        """
        act = action.clamp(-1, 1)
        self.hit_acc.zero_()
        self.wall_acc.zero_()
        self.crash_flag.zero_()
        s_prev = self.s.clone()
        for _ in range(substeps):
            self._substep(act)
        dt = PHYS_DT * substeps
        tid = self.tid
        L = self.ts.length[tid]
        s_new = self.ts.s_at(tid, self.x, self.y)
        on = s_new >= 0
        s_new = torch.where(on, s_new, s_prev)
        ds = s_new - s_prev
        ds = torch.where(ds < -L / 2, ds + L, ds)
        ds = torch.where(ds > L / 2, ds - L, ds)
        self.s = s_new
        self.dist = self.dist + ds
        rw = self.rw
        reward = rw.progress * ds + rw.step + rw.car_hit * self.hit_acc

        # Runden: Überfahren der Ziellinie (s springt von ~L auf ~0)
        self.lap_t += dt
        fwd = (s_prev > L - 40) & (s_new < 40) & (ds > 0)
        back = (s_prev < 40) & (s_new > L - 40) & (ds < 0)
        lap_done = fwd & self.lap_valid
        lap_time = torch.where(lap_done, self.lap_t, torch.zeros_like(self.lap_t))
        self.laps = self.laps + fwd.long() - back.long()
        self.lap_valid = torch.where(fwd, torch.ones_like(self.lap_valid), self.lap_valid)
        self.lap_valid = self.lap_valid & ~back
        self.lap_t = torch.where(fwd, torch.zeros_like(self.lap_t), self.lap_t)

        # Feststecken / Falschfahren
        sp = self.speed()
        idx = self.ts.index(tid, self.s)
        tg = self.ts.tangent[tid, idx]
        along = torch.cos(self.h) * tg[:, 0] + torch.sin(self.h) * tg[:, 1]
        self.stuck_t = torch.where(sp < 1.0, self.stuck_t + dt, torch.zeros_like(self.stuck_t))
        self.wrong_t = torch.where((along < -0.3) & (sp > 2.0), self.wrong_t + dt, torch.zeros_like(self.wrong_t))
        stuck = ((self.stuck_t > 3.0) | (self.wrong_t > 2.0)) & self.ai_mask

        crash = self.crash_flag.clone() if self.mode == "train" else torch.zeros_like(self.crash_flag)
        terminated = crash | stuck
        reward = reward + torch.where(crash, torch.full_like(reward, rw.crash), torch.zeros_like(reward))
        reward = reward + torch.where(stuck & ~crash, torch.full_like(reward, rw.stuck), torch.zeros_like(reward))

        # Überholen innerhalb der Gruppe
        if self.G > 1:
            old = self.rank.clone()
            self._update_rank()
            reward = reward + rw.overtake * (old - self.rank).float()

        info = {"lap_done": lap_done, "lap_time": lap_time, "crash": crash, "stuck": stuck,
                "hits": self.hit_acc.clone(), "wall": self.wall_acc.clone(), "speed": sp}
        self.respawn(terminated)
        self.lap_valid = self.lap_valid & ~terminated

        truncated = torch.zeros_like(terminated)
        final_obs = None
        if self.mode == "train":
            self.ep_steps += 1
            gtr = self.ep_steps >= self.max_steps
            if gtr.any():
                gt = torch.from_numpy(gtr).to(self.device)
                truncated = gt.repeat_interleave(self.G) & ~terminated
                final_obs = self.observe()
                self.reset_groups(gt)
        obs = self.observe() if compute_obs else None
        return obs, reward, terminated, truncated, final_obs, info

    # ------------------------------------------------------------------ Beobachtung
    @torch.no_grad()
    def observe(self) -> torch.Tensor:
        N, dev = self.N, self.device
        tid = self.tid
        c, s = torch.cos(self.h), torch.sin(self.h)
        # 1) Abstandsstrahlen (Sphere Tracing)
        ang = self.h.unsqueeze(1) + self.ray_ang.unsqueeze(0)          # (N, R)
        dx, dy = torch.cos(ang), torch.sin(ang)
        ox = (self.x + c * 1.0).unsqueeze(1).expand_as(ang)
        oy = (self.y + s * 1.0).unsqueeze(1).expand_as(ang)
        tidr = tid.unsqueeze(1).expand_as(ang)
        t = self.ts.raycast(tidr, ox, oy, dx, dy, RAY_RANGE, RAY_STEPS)
        self.last_rays = t
        rays = t.clamp(max=RAY_RANGE) / RAY_RANGE

        # 2) Gegner
        K = N_OPPONENTS
        opp = torch.zeros(N, K, 7, device=dev)
        if self.G > 1:
            E, G = self.E, self.G
            px, py = self.x.view(E, G), self.y.view(E, G)
            ddx = px[:, None, :] - px[:, :, None]                          # (E, i, j): j relativ zu i
            ddy = py[:, None, :] - py[:, :, None]
            dist = torch.sqrt(ddx ** 2 + ddy ** 2)
            dist = dist + torch.eye(G, device=dev) * 1e6
            k = min(K, G - 1)
            dk, jk = torch.topk(dist, k, dim=2, largest=False)
            gx = torch.gather(ddx, 2, jk)
            gy = torch.gather(ddy, 2, jk)
            vx, vy, hh = self.vx.view(E, G), self.vy.view(E, G), self.h.view(E, G)
            rvx = torch.gather(vx[:, None, :].expand(E, G, G), 2, jk) - vx[:, :, None]
            rvy = torch.gather(vy[:, None, :].expand(E, G, G), 2, jk) - vy[:, :, None]
            rh = torch.gather(hh[:, None, :].expand(E, G, G), 2, jk) - hh[:, :, None]
            ci, si = torch.cos(hh)[:, :, None], torch.sin(hh)[:, :, None]
            lx = (gx * ci + gy * si) / OPP_RANGE
            ly = (-gx * si + gy * ci) / OPP_RANGE
            lvx = (rvx * ci + rvy * si) / 30.0
            lvy = (-rvx * si + rvy * ci) / 30.0
            near = (dk < OPP_RANGE).float()
            f = torch.stack([lx, ly, lvx, lvy, torch.sin(rh), torch.cos(rh), torch.ones_like(lx)], -1)
            f = f * near.unsqueeze(-1)
            opp[:, :k] = f.view(N, k, 7)
        opp = opp.view(N, K * 7)

        # 3) eigener Zustand
        vf = self.vx * c + self.vy * s
        vr = -self.vx * s + self.vy * c
        idx = self.ts.index(tid, self.s)
        tg = self.ts.tangent[tid, idx]
        nm = self.ts.normal[tid, idx]
        ce = self.ts.center[tid, idx]
        hw = self.ts.hw[tid, idx]
        th = torch.atan2(tg[:, 1], tg[:, 0])
        he = self.h - th
        lat = ((self.x - ce[:, 0]) * nm[:, 0] + (self.y - ce[:, 1]) * nm[:, 1]) / hw
        own = torch.stack([vf / 30.0, vr / 10.0, self.omega / 2.0, self.steer, self.thr,
                           torch.sin(he), torch.cos(he), lat, hw / 10.0], 1)

        # 4) Streckenverlauf voraus
        sa = self.s.unsqueeze(1) + self.look.unsqueeze(0)               # (N, A)
        tida = tid.unsqueeze(1).expand_as(sa)
        ia = self.ts.index(tida, sa)
        tga = self.ts.tangent[tida, ia]
        rel = torch.atan2(tga[..., 1], tga[..., 0]) - self.h.unsqueeze(1)
        look = torch.stack([torch.sin(rel), torch.cos(rel), self.ts.hw[tida, ia] / 10.0], -1).view(N, -1)

        return torch.cat([rays, opp, own, look], 1)

    # ------------------------------------------------------------------ Zustand für die Anzeige
    def snapshot(self):
        """Positionen als Python-Listen (für das Zeichnen)."""
        return (self.x.cpu().numpy(), self.y.cpu().numpy(), self.h.cpu().numpy(),
                self.speed().cpu().numpy())
