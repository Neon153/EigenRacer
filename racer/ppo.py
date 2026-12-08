"""
PPO (Proximal Policy Optimization) für kontinuierliche Aktionen.

Netz: getrennte MLPs für Politik (Actor) und Bewertung (Critic). Die Politik gibt den Mittelwert
einer Normalverteilung für (Lenkung, Gas/Bremse) aus; die Streuung ist ein gelernter Parameter.
Beim Training wird gestreut (Ausprobieren), im Rennen fährt die KI den Mittelwert.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    """Laufender Mittelwert/Varianz (für Beobachtungen), wird im Checkpoint mitgespeichert."""

    def __init__(self, dim: int, clip: float = 6.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        bm, bv, bc = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + 1e-6)).clamp(-self.clip, self.clip)


class RewardScaler:
    """Teilt Belohnungen durch die Streuung der laufenden Rendite (stabilisiert den Critic).
    Alles bleibt auf dem Rechengerät – keine Synchronisation pro Schritt."""

    def __init__(self, n: int, gamma: float, device):
        self.ret = torch.zeros(n, device=device)
        self.gamma = gamma
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = torch.full((), 1e-4, device=device)

    @torch.no_grad()
    def __call__(self, r: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        self.ret = self.ret * self.gamma + r
        x = self.ret
        bm, bv, bc = x.mean(), x.var(unbiased=False), float(x.numel())
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot
        self.ret = torch.where(done, torch.zeros_like(self.ret), self.ret)
        return r / torch.sqrt(self.var + 1e-8)

    def state_dict(self):
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count)}

    def load_state_dict(self, d):
        dev = self.ret.device
        self.mean = torch.tensor(float(d["mean"]), device=dev)
        self.var = torch.tensor(float(d["var"]), device=dev)
        self.count = torch.tensor(float(d["count"]), device=dev)


def _mlp(inp, hidden, layers, out, out_gain):
    mods, d = [], inp
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        mods += [lin, nn.Tanh()]
        d = hidden
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    mods.append(last)
    return nn.Sequential(*mods)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 2, hidden: int = 256, layers: int = 3,
                 init_log_std: float = -0.5):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden, self.layers = obs_dim, act_dim, hidden, layers
        self.norm = RunningNorm(obs_dim)
        self.actor = _mlp(obs_dim, hidden, layers, act_dim, 0.01)
        self.critic = _mlp(obs_dim, hidden, layers, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def dist(self, obs_n):
        mu = self.actor(obs_n)
        std = self.log_std.clamp(-3.0, 0.5).exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    def value(self, obs_n):
        return self.critic(obs_n).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        """Für Rennen/Anzeige: Aktion aus Rohbeobachtung."""
        o = self.norm(obs)
        mu = self.actor(o)
        if deterministic:
            return mu.clamp(-1, 1)
        std = self.log_std.clamp(-3.0, 0.5).exp()
        return (mu + torch.randn_like(mu) * std).clamp(-1, 1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Rollout:
    """Speicher für T Schritte x N Autos."""

    def __init__(self, T: int, N: int, obs_dim: int, act_dim: int, device):
        f = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.obs = f(T, N, obs_dim)
        self.act = f(T, N, act_dim)
        self.logp = f(T, N)
        self.val = f(T, N)
        self.rew = f(T, N)
        self.done = f(T, N)
        self.T, self.N = T, N


@torch.no_grad()
def compute_gae(ro: Rollout, last_val: torch.Tensor, gamma: float, lam: float):
    adv = torch.zeros_like(ro.rew)
    last = torch.zeros_like(last_val)
    for t in reversed(range(ro.T)):
        nv = last_val if t == ro.T - 1 else ro.val[t + 1]
        nonterm = 1.0 - ro.done[t]
        delta = ro.rew[t] + gamma * nv * nonterm - ro.val[t]
        last = delta + gamma * lam * nonterm * last
        adv[t] = last
    return adv, adv + ro.val


def ppo_update(model: ActorCritic, opt: torch.optim.Optimizer, ro: Rollout, adv, ret, *, epochs: int,
               minibatches: int, clip: float, vf_coef: float, ent_coef: float, max_grad: float,
               target_kl: float | None):
    """Generator: gibt nach jedem Minibatch kurz die Kontrolle ab (yield None), Rückgabewert = Statistik.
    Aufruf: stats = yield from ppo_update(...)   oder   stats = run_to_end(ppo_update(...))"""
    B = ro.T * ro.N
    obs = model.norm(ro.obs.reshape(B, -1))
    act = ro.act.reshape(B, -1)
    old_logp = ro.logp.reshape(B)
    adv = adv.reshape(B)
    ret = ret.reshape(B)
    mb = max(1, B // minibatches)
    stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "kl": 0.0, "clipfrac": 0.0}
    n = 0
    stop = False
    for _ in range(epochs):
        perm = torch.randperm(B, device=obs.device)
        for i in range(0, B, mb):
            idx = perm[i:i + mb]
            d = model.dist(obs[idx])
            logp = d.log_prob(act[idx]).sum(-1)
            ratio = torch.exp(logp - old_logp[idx])
            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = -torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).mean()
            v = model.value(obs[idx])
            vl = 0.5 * ((v - ret[idx]) ** 2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vl - ent_coef * ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                lr_ = logp - old_logp[idx]
                kl = float(((torch.exp(lr_) - 1) - lr_).mean())
                stats["pi_loss"] += float(pg)
                stats["v_loss"] += float(vl)
                stats["entropy"] += float(ent)
                stats["kl"] += kl
                stats["clipfrac"] += float(((ratio - 1).abs() > clip).float().mean())
                n += 1
            if target_kl and kl > 1.5 * target_kl:
                stop = True
                break
            yield None
        if stop:
            break
    for k in stats:
        stats[k] /= max(n, 1)
    stats["std"] = float(model.log_std.detach().clamp(-3.0, 0.5).exp().mean())
    return stats


def run_to_end(gen):
    """Generator komplett ausführen und seinen Rückgabewert liefern."""
    try:
        while True:
            next(gen)
    except StopIteration as e:
        return e.value
