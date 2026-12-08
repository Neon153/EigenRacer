"""
Modellverwaltung: jedes KI-Modell ist ein Ordner unter modelle/<name>/

  config.json    Netzgröße, Trainingseinstellungen, Belohnung, Fortschritt, Bestzeiten
  ckpt.pt        Gewichte + Optimierer + Normalisierung
  history.jsonl  eine Zeile pro PPO-Update (für die Kurven in der Oberfläche)
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch

from .config import MODEL_DIR, DEFAULT_REWARD, RewardParams, obs_dim
from .ppo import ActorCritic

FORMAT = "eigenracer-modell-v1"


def _default_cars() -> int:
    """Grafikkarte: viele Autos parallel; CPU: wenige, sonst wird es zäh."""
    try:
        return 2048 if torch.cuda.is_available() else 256
    except Exception:
        return 256


@dataclass
class TrainParams:
    n_cars: int = field(default_factory=_default_cars)   # Fahrzeuge gleichzeitig
    group_size: int = 4            # Autos pro Gruppe (teilen sich eine Strecke, können sich berühren)
    tracks: list = field(default_factory=lambda: ["Kurvenkönig", "Hochgeschwindigkeitsring",
                                                  "Stadtkurs", "Serpentinen"])
    rollout: int = 64              # Entscheidungen pro Auto bis zum nächsten Lernschritt
    epochs: int = 4
    minibatches: int = 8
    lr: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad: float = 0.5
    target_kl: float = 0.03
    episode_s: float = 240.0       # Episodenlänge in Sekunden Spielzeit
    device: str = "auto"
    reward: dict = field(default_factory=lambda: DEFAULT_REWARD.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "TrainParams":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        tp = cls(**known)
        rw = DEFAULT_REWARD.to_dict()
        rw.update(tp.reward or {})
        tp.reward = rw
        return tp

    def reward_params(self) -> RewardParams:
        return RewardParams(**self.reward)


def safe_name(name: str) -> str:
    name = re.sub(r"[^\w\- äöüÄÖÜß]", "", name).strip()
    return name[:40] or "Modell"


def model_dir(name: str) -> Path:
    return MODEL_DIR / safe_name(name)


def list_models() -> list[dict]:
    out = []
    if not MODEL_DIR.exists():
        return out
    for d in sorted(MODEL_DIR.iterdir()):
        cf = d / "config.json"
        if cf.exists():
            try:
                cfg = json.loads(cf.read_text(encoding="utf-8"))
                cfg["_dir"] = str(d)
                cfg["_has_ckpt"] = (d / "ckpt.pt").exists()
                out.append(cfg)
            except Exception:
                pass
    out.sort(key=lambda c: c.get("updated", 0), reverse=True)
    return out


def new_config(name: str, hidden: int = 256, layers: int = 3, train: TrainParams | None = None) -> dict:
    now = time.time()
    return {
        "format": FORMAT,
        "name": safe_name(name),
        "created": now,
        "updated": now,
        "net": {"obs_dim": obs_dim(), "act_dim": 2, "hidden": hidden, "layers": layers},
        "train": asdict(train or TrainParams()),
        "progress": {"steps": 0, "updates": 0, "seconds": 0.0, "km": 0.0},
        "best_laps": {},
    }


def build_net(cfg: dict) -> ActorCritic:
    n = cfg["net"]
    if n["obs_dim"] != obs_dim():
        raise ValueError(f"Modell erwartet {n['obs_dim']} Sensorwerte, diese Version liefert {obs_dim()}.")
    return ActorCritic(n["obs_dim"], n["act_dim"], n["hidden"], n["layers"])


def create_model(name: str, hidden: int = 256, layers: int = 3, train: TrainParams | None = None) -> dict:
    d = model_dir(name)
    if d.exists() and (d / "config.json").exists():
        raise FileExistsError(f"Modell „{safe_name(name)}“ existiert schon.")
    d.mkdir(parents=True, exist_ok=True)
    cfg = new_config(name, hidden, layers, train)
    save_config(cfg)
    return cfg


def load_config(name: str) -> dict:
    return json.loads((model_dir(name) / "config.json").read_text(encoding="utf-8"))


def save_config(cfg: dict):
    d = model_dir(cfg["name"])
    d.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg["updated"] = time.time()
    tmp = d / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(d / "config.json")


def load_policy(name: str, device="cpu") -> tuple[ActorCritic, dict]:
    """Nur zum Fahren (Rennen/Zuschauen). Ohne Checkpoint: untrainiertes Netz."""
    cfg = load_config(name)
    net = build_net(cfg).to(device)
    ck = model_dir(name) / "ckpt.pt"
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=True)
        net.load_state_dict(state["model"])
    net.eval()
    return net, cfg


def save_checkpoint(cfg: dict, net: ActorCritic, opt=None, extra: dict | None = None):
    d = model_dir(cfg["name"])
    d.mkdir(parents=True, exist_ok=True)
    state = {"model": net.state_dict()}
    if opt is not None:
        state["opt"] = opt.state_dict()
    if extra:
        state.update(extra)
    tmp = d / "ckpt.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(d / "ckpt.pt")
    save_config(cfg)


def load_checkpoint(name: str, device="cpu") -> dict | None:
    ck = model_dir(name) / "ckpt.pt"
    if not ck.exists():
        return None
    return torch.load(ck, map_location=device, weights_only=True)


def append_history(name: str, rows: list[dict]):
    if not rows:
        return
    with open(model_dir(name) / "history.jsonl", "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_history(name: str, max_rows: int = 5000) -> list[dict]:
    p = model_dir(name) / "history.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    if len(rows) > max_rows:
        step = len(rows) / max_rows
        rows = [rows[int(i * step)] for i in range(max_rows)] + [rows[-1]]
    return rows


def delete_model(name: str):
    d = model_dir(name)
    if d.exists():
        shutil.rmtree(d)


def rename_model(old: str, new: str):
    src, dst = model_dir(old), model_dir(new)
    if dst.exists():
        raise FileExistsError(f"„{safe_name(new)}“ existiert schon.")
    src.rename(dst)
    cfg = load_config(new)
    cfg["name"] = safe_name(new)
    save_config(cfg)


def copy_model(src: str, dst: str):
    s, d = model_dir(src), model_dir(dst)
    if d.exists():
        raise FileExistsError(f"„{safe_name(dst)}“ existiert schon.")
    shutil.copytree(s, d)
    cfg = load_config(dst)
    cfg["name"] = safe_name(dst)
    cfg["created"] = time.time()
    save_config(cfg)
