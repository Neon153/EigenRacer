"""
EigenRacer ohne Oberfläche – z. B. für lange Trainings über Nacht oder auf einem Server.

  python cli.py modelle
  python cli.py strecken
  python cli.py train --modell Max --neu --fahrzeuge 2048 --gruppe 4 --minuten 120
  python cli.py train --modell Max --strecken "Kurvenkönig,Stadtkurs"
  python cli.py test --modell Max --strecke Kurvenkönig --gegner 5 --runden 3
  python cli.py benchmark --fahrzeuge 4096
"""
from __future__ import annotations

import argparse
import sys
import time


def cmd_modelle(a):
    from racer import models as M
    ms = M.list_models()
    if not ms:
        print("Noch keine Modelle.")
    for m in ms:
        p = m.get("progress", {})
        n = m["net"]
        print(f"{m['name']:24s} {n['hidden']}x{n['layers']:<3d} {p.get('steps', 0) / 1e6:8.2f} Mio Schritte "
              f"{p.get('km', 0):10.0f} km")
        for t, v in sorted(m.get("best_laps", {}).items()):
            print(f"    {t:28s} {v:8.2f} s")


def cmd_strecken(a):
    from racer.track import list_tracks
    for t in list_tracks():
        errs, notes = t.validate()
        st = "OK " if not errs else "FEHLER"
        print(f"{st} {t.name:28s} {t.length:7.0f} m  {'eingebaut' if t.builtin else 'eigene'}"
              + (f"  – {errs[0][0]}" if errs else ""))


def cmd_train(a):
    from racer import models as M
    from racer.trainer import Trainer
    from racer.track import list_tracks
    if a.neu:
        tp = M.TrainParams()
        hidden, layers = {"klein": (128, 2), "mittel": (256, 3), "groß": (512, 3), "gross": (512, 3)}[a.netz]
        M.create_model(a.modell, hidden, layers, tp)
        print(f"Modell „{a.modell}“ angelegt ({hidden}x{layers}).")
    cfg = M.load_config(a.modell)
    tp = M.TrainParams.from_dict(cfg.get("train", {}))
    if a.fahrzeuge:
        tp.n_cars = a.fahrzeuge
    if a.gruppe:
        tp.group_size = a.gruppe
    if a.strecken:
        tp.tracks = [s.strip() for s in a.strecken.split(",") if s.strip()]
    elif a.alle_strecken:
        tp.tracks = [t.name for t in list_tracks()]
    if a.geraet:
        tp.device = a.geraet
    if a.lernrate:
        tp.lr = a.lernrate
    tr = Trainer(a.modell, tp)
    print(tr.info_text())
    print(f"Strecken: {', '.join(t.name for t in tr.tracks)}")
    print("Abbrechen mit Strg+C (es wird gespeichert).")
    t0 = time.time()
    last = 0.0
    gen = tr.run()
    try:
        for ev in gen:
            if ev and time.time() - last > a.intervall:
                last = time.time()
                best = "  ".join(f"{k}: {v:.1f}" for k, v in sorted(ev["best"].items()))
                print(f"[{(time.time() - t0) / 60:6.1f} min] {ev['steps'] / 1e6:8.2f} Mio  {ev['sps']:7d}/s  "
                      f"{ev['speed_kmh']:5.1f} km/h  {ev['m_per_crash']:8.0f} m/Unfall  {best}", flush=True)
            if a.minuten and time.time() - t0 > a.minuten * 60:
                tr.request_stop()
    except KeyboardInterrupt:
        print("\nWird gespeichert …")
        tr.request_stop()
        for _ in gen:
            pass
    print(f"Gespeichert: {M.model_dir(a.modell)}")


def cmd_test(a):
    from racer import models as M
    from racer.race import RaceSession
    from racer.track import find_track
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t = find_track(a.strecke)
    if t is None:
        sys.exit(f"Strecke „{a.strecke}“ nicht gefunden.")
    net, cfg = M.load_policy(a.modell)
    rs = RaceSession(t, net, n_ai=a.gegner, player=False, laps=a.runden, countdown=0)
    t0 = time.time()
    while rs.state != "finished" and rs.race_t < a.runden * 600:
        rs.update(1 / 60)
    print(f"{t.name}: {a.runden} Runden, {a.gegner} KI-Autos (gerechnet in {time.time() - t0:.0f} s)")
    for p, i in enumerate(rs.order(), 1):
        fin = f"{rs.finish[i]:8.2f} s" if rs.finish[i] else "  nicht im Ziel"
        best = f"{rs.best[i]:7.2f} s" if rs.best[i] else "     –"
        print(f"  {p}. {rs.names[i]:6s} Ziel {fin}   beste Runde {best}   Wandkontakte {rs.wall_n[i]:4d}   "
              f"Autokontakte {rs.hit_n[i]:4d}")


def cmd_benchmark(a):
    import torch
    from racer.config import device_name
    from racer.sim import RaceSim
    from racer.track import list_tracks
    dev = device_name(a.geraet or "auto")
    tracks = list_tracks()
    sim = RaceSim(tracks, max(1, a.fahrzeuge // 4), 4, dev)
    act = torch.zeros(sim.N, 2, device=dev)
    act[:, 1] = 0.5
    for _ in range(10):
        sim.step(act)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    n = 100
    for _ in range(n):
        sim.step(act)
    if dev == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(f"{dev}: {sim.N} Autos, {dt * 1000:.1f} ms pro Schritt = {sim.N / dt:,.0f} Entscheidungen/s".replace(",", "."))


def main():
    ap = argparse.ArgumentParser(description="EigenRacer ohne Oberfläche")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("modelle", help="Modelle auflisten").set_defaults(f=cmd_modelle)
    sub.add_parser("strecken", help="Strecken auflisten und prüfen").set_defaults(f=cmd_strecken)
    p = sub.add_parser("train", help="trainieren")
    p.add_argument("--modell", required=True)
    p.add_argument("--neu", action="store_true", help="Modell neu anlegen")
    p.add_argument("--netz", default="mittel", choices=["klein", "mittel", "groß", "gross"])
    p.add_argument("--fahrzeuge", type=int)
    p.add_argument("--gruppe", type=int, help="Autos pro Gruppe")
    p.add_argument("--strecken", help="Kommagetrennte Streckennamen")
    p.add_argument("--alle-strecken", action="store_true")
    p.add_argument("--geraet", choices=["auto", "cuda", "cpu"])
    p.add_argument("--lernrate", type=float)
    p.add_argument("--minuten", type=float, default=0, help="Nach dieser Zeit beenden (0 = bis Strg+C)")
    p.add_argument("--intervall", type=float, default=10, help="Ausgabe alle n Sekunden")
    p.set_defaults(f=cmd_train)
    p = sub.add_parser("test", help="KI-Rennen ohne Grafik")
    p.add_argument("--modell", required=True)
    p.add_argument("--strecke", required=True)
    p.add_argument("--gegner", type=int, default=1)
    p.add_argument("--runden", type=int, default=2)
    p.set_defaults(f=cmd_test)
    p = sub.add_parser("benchmark", help="Simulationstempo messen")
    p.add_argument("--fahrzeuge", type=int, default=1024)
    p.add_argument("--geraet", choices=["auto", "cuda", "cpu"])
    p.set_defaults(f=cmd_benchmark)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
