"""Prüft PyTorch/CUDA und misst, wie schnell die Rennsimulation auf deiner GPU läuft."""
import sys
import time

try:
    import torch
except ImportError:
    sys.exit("PyTorch ist nicht installiert – setup_windows.bat / setup_linux.sh ausführen.")

print(f"PyTorch        {torch.__version__}")
print(f"CUDA (Build)   {torch.version.cuda}")
try:
    import pygame
    print(f"pygame-ce      {pygame.version.ver}")
except ImportError:
    print("[!] pygame-ce fehlt: pip install pygame-ce")

if not torch.cuda.is_available():
    print("\n[!] Keine CUDA-GPU nutzbar – EigenRacer läuft trotzdem, trainiert aber auf der CPU (langsam).")
    print("    Mögliche Ursachen:")
    print("    - CPU-Version von PyTorch installiert (Versionsstring ohne +cuXXX)")
    print("    - NVIDIA-Treiber zu alt (für RTX 50xx: aktuellen Treiber installieren)")
    sys.exit(1)

p = torch.cuda.get_device_properties(0)
cap = f"sm_{p.major}{p.minor}"
archs = torch.cuda.get_arch_list()
print(f"GPU            {p.name}")
print(f"VRAM           {p.total_memory / 2**30:.1f} GiB")
print(f"Architektur    {cap}  (in PyTorch enthalten: {' '.join(archs)})")
if cap not in archs and not any(a.startswith("compute_") for a in archs):
    print(f"\n[!] Diese PyTorch-Version enthält keine Kernel für {cap}.")
    print("    RTX 50xx (Blackwell) braucht einen Build mit CUDA 12.8 oder neuer, z. B.:")
    print("    pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128")
    sys.exit(1)

try:
    from racer.sim import RaceSim
    from racer.tracks_builtin import builtin_tracks
    tracks = builtin_tracks()
    print("\nSimulationstempo (Entscheidungen pro Sekunde, nur Simulation ohne Lernen):")
    for n in (256, 1024, 4096):
        sim = RaceSim(tracks, n // 4, 4, "cuda")
        act = torch.zeros(sim.N, 2, device="cuda")
        act[:, 1] = 0.5
        for _ in range(10):
            sim.step(act)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50):
            sim.step(act)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / 50
        print(f"  {n:5d} Autos: {dt * 1000:6.1f} ms pro Schritt  ->  {n / dt:12,.0f} /s".replace(",", "."))
except Exception as e:
    print(f"\n[!] GPU-Test fehlgeschlagen: {e}")
    sys.exit(1)
print("\nAlles bereit. Starten mit start_windows.bat bzw. ./start_linux.sh")
