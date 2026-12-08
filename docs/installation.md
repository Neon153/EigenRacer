# Installation

## Voraussetzungen

| | |
|---|---|
| Betriebssystem | Windows 10/11 (64 Bit) oder Linux |
| Python | 3.10 bis 3.13 (für 3.14 gibt es eventuell noch keine pygame-ce-Pakete) |
| Grafikkarte | NVIDIA mit aktuellem Treiber, entwickelt für die **RTX 5060 Ti 16 GB**. Ohne GPU läuft alles auf der CPU: Rennen und Editor genauso schnell, das Training deutlich langsamer. |
| Pakete | `torch` (mit CUDA), `numpy`, `pygame-ce` |
| Speicherplatz | Projekt wenige MB, PyTorch mit CUDA rund 3 GB, ein Modell rund 4 MB |
| Bildschirm | ab 1100 × 700 Pixel; das Fenster ist frei skalierbar, `F11` schaltet auf Vollbild |

## Windows

1. Python von python.org installieren und im Setup **„Add python.exe to PATH“** anhaken.
2. Projekt holen: `git clone https://github.com/Neon153/EigenRacer` oder auf GitHub *Code → Download ZIP*.
3. `setup_windows.bat` doppelklicken. Das Skript
   - legt die virtuelle Umgebung `.venv` im Projektordner an,
   - installiert PyTorch mit CUDA 12.8 (Fallback: CUDA 13.0), NumPy und pygame-ce,
   - startet `check_gpu.py`, das GPU und Architektur prüft und misst, wie viele Fahrentscheidungen
     pro Sekunde deine Karte simuliert.
4. `start_windows.bat` doppelklicken.

## Linux

```bash
git clone https://github.com/Neon153/EigenRacer
cd EigenRacer
./setup_linux.sh
./start_linux.sh
```

## PyTorch für die RTX 50er-Serie

Die RTX 5060 Ti ist eine Blackwell-Karte mit Compute Capability **12.0 (sm_120)**. PyTorch-Builds mit
einer CUDA-Version unter 12.8 enthalten dafür keine Kernel und brechen mit *„no kernel image is
available“* oder *„sm_120 is not compatible“* ab. Deshalb installieren die Setup-Skripte gezielt:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
# falls es cu128 nicht (mehr) gibt:
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

Ein separates CUDA-Toolkit ist **nicht** nötig, die Wheels bringen die CUDA-Laufzeit mit. Nötig ist
nur ein aktueller NVIDIA-Treiber. Den jeweils aktuellen Befehl zeigt auch
https://pytorch.org/get-started/locally/.

Wer EigenGPT schon eingerichtet hat, kann dessen `.venv` **nicht** einfach mitbenutzen, weil
pygame-ce fehlt. Jedes Projekt hat seine eigene Umgebung; die PyTorch-Pakete liegen danach im
pip-Cache, die zweite Installation geht schneller.

## Manuelle Installation

```bash
python -m venv .venv
.venv\Scripts\activate              # Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python main.py
```

**Wichtig:** Das Spiel muss mit dem Python aus `.venv` laufen, denn nur dort ist PyTorch mit CUDA
installiert. Ein `pip install torch` ins System-Python bekommt unter Windows die CPU-Version.

Kontrolle: `.venv\Scripts\python.exe check_gpu.py` (Linux: `.venv/bin/python check_gpu.py`). Unten
im Hauptmenü und oben rechts unter *KI trainieren* steht außerdem, welche GPU erkannt wurde.

## Startoptionen

```
python main.py [--editor]
```

| Option | Wirkung |
|---|---|
| `--editor` | startet direkt im Strecken-Editor |

`start_windows.bat` reicht Optionen durch, z. B. `start_windows.bat --editor`. Für Training ohne
Fenster gibt es [`cli.py`](dateien-und-kommandozeile.md#kommandozeile).

## Was gespeichert wird und wo

| Ordner/Datei | Inhalt |
|---|---|
| `strecken/` | Alle Strecken als JSON, die vier eingebauten inklusive |
| `modelle/NAME/` | Ein KI-Modell: Gewichte, Einstellungen, Lernverlauf |
| `rekorde.json` | Deine eigenen Rundenrekorde je Strecke |

Es gibt keine Telemetrie und keine Netzwerkzugriffe; das Spiel öffnet keinen Port.
Modelle werden mit `torch.load(weights_only=True)` geladen, ein fremdes Modell kann also keinen
Code ausführen.
