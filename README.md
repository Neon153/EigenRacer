# EigenRacer – eine KI, die sich das Rennfahren selbst beibringt

Ein 2D-Rennspiel von oben, in dem eine KI durch Ausprobieren lernt, schwierige Rennstrecken schnell
und sauber zu fahren. Es gibt keine programmierte Ideallinie: Am Anfang rollen die Autos ziellos
gegen die Mauern, nach einigen Minuten bremsen sie vor Haarnadeln und überholen sich gegenseitig.
Danach fährst du selbst gegen die KI, mit echten Kollisionen. Das Gegenstück zu
[EigenGPT](https://github.com/Neon153/EigenGPT): dort ein Sprachmodell, hier eine KI, die etwas steuert.
Entwickelt für eine **NVIDIA RTX 5060 Ti 16 GB**, läuft aber auch ohne Grafikkarte.

![Rennen gegen die KI auf dem Kurvenkönig](docs/images/6_rennen.png)

## Funktionen

- **Reinforcement Learning mit PPO**, selbst geschrieben in PyTorch. Die KI sieht die Strecke über
  15 Abstandsstrahlen, die drei nächsten Gegner, ihren Fahrzustand und den Streckenverlauf voraus.
- **Beliebig viele Autos gleichzeitig** (1 bis 8192) lernen parallel auf der GPU. Die ganze
  Simulation läuft vektorisiert in PyTorch.
- **Lernen mit Gegnern:** Autos fahren in Gruppen auf derselben Strecke, berühren sich und lernen
  Ausweichen und Überholen. Die Gruppengröße ist einstellbar.
- **Vier schwere Strecken** mit Haarnadeln, Schikanen und langen Geraden, Training auf mehreren
  Strecken gleichzeitig.
- **Strecken-Editor:** Punkte setzen oder freihand zeichnen, Breite je Punkt, Start und Richtung,
  Live-Prüfung auf Fahrbarkeit, Testfahrt.
- **Rennen gegen die KI** mit Kollisionen, Countdown, Rundenzeiten, Rangliste, Minikarte,
  einstellbarer KI-Stärke, Zeitfahren und Zuschauermodus. Tastatur oder Gamepad.
- **Live-Ansicht des Trainings** mit Sensorstrahlen, Lernkurven und Bestzeiten. Turbo-Modus zum
  schnellen Lernen.
- Kommandozeile für lange Trainings ohne Oberfläche. Nur PyTorch, NumPy und pygame-ce als Abhängigkeiten.

## Systemüberblick

```mermaid
flowchart LR
    ED["Strecken-Editor"] --> TR["Strecken<br/>strecken/*.json"]
    TR --> SIM["Simulation<br/>N Autos in Gruppen, PyTorch"]
    SIM -- "Sensoren" --> NET["Neuronales Netz<br/>Politik + Bewertung"]
    NET -- "Lenkung, Gas/Bremse" --> SIM
    SIM -- "Belohnung" --> PPO["PPO-Lernschritt<br/>RTX 5060 Ti"]
    PPO --> NET
    NET --> MOD["Modelle<br/>modelle/NAME/"]
    MOD --> RACE["Rennen<br/>du gegen die KI"]
    TR --> RACE
```

## Projektstruktur

```
main.py                 Startet das Spiel
cli.py                  Kommandozeile (Training ohne Oberfläche, Tests, Benchmark)
check_gpu.py            Prüft PyTorch/CUDA und misst das Simulationstempo
setup_windows.bat       Installation (Windows), start_windows.bat startet
setup_linux.sh          Installation (Linux), start_linux.sh startet
racer/                  Simulation, Strecken, PPO, Training, Rennen, Oberfläche
racer/scenes/           Menü, Training, Rennen, Editor
strecken/               Strecken als JSON (die vier eingebauten sind dabei)
modelle/                Trainierte KI-Modelle (wird angelegt)
docs/                   Ausführliche Dokumentation
```

## Schnellstart

1. **Python 3.10–3.13** von python.org installieren („Add python.exe to PATH“ anhaken) und einen
   aktuellen NVIDIA-Treiber.
2. **Installieren:** `setup_windows.bat` doppelklicken (Linux: `./setup_linux.sh`). Das richtet die
   Umgebung ein, installiert PyTorch mit CUDA 12.8 und pygame-ce und misst das Simulationstempo.
3. **Starten:** `start_windows.bat` (Linux: `./start_linux.sh`).
4. **KI trainieren:** *KI trainieren* → links **Neu** → Name eingeben → **Training starten**.
   Im Turbo-Modus fahren die Autos nach wenigen Minuten ganze Runden.
   [Welche Werte passen](docs/training.md#gute-werte)
5. **Fahren:** *Rennen fahren*, Strecke und Modell wählen, **Los geht's**.
   Steuerung: Pfeiltasten oder WASD, `R` setzt zurück auf die Strecke, `Esc` pausiert.

## Dokumentation

| Dokument | Inhalt |
|---|---|
| [Installation](docs/installation.md) | Windows und Linux, PyTorch für die RTX 50er-Serie, Startoptionen |
| [Bedienung](docs/bedienung.md) | Alle Bildschirme mit Screenshots, Tastenbelegung, Gamepad |
| [Training](docs/training.md) | Jede Einstellung erklärt, gute Werte für GPU und CPU, Kurven lesen, Tipps für eine starke KI |
| [So lernt die KI](docs/ki.md) | Sensoren, Aktionen, Belohnung, Netz, PPO, Fahrphysik und Kollisionen |
| [Strecken und Editor](docs/strecken.md) | Die vier Strecken, Editor, Prüfregeln, Dateiformat |
| [Leistung und Grenzen](docs/leistung-und-grenzen.md) | Gemessene Lernkurven und Rundenzeiten, Tempo auf CPU und GPU, was die KI (noch) nicht kann |
| [Dateien und Kommandozeile](docs/dateien-und-kommandozeile.md) | Code-Aufbau, Modellordner, `cli.py`, Erweiterungsideen |
| [Fehlersuche](docs/fehlersuche.md) | Typische Probleme und ihre Lösung |
| [Entstehung (Prompts)](docs/prompts.md) | Die Prompts, mit denen das Projekt zusammen mit Claude entstanden ist |

## So lernt die KI

| Training (Übersicht, Turbo) | Ein Auto mit seinen Sensorstrahlen |
|---|---|
| ![Training in der Übersicht](docs/images/3_training.png) | ![Live-Ansicht mit Sensorstrahlen](docs/images/4_training_live.png) |

Am Anfang lenkt und gibt die KI zufällig Gas. Jeder Meter Fortschritt bringt Belohnung, jeder
Mauerkontakt eine Strafe. Nach 2 Mio. Entscheidungen (auf einer CPU mit 2 Kernen gut 4 Minuten)
fahren die Autos auf allen vier Strecken saubere Runden, danach werden sie Runde für Runde schneller.
Details und echte Messwerte in [Leistung und Grenzen](docs/leistung-und-grenzen.md).

## Projektstatus

- Komplett auf der **CPU** getestet (2 Kerne, ohne GPU): Training auf allen vier Strecken mit
  Kollisionen, Rennen KI gegen KI, alle Bildschirme der Oberfläche automatisch gesteuert und
  fotografiert, Editor mit Freihand-Zeichnen, Prüfung, Speichern und Laden.
- Die KI lernt nachweislich: Nach knapp einer Stunde CPU-Training fährt sie im Rennen auf allen vier
  Strecken und auf einer nie trainierten Strecke 5–10 % schneller als ein einfacher programmierter
  Vergleichsfahrer, ohne Wandkontakt ([Messwerte](docs/leistung-und-grenzen.md#gemessen-auf-der-cpu)).
- **Auf der RTX 5060 Ti noch nicht gemessen.** Alle Angaben zum GPU-Tempo sind Schätzungen;
  `check_gpu.py` misst die echten Werte.
- Nicht getestet: Gamepads (Belegung nach SDL-Standard für Xbox-Controller), Vollbild unter Windows.
