# Dateien und Kommandozeile

## Code-Aufbau

| Datei | Inhalt |
|---|---|
| `main.py` | Start, prüft Python-Version und Pakete |
| `cli.py` | Kommandozeile |
| `check_gpu.py` | PyTorch/CUDA prüfen, Simulationstempo messen |
| `racer/config.py` | Pfade, Fahrphysik (`CarParams`), Sensoren, Standard-Belohnung, Farben |
| `racer/track.py` | Strecke: Spline, Mittellinie, Prüfung, Abstands- und Fortschrittsraster, Laden/Speichern |
| `racer/tracks_builtin.py` | Die vier eingebauten Strecken (Eckpunkte mit Kurvenradius) |
| `racer/sim.py` | Vektorisierte Simulation: Physik, Sensoren, Kollisionen, Runden, Belohnung |
| `racer/ppo.py` | Netz (Actor/Critic), Normierung, GAE, PPO-Update |
| `racer/trainer.py` | Trainingsschleife als Generator, Statistik, Speichern |
| `racer/models.py` | Modellordner anlegen, laden, speichern, kopieren, Trainingsparameter |
| `racer/race.py` | Rennen ohne Grafik: Countdown, Runden, Platzierung, Zieleinlauf |
| `racer/render.py` | Strecke zeichnen (vorgerendert), Kamera, Autos, Minikarte |
| `racer/ui.py` | Eigene Widgets: Knöpfe, Regler, Listen, Eingabefelder, Diagramme, Dialoge |
| `racer/app.py` | Fenster, Szenenwechsel, Ereignisschleife |
| `racer/scenes/` | `menu`, `train_setup`, `train_view`, `race_setup`, `race_view`, `editor` |

### Warum ein Generator für das Training?

Das Training läuft im selben Thread wie das Fenster. `Trainer.run()` ist ein Python-Generator, der
regelmäßig die Kontrolle abgibt (`yield`): im Live-Modus nach jeder Entscheidung, im Turbo-Modus
etwa alle 0,1 s und auch zwischen den Minibatches eines Lernschritts. So bleibt das Fenster
bedienbar, ohne Threads und ohne Sperren auf den GPU-Tensoren. Die Kommandozeile benutzt
denselben Generator, nur ohne Zeichnen.

### Warum alles in PyTorch?

Die Simulation rechnet alle Autos gleichzeitig mit Tensoroperationen, auf der GPU wie auf der CPU.
Physik, Strahlen, Kollisionen und Belohnung sind Rechnungen auf Vektoren der Länge *N* (Anzahl der
Autos), Kollisionen auf *Gruppen × G × G*. Damit kostet ein Auto mehr fast nichts, solange die GPU
nicht ausgelastet ist. Während des Sammelns gibt es keine Synchronisation zwischen CPU und GPU
(Statistik wird auf der GPU aufsummiert und erst nach dem Lernschritt gelesen).

## Modellordner

```
modelle/Max/
  config.json      Netzgröße, Trainingseinstellungen, Belohnung, Fortschritt, Bestzeiten
  ckpt.pt          Gewichte, Optimierer, Beobachtungs-Normierung, Belohnungsskalierung
  history.jsonl    eine Zeile pro Lernschritt
```

Ein Modell ist rund 4 MB groß (Größe „mittel“, mit Optimierer). Zum Weitergeben reicht es, den
Ordner zu kopieren. Ein Modell hängt an der Zahl der Sensorwerte (66); ändert man in
`racer/config.py` Strahlen, Gegnerzahl oder Vorausschau, passen alte Modelle nicht mehr und
werden mit einer Meldung abgelehnt.

Felder in `history.jsonl`:

| Feld | Bedeutung |
|---|---|
| `steps`, `upd` | Entscheidungen gesamt, Lernschritte |
| `sps`, `upd_s` | Entscheidungen pro Sekunde, Dauer des Lernschritts in s |
| `speed_kmh`, `m_per_crash`, `crash_per_km`, `hits_per_km`, `laps` | Fahrstatistik dieses Lernschritts |
| `reward` | Belohnung pro Entscheidung (ungeskaliert) |
| `pi_loss`, `v_loss`, `entropy`, `kl`, `clipfrac`, `std` | PPO-Kennzahlen |
| `best` | Bestzeiten je Strecke bis hierhin |

## Kommandozeile

Alle Befehle mit dem Python aus `.venv` aufrufen, z. B. `.venv\Scripts\python.exe cli.py modelle`.

```bash
python cli.py modelle                       # Modelle mit Fortschritt und Bestzeiten
python cli.py strecken                      # Strecken auflisten und prüfen

# neues Modell anlegen und 2 Stunden trainieren
python cli.py train --modell Max --neu --fahrzeuge 2048 --gruppe 4 --minuten 120

# weitertrainieren, nur auf zwei Strecken
python cli.py train --modell Max --strecken "Kurvenkönig,Stadtkurs"

# KI-Rennen ohne Grafik: Ergebnis, beste Runden, Wand- und Autokontakte
python cli.py test --modell Max --strecke Kurvenkönig --gegner 5 --runden 3

# Tempo der Simulation messen
python cli.py benchmark --fahrzeuge 4096
```

| Option bei `train` | Wirkung |
|---|---|
| `--modell NAME` | Modell (Pflicht) |
| `--neu`, `--netz klein\|mittel\|groß` | neu anlegen mit dieser Netzgröße |
| `--fahrzeuge`, `--gruppe` | wie in der Oberfläche |
| `--strecken "A,B"`, `--alle-strecken` | Trainingsstrecken |
| `--geraet auto\|cuda\|cpu`, `--lernrate` | wie in der Oberfläche |
| `--minuten` | nach dieser Zeit speichern und beenden (0 = bis `Strg+C`) |
| `--intervall` | Ausgabe alle n Sekunden |

Nicht angegebene Einstellungen kommen aus der `config.json` des Modells, also vom letzten Training.
`Strg+C` beendet sauber und speichert.

## Erweiterungsideen

| Idee | Ansatz |
|---|---|
| Windschatten | in `sim.py` bei `_substep` den Luftwiderstand abhängig vom Abstand zum Vordermann senken |
| Reifenverschleiß / Boxenstopps | weiterer Zustand pro Auto, der `grip` mindert, plus Sensorwert |
| Zufallsstrecken im Training | Strecken aus zufälligen Eckpunkten erzeugen (`tracks_builtin._poly`), alle paar Minuten tauschen; macht die KI noch vielseitiger |
| Geister-Auto | beste eigene Runde als Positionsliste speichern und im Zeitfahren mitzeichnen |
| Gegen eine ältere Version fahren | Modell kopieren, weitertrainieren und im Rennen zwei Modelle mischen |
| Split-Screen für zwei Spieler | zweite Kamera in `race_view.py`, zweiter Spieler-Index in `RaceSession` |
