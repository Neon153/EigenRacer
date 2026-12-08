# Bedienung

Das Spiel hat vier Bereiche: **KI trainieren**, **Rennen fahren**, **Strecken-Editor** und das
Hauptmenü. Am unteren Rand steht immer eine Hilfezeile; sie erklärt das Element unter der Maus.
`F11` schaltet in allen Bereichen auf Vollbild.

## Hauptmenü

![Hauptmenü](images/1_hauptmenue.png)

Im Hintergrund fährt das zuletzt trainierte Modell mit sechs Autos auf einer zufälligen Strecke.
Unten links steht, ob eine CUDA-GPU erkannt wurde. `Esc` beendet das Spiel.

## KI trainieren

![Training einrichten](images/2_training_einrichten.png)

1. **Links:** Modell wählen oder mit **Neu** anlegen. Doppelklick auf ein Modell startet sofort.
2. **Mitte:** Fahrzeuge gleichzeitig, Autos pro Gruppe, Episodenlänge, Rechengerät. Darunter die
   Aufteilung auf Gruppen und Strecken und der Stand des Modells mit seinen Bestzeiten.
3. **Rechts:** Strecken ankreuzen. Die Reiter *Lernverfahren* und *Belohnung* enthalten die
   Feineinstellungen; **Standardwerte** setzt sie zurück.
4. **Training starten.**

Alle Einstellungen sind in [Training](training.md) erklärt, mit Empfehlungen.

### Während des Trainings

| Übersicht im Turbo-Modus | Live-Ansicht mit Sensorstrahlen |
|---|---|
| ![Training im Turbo-Modus](images/3_training.png) | ![Live-Ansicht](images/4_training_live.png) |

Links fahren alle Autos der angezeigten Strecke; jede Gruppe hat eine Farbe. Rechts stehen
Kennzahlen, Bestzeiten und Lernkurven.

| Taste / Maus | Wirkung |
|---|---|
| `1`–`4` | Live 1×, 2×, 4×, 8× |
| `5` | Turbo |
| `Tab` | nächstes Auto verfolgen |
| Linksklick auf ein Auto | dieses Auto verfolgen |
| Mausrad / rechte Maustaste ziehen | zoomen / verschieben |
| `Bild↑` / `Bild↓` | andere Trainingsstrecke anzeigen |
| `Leertaste` | Pause |
| `Esc` | Beenden (speichert) |

## Rennen fahren

![Rennen einrichten](images/5_rennen_einrichten.png)

| Einstellung | Wirkung |
|---|---|
| **Strecke** | links in der Liste; rechts daneben Vorschau, Länge, engster Radius |
| **Modell** | gegen welches trainierte Modell du fährst. Darunter steht die Bestzeit der KI auf dieser Strecke aus dem Training, falls vorhanden. |
| **Modus** | *Rennen gegen KI*, *Zeitfahren (allein)* oder *KI gegen KI (zuschauen)* |
| **Gegner** | 1–9 KI-Autos |
| **KI-Stärke** | 50–100 %. Darunter hat die KI weniger Motorleistung (70 % bei 50 %). Sie fährt dieselbe gelernte Linie, kommt aber langsamer aus den Kurven und hat weniger Endgeschwindigkeit. |
| **Runden** | 1–20 |
| **Dein Startplatz** | Letzter, Zufällig oder Pole Position |

### Im Rennen

![Rennen](images/6_rennen.png)

Nach dem Startsignal (fünf rote Lichter, dann *LOS!*) geht es los. Oben links stehen Platz, Runde,
laufende, letzte und beste Rundenzeit, darunter die Rangliste mit Rückstand in Sekunden. Oben rechts
die Minikarte, unten rechts der Tacho. Bei falscher Richtung erscheint eine Warnung.

| Taste | Gamepad | Wirkung |
|---|---|---|
| `↑` / `W` | rechter Trigger oder A | Gas |
| `↓` / `S` / `Leertaste` | linker Trigger oder B | Bremse, im Stand rückwärts |
| `←` `→` / `A` `D` | linker Stick | lenken |
| `R` | Y | zurück auf die Mittellinie (die laufende Runde zählt dann nicht) |
| `C` | | Zoom: normal, weit, nah |
| `Tab` | | anderes Auto verfolgen (vor allem beim Zuschauen) |
| `Esc` | Start | Pause mit Weiter, Neustart, Rennmenü, Hauptmenü |

**Kollisionen sind echt:** Autos schieben und stoßen sich, Mauern bremsen ab. Rutscht ein Auto,
bleiben Reifenspuren auf dem Asphalt. Die KI kennt andere Autos aus dem Training mit Gruppen und
weicht aus oder überholt; ein Modell, das nur mit *Autos pro Gruppe = 1* trainiert wurde, kennt
keine Gegner. Bleibt ein KI-Auto 3 Sekunden hängen oder fährt falsch herum, wird es zurück auf die
Strecke gesetzt.

Tastatur-Lenkung ist digital: Das Lenkrad läuft in 0,25 s zum Anschlag, bei hohem Tempo ist der
Lenkwinkel kleiner. In schnellen Kurven deshalb kurz tippen statt halten. Mit einem Gamepad lenkt
man stufenlos.

### Ergebnis

![Ergebnis](images/7_ergebnis.png)

Sobald du im Ziel bist (beim Zuschauen: wenn alle im Ziel sind), erscheint das Ergebnis mit
Gesamtzeit bzw. Rückstand und bester Runde jedes Fahrers. Autos, die noch fahren, werden live
nachgetragen. `Enter` startet neu, `Esc` geht zurück ins Rennmenü.

Deine schnellste Runde je Strecke wird in `rekorde.json` gespeichert; im Zeitfahren steht der
Rekord neben der Bestzeit der KI.

## Strecken-Editor

![Strecken-Editor](images/8_editor.png)

Siehe [Strecken und Editor](strecken.md#der-editor).
