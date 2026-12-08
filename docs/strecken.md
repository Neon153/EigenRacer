# Strecken und Editor

## Die vier eingebauten Strecken

![Die vier eingebauten Strecken](images/strecken.png)

| Strecke | Länge | Breite | Engster Radius | Charakter |
|---|---|---|---|---|
| **Kurvenkönig** | 2,72 km | 11–14 m | 8 m | Grand-Prix-Kurs: 600-m-Gerade in eine Haarnadel, schnelle S-Kurven, enge Schikane, Doppel-Haarnadel. Bestraft spätes Bremsen. |
| **Serpentinen** | 3,96 km | 10 m | 11 m | Schmale Bergstraße mit sechs Haarnadeln, Wechselkurven auf jeder Ebene und kurvigem Rückweg. Kaum eine Stelle für Vollgas. |
| **Hochgeschwindigkeitsring** | 2,71 km | 12–16 m | 11 m | Breiter, sehr schneller Ring: 700-m-Gerade in eine enge Haarnadel, schnelle Schikanen, eine Schikane mitten auf der Gegengeraden. |
| **Stadtkurs** | 2,67 km | 10–11 m | 9 m | Enger Straßenkurs zwischen Häuserblocks: rechtwinklige Ecken, eine Haarnadel am Hafen und ein schneller Knick. Mauern direkt am Fahrbahnrand. |

Zum Vergleich: Ein Auto ist 2 m breit, eine Haarnadel mit 8–11 m Radius geht nur mit etwa
40–50 km/h, und am Ende der 600- bis 700-m-Geraden fährt man rund 200 km/h. Von 200 auf 45 km/h
braucht das Auto knapp 100 m Bremsweg; der Bremspunkt muss also auf wenige Meter genau sitzen. Überall stehen Mauern direkt neben der Fahrbahn, es gibt keine Auslaufzonen.

Die eingebauten Strecken sind in `racer/tracks_builtin.py` als Eckpunkte mit Kurvenradius definiert
und liegen zusätzlich als JSON in `strecken/`. Fehlt eine dieser Dateien, wird sie beim nächsten Start
neu angelegt. Im Editor lassen sie sich laden und **unter neuem Namen** abwandeln, aber nicht
überschreiben oder löschen.

## Der Editor

![Strecken-Editor](images/8_editor.png)

### Zeichnen

| Werkzeug | Bedienung |
|---|---|
| **Punkte** | Linksklick ins Leere setzt einen Punkt. Er wird an der passenden Stelle zwischen den zwei nächsten Punkten eingefügt, man kann also auch nachträglich Punkte in eine Gerade setzen. Punkt ziehen = verschieben, Rechtsklick oder `Entf` = löschen. |
| **Freihand** | Mit gedrückter Maustaste einen Rundkurs malen. Beim Loslassen wird er geschlossen und alle 20–50 m in Punkte umgewandelt, die man danach einzeln korrigieren kann. |

Die Strecke ist immer ein **geschlossener Rundkurs**: Der letzte Punkt wird mit dem ersten verbunden.
Durch die Punkte wird eine weiche Kurve gelegt (Catmull-Rom). Liegen Punkte eng zusammen, entstehen
enge Kurven; für eine Haarnadel braucht man drei bis vier Punkte dicht beieinander.

### Ansicht

Mausrad zoomt, rechte oder mittlere Maustaste (oder `Leertaste` + linke) verschiebt, `F` passt die
Strecke ins Bild. Das Raster hat 50-m-Kästchen, unten rechts steht der Maßstab.

### Eigenschaften

| Knopf / Taste | Wirkung |
|---|---|
| **Breite (Punkt)** | Breite am ausgewählten Punkt, 7 bis 30 m. Zwischen den Punkten geht die Breite weich über. Auch `[` und `]` oder `Shift` + Mausrad über einem Punkt. Ohne ausgewählten Punkt gilt der Wert für neue Punkte. |
| **Breite für alle** | setzt alle Punkte auf den eingestellten Wert |
| **Start hierher** | Start/Ziel an den ausgewählten Punkt. Der Startpunkt hat einen dicken Rand. |
| **Richtung umkehren** | die Strecke wird andersherum gefahren (Pfeile auf der Fahrbahn zeigen die Richtung) |
| **Glätten** | zieht jeden Punkt etwas zu seinen Nachbarn; entschärft zu enge Kurven |
| **Größer / Kleiner** | skaliert die ganze Strecke um 10 %, die Breiten bleiben |
| `Strg+Z` / `Strg+Y` | rückgängig / wiederholen |
| `Strg+S` | speichern |

### Prüfung

Rechts steht live, ob die Strecke **fahrbar** ist. Fehlerstellen blinken als roter Kreis in der Strecke.

![Editor mit Fehlerstelle](images/9_editor_fehler.png)

| Regel | Grund |
|---|---|
| mindestens 4 Punkte | sonst gibt es keine geschlossene Kurve |
| mindestens 400 m lang | kürzere Strecken sind für das Training zu kurz |
| Breite 7–30 m | schmaler passen keine zwei Autos nebeneinander |
| Kurvenradius ≥ halbe Breite + 1 m | sonst würde sich der Innenrand der Kurve überschlagen |
| zwei Streckenteile, die sich nahekommen, brauchen mindestens 6 m Abstand zwischen ihren Rändern | dort steht die Mauer; ohne Abstand würden sich Fahrbahnen berühren oder kreuzen |

Kreuzungen und Brücken gibt es nicht; eine Acht ist daher nicht möglich. Gespeichert wird nur eine
fahrbare Strecke.

### Speichern, laden, testen

| Knopf | Wirkung |
|---|---|
| **Speichern** | schreibt `strecken/NAME.json` (Umlaute im Dateinamen werden zu ae, oe, ue, ss). Gibt es den Namen schon, wird nachgefragt. |
| **Laden** | Liste aller Strecken mit Vorschau |
| **Neu** | leere Fläche |
| **Löschen** | löscht die geladene eigene Strecke |
| **Testfahrt** | speichert und startet ein Zeitfahren über 3 Runden; danach zurück in den Editor |
| **KI-Probefahrt** | speichert und lässt das zuletzt trainierte Modell mit 3 Autos fahren (zuschauen) |

Neue Strecken stehen sofort unter *KI trainieren* und *Rennen fahren* zur Auswahl.

## Tipps für schwere, aber faire Strecken

- **Lange Gerade in eine Haarnadel**: der härteste Test fürs Bremsen. Die Haarnadel mit 3–4 Punkten
  im Abstand von 15–20 m bauen.
- **Schikanen** aus zwei gegenläufigen Knicken direkt hintereinander verlangen saubere Linienwahl.
- **Wechselnde Breite**: eine Engstelle direkt nach einer breiten Kurve überrascht.
- **Wenig Platz zwischen Streckenteilen** (knapp über der 6-m-Regel) wirkt eng, ist aber fair, weil
  die Mauer dazwischen steht.
- Sehr viele enge Kurven hintereinander machen eine Strecke eher langsam als schwer. Abwechslung
  zwischen schnell und langsam ist schwieriger, weil die KI ständig ihr Tempo anpassen muss.

## Dateiformat

```json
{
 "format": "eigenracer-strecke-v1",
 "name": "Meine Strecke",
 "description": "",
 "points": [[120.0, 80.0, 12.0], [400.0, 80.0, 12.0], [420.0, 300.0, 10.0], [100.0, 320.0, 14.0]],
 "start": 0,
 "reverse": false,
 "builtin": false
}
```

| Feld | Bedeutung |
|---|---|
| `points` | Kontrollpunkte `[x, y, Breite]` in Metern; y zeigt nach unten |
| `start` | Index des Punkts, an dem Start/Ziel liegt |
| `reverse` | Fahrtrichtung umkehren |

Beim Laden wird daraus die Mittellinie (alle 1 m ein Punkt) berechnet und in zwei Raster mit
0,5 m Zellgröße „gebacken“: ein **Abstandsfeld** (wie weit ist die nächste Mauer?) für Sensoren
und Mauerkontakt und ein **Fortschrittsfeld** (wie weit entlang der Strecke liegt diese Stelle?)
für Fortschritt, Platzierung und Runden. Eine 3-km-Strecke ergibt rund 1,5 Mio. Zellen und ist in
unter einer Sekunde berechnet.
