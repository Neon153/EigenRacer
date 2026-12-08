# So lernt die KI

EigenRacer benutzt **Reinforcement Learning** (bestärkendes Lernen): Niemand zeigt der KI, wie man
fährt. Sie probiert Lenk- und Gasbefehle aus, bekommt für Fortschritt Punkte und für Unfälle
Abzüge und verändert ihr neuronales Netz so, dass gute Entscheidungen wahrscheinlicher werden.
Das Verfahren heißt **PPO** (Proximal Policy Optimization) und ist in `racer/ppo.py` selbst
geschrieben, ohne RL-Bibliothek.

```mermaid
flowchart LR
    S["Simulation<br/>N Autos"] -- "66 Sensorwerte je Auto" --> P["Politik-Netz"]
    P -- "Lenkung, Gas/Bremse<br/>(mit Zufallsstreuung)" --> S
    S -- "Belohnung" --> B["Speicher<br/>64 Entscheidungen × N Autos"]
    P --> B
    B --> U["PPO-Lernschritt<br/>4 Durchläufe"]
    U -- "neue Gewichte" --> P
```

Eine Runde des Ablaufs:
1. Alle Autos fahren gleichzeitig **64 Entscheidungen** lang (3,2 s Spielzeit). Jede Entscheidung,
   ihre Sensorwerte, die Belohnung und die Einschätzung des Bewertungsnetzes werden gespeichert.
2. Für jede Entscheidung wird berechnet, ob sie **besser oder schlechter als erwartet** war
   (Vorteil, *advantage*).
3. Das Netz wird so verändert, dass bessere Entscheidungen wahrscheinlicher werden, aber nur ein
   kleines Stück auf einmal (das „proximal“ in PPO). Dann geht es mit Schritt 1 weiter.

## Was die KI sieht: 66 Sensorwerte

Die KI sieht **kein Bild**, sondern Zahlen, die ein Fahrer spürt oder abschätzt. Damit kann ein
trainiertes Modell auch auf Strecken fahren, die es nie gesehen hat.

| Gruppe | Anzahl | Inhalt |
|---|---|---|
| Abstandsstrahlen | 15 | Entfernung bis zur Mauer in den Richtungen −90°, −60°, −40°, −25°, −15°, −8°, −3°, 0° und spiegelbildlich, Reichweite 120 m |
| Gegner | 3 × 7 | die drei nächsten Autos im Umkreis von 50 m: Position und Geschwindigkeit relativ zum eigenen Auto (längs und quer), Ausrichtung (sin, cos), „vorhanden“ |
| Eigener Zustand | 9 | Tempo längs, Rutschen quer, Drehrate, aktueller Lenkeinschlag, Gas/Bremse, Winkel zur Fahrtrichtung der Strecke (sin, cos), seitliche Position auf der Fahrbahn, Fahrbahnbreite |
| Streckenverlauf | 7 × 3 | Richtung (sin, cos) und Breite der Strecke 8, 16, 28, 44, 64, 90 und 120 m voraus |

Die Strahlen werden per *Sphere Tracing* in einem vorberechneten Abstandsfeld der Strecke verfolgt
(Raster 0,5 m). Im Training kann man sie für das verfolgte Auto einblenden (Knopf *Sensoren*).
Der **Streckenverlauf voraus** entspricht dem, was ein Fahrer von der Strecke weiß, nachdem er sie
einmal gesehen hat: wo die nächste Kurve kommt und wie eng sie ist. Ohne ihn müsste die KI
Bremspunkte allein aus den Strahlen ableiten, die bei 120 m enden; bei 200 km/h sind das gut
zwei Sekunden.

Alle Werte laufen durch eine **laufende Normierung** (Mittelwert/Streuung über alles bisher
Gesehene), die im Modell mitgespeichert wird.

## Was die KI tut: 2 Aktionen

| Aktion | Bereich | Bedeutung |
|---|---|---|
| Lenkung | −1 … +1 | voller Einschlag links … rechts; das Lenkrad folgt mit 4 pro Sekunde (Anschlag zu Anschlag in 0,5 s) |
| Gas/Bremse | −1 … +1 | positiv Gas, negativ Bremse; im Stand rückwärts |

Die KI entscheidet **20-mal pro Sekunde** (alle 3 Physikschritte). Im Training wird um ihre Wahl
herum gestreut (Normalverteilung), damit sie Neues ausprobiert. Die Streuung ist selbst ein
gelernter Wert und wird mit der Zeit kleiner (Kurve *std* in `history.jsonl`). Im Rennen fährt die
KI ohne Streuung, also immer ihre beste Schätzung.

## Belohnung

| Ereignis | Standard | Warum |
|---|---|---|
| Fortschritt | +0,1 pro Meter | Hauptziel. Gemessen entlang der Mittellinie, Abkürzen bringt nichts, Rückwärtsfahren kostet. |
| Wandkontakt | −10 | Im Training ist jeder Mauerkontakt ein Unfall. Das Auto wird danach **an derselben Stelle** auf die Mittellinie gesetzt und startet aus dem Stand. |
| Feststecken / Falschfahren | −3 | 3 s fast Stillstand oder 2 s gegen die Fahrtrichtung, danach ebenfalls Neustart an der Stelle |
| Berührung anderer Autos | −0,08 pro m/s | Stärke des Stoßes. Höher = vorsichtigere, fairere KI |
| Überholen | +0,5 pro Platz | innerhalb der Trainingsgruppe; überholt werden kostet genauso viel |
| Zeit | −0,005 pro Entscheidung | macht Herumstehen unattraktiv |

Warum Neustart an derselben Stelle? Würde ein Unfall das Auto an den Start zurückschicken, sähe die
KI die schweren Stellen kaum, weil sie dort immer wieder herausfliegt. So übt sie genau die Kurve,
an der sie gescheitert ist. Der Stillstand danach kostet Zeit und damit Fortschritt, deshalb lohnt
sich ein Unfall nie.

Die Belohnungen sind unter *KI trainieren → Belohnung* einstellbar.

## Das Netz

Zwei getrennte Netze mit gleichem Aufbau (Standard „mittel“: 3 Schichten mit je 256 Neuronen, tanh):

- **Politik (Actor):** 66 Sensorwerte → Mittelwert für Lenkung und Gas/Bremse
- **Bewertung (Critic):** 66 Sensorwerte → erwartete zukünftige Belohnung aus dieser Lage

Zusammen rund 300 000 Parameter. Das ist winzig im Vergleich zu einem Sprachmodell; die Rechenzeit
steckt fast vollständig in der Simulation.

| Größe | Neuronen × Schichten | Parameter |
|---|---|---|
| klein | 128 × 2 | 51 000 |
| mittel | 256 × 3 | 298 000 |
| groß | 512 × 3 | 1,1 Mio |

## PPO im Detail

| Baustein | Umsetzung |
|---|---|
| Vorteilsschätzung | GAE mit γ = 0,995 und λ = 0,95. γ = 0,995 heißt: Belohnung in 10 s zählt noch etwa 37 %. Das reicht, um vor einer Haarnadel am Ende einer langen Geraden rechtzeitig zu bremsen. |
| Ziel | geclippte Wahrscheinlichkeitsquote (ε = 0,2) |
| Optimierer | Adam, Lernrate 3·10⁻⁴, Gradienten-Clipping bei 0,5 |
| Daten pro Lernschritt | 64 Entscheidungen × alle Autos, 4 Durchläufe, 8 Minibatches |
| KL-Bremse | Bricht den Lernschritt ab, wenn sich die Politik um mehr als 1,5 × 0,03 (KL) verändert hat |
| Belohnungsskalierung | Belohnungen werden durch die laufende Streuung der Rendite geteilt (stabilisiert die Bewertung) |
| Episodenende | Nach 240 s Spielzeit wird eine Gruppe an zufälliger Stelle neu aufgestellt. Das Zeitende ist kein „Unfall“; der Wert der Lage wird weitergeschätzt (*bootstrapping*), sonst lernt die KI, kurz vor Schluss sei alles egal. |

## Gruppen: Lernen mit Gegnern

Die *Fahrzeuge gleichzeitig* werden in **Gruppen** aufgeteilt. Autos einer Gruppe fahren auf derselben
Strecke, sehen sich gegenseitig in den Gegner-Sensoren und können kollidieren. Verschiedene Gruppen
fahren unabhängig voneinander, auch wenn sie auf derselben Strecke liegen.

Beispiel: 2048 Fahrzeuge, 4 pro Gruppe → 512 Gruppen; bei 4 ausgewählten Strecken fahren auf jeder
128 Gruppen. Eine neue Episode beginnt mit einer Startaufstellung (versetzt in zwei Reihen) an
zufälliger Stelle der Strecke, damit die KI auch Positionskämpfe mitten im Rennen kennenlernt.

Mit *Autos pro Gruppe = 1* gibt es keine Gegner. Das Lernen des reinen Fahrens geht dann etwas
schneller, aber die KI kennt keine anderen Autos und fährt im Rennen in dich hinein.

## Fahrphysik

Alle Autos, auch deins, haben dieselbe Physik (`racer/config.py`, `CarParams`):

| Größe | Wert |
|---|---|
| Physik | 60 Schritte pro Sekunde |
| Auto | 4,4 × 2,0 m, Radstand 2,6 m |
| Höchstgeschwindigkeit | ≈ 205 km/h (Motorkraft nimmt quadratisch zur Endgeschwindigkeit ab, dazu Roll- und Luftwiderstand) |
| Beschleunigung | 9 m/s² aus dem Stand, 0–100 km/h in rund 3,5 s |
| Bremse | 15 m/s² (1,5 g) |
| Haftung quer | 15 m/s² (1,5 g); beim gleichzeitigen Bremsen oder Beschleunigen weniger (Reibkreis) |
| Lenkung | max. 32°, bei hohem Tempo kleiner (bei 80 km/h noch etwa die Hälfte) |

Das Modell ist ein Einspurmodell: Die Lenkung bestimmt die Drehrate, die Haftung begrenzt sie.
Ist die Kurve zu schnell, rutscht das Auto seitlich weg und verliert dabei Tempo; im Rennen
hinterlässt das Reifenspuren.

**Kollisionen:** Jedes Auto besteht für die Kollision aus zwei Kreisen (vorn und hinten). Berühren
sich zwei Autos, werden sie auseinandergeschoben und bekommen einen Stoß (Restitution 0,25), bei
seitlichem Treffer auch eine leichte Drehung. **Mauern:** Im Training ist ein Mauerkontakt ein
Unfall; im Rennen prallt das Auto ab und verliert dabei Tempo (Restitution 0,25, Reibung).

## Fortschritt und Runden

Jede Rasterzelle der Strecke kennt ihre Position entlang der Mittellinie. Daraus ergeben sich
Fortschritt, Platzierung und Rundenzeiten. Eine Runde zählt nur, wenn sie **sauber** war: ohne
Unfall, Neustart oder Zurücksetzen dazwischen. Die Bestzeit im Training ist die schnellste aus
Tausenden Runden mit Streuung; im Rennen fährt die KI ohne Streuung sehr gleichmäßig, aber 1–6 s
langsamer als diese Bestzeit ([Messwerte](leistung-und-grenzen.md#rundenzeiten-im-rennen)).

## Warum die KI auch neue Strecken fahren kann

Weil sie nur relative Größen sieht (Abstände, Winkel, Verlauf voraus), lernt sie *Kurven fahren*
und nicht *diese Strecke auswendig*. Training auf mehreren Strecken gleichzeitig verstärkt das.
Auf einer selbst gezeichneten Strecke fährt ein gut trainiertes Modell deshalb meist sofort
brauchbar; schnell wird es, wenn man es dort eine Weile weitertrainiert
(siehe [Training](training.md#eigene-strecke-nachtrainieren)).
