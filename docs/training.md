# Training

Trainiert wird unter **KI trainieren**. Links wählst du das Modell (oder legst ein neues an), in der
Mitte die Grundeinstellungen, rechts Strecken, Lernverfahren und Belohnung. **Training starten**
öffnet die Trainingsansicht. Ein Modell lernt immer da weiter, wo es aufgehört hat.

![Training einrichten](images/2_training_einrichten.png)

## Gute Werte

| Einstellung | RTX 5060 Ti | nur CPU |
|---|---|---|
| Netzgröße | mittel | mittel |
| Fahrzeuge gleichzeitig | 2048 | 256 |
| Autos pro Gruppe | 4 | 4 |
| Episodenlänge | 240 s | 240 s |
| Rechengerät | Automatisch | Automatisch |
| Strecken | alle vier | alle vier |
| Lernverfahren, Belohnung | Standardwerte | Standardwerte |

Mit diesen Werten auf der CPU (2 Kerne) fuhr die KI nach gut 4 Minuten auf allen vier Strecken
saubere Runden; nach knapp einer Stunde fuhr sie im Rennen überall 5–10 % schneller als ein
programmierter Vergleichsfahrer
([Messwerte](leistung-und-grenzen.md#gemessen-auf-der-cpu)). Auf der GPU sollte dieselbe Datenmenge
in einem Bruchteil der Zeit zusammenkommen; gemessen ist das noch nicht. Wie schnell deine Karte
simuliert, zeigt `check_gpu.py`.

Wie lange trainieren?

| Entscheidungen | Stand der KI (gemessen auf der CPU, 256 Autos in Vierergruppen, alle vier Strecken) |
|---|---|
| 0,25 Mio | gibt Gas, Ø 60 km/h, Unfall alle paar hundert Meter |
| 1 Mio | erste saubere Runde (Hochgeschwindigkeitsring), Unfall nur noch alle paar Kilometer |
| 2 Mio | saubere Runden auf allen vier Strecken, bremst vor Haarnadeln |
| 8,5 Mio | Trainings-Bestzeiten auf allen Strecken unter denen des Vergleichsfahrers |
| 21 Mio | auch im Rennen ohne Streuung überall 5–10 % schneller als der Vergleichsfahrer |
| darüber | Feinschliff: Rundenzeiten sinken langsamer. Ob die Berührungen im Pulk mit viel längerem Training zurückgehen, ist noch nicht gemessen. |

Die Zahl der Entscheidungen steht in der Trainingsansicht oben rechts. Länger trainieren schadet
nicht; es wird nur irgendwann kaum noch besser.

## Modell anlegen und verwalten

| Knopf | Wirkung |
|---|---|
| **Neu** | Neues, untrainiertes Modell. Die Netzgröße darüber gilt für dieses neue Modell und lässt sich später nicht mehr ändern. |
| **Kopieren** | Kopie mit allen Gewichten und dem Verlauf, z. B. um andere Belohnungen auszuprobieren, ohne das Original zu verändern |
| **Umbenennen**, **Löschen** | wie erwartet; Löschen entfernt den Ordner `modelle/NAME/` |

**Netzgröße:**

| Größe | Aufbau | Wann |
|---|---|---|
| klein | 128 × 2 | Experimente auf der CPU |
| mittel | 256 × 3 | Standard, reicht für alle Strecken |
| groß | 512 × 3 | lernt minimal feiner, rechnet länger pro Lernschritt; selten nötig |

## Grundeinstellungen

| Einstellung | Wirkung |
|---|---|
| **Fahrzeuge gleichzeitig** | So viele Autos fahren parallel und sammeln Erfahrung. Mehr Autos = mehr Erfahrung pro Sekunde, weil die GPU viele Autos fast so schnell rechnet wie wenige. Werte 1 bis 8192. |
| **Autos pro Gruppe** | Autos, die sich eine Strecke teilen, sich gegenseitig sehen und kollidieren können. 1 = jedes Auto allein (lernt nur Fahren). 4–6 = lernt auch Ausweichen und Überholen; nötig, damit die KI im Rennen mit dir umgehen kann. |
| **Episodenlänge** | Nach dieser Spielzeit wird eine Gruppe an zufälliger Stelle neu aufgestellt. Kürzer = mehr Startsituationen, länger = mehr ganze Runden (Rundenzeiten zählen erst ab der ersten Zieldurchfahrt). 240 s passt für Strecken bis 4 km. |
| **Rechengerät** | Automatisch nimmt die GPU, wenn PyTorch sie findet. |

Die Zusammenfassung darunter zeigt, wie sich die Autos auf Gruppen und Strecken verteilen. Gibt es
weniger Gruppen als Strecken, bleiben Strecken leer; das wird gelb markiert.

## Strecken

Auf allen markierten Strecken wird **gleichzeitig** trainiert, die Gruppen werden reihum verteilt
(2048 Autos in Vierergruppen = 512 Gruppen, bei vier Strecken 128 pro Strecke). Eigene Strecken aus
dem Editor erscheinen hier automatisch.

**Ein Netz für alle Strecken:** Es entsteht weder ein größeres Netz noch eins pro Strecke. Alle
Strecken trainieren dieselben Gewichte, jeder Lernschritt mischt die Erfahrungen aller Strecken. Das
geht, weil das Netz gar nicht weiß, auf welcher Strecke es fährt: Es sieht nur Abstände, Gegner,
den eigenen Zustand und den Verlauf voraus ([Sensoren](ki.md#was-die-ki-sieht-66-sensorwerte)). Es
lernt also „Kurve dieser Art in 44 m bei 190 km/h → jetzt bremsen“ und nicht eine Strecke
auswendig. Pro Strecke gibt es nur einen Teil der Daten, dafür hilft jede Haarnadel auf allen
Strecken, und die KI fährt auch auf neuen Strecken ([gemessen](leistung-und-grenzen.md#rundenzeiten-im-rennen)).
Die Verteilung ist gleichmäßig, nicht nach Schwierigkeit; wer eine Strecke gezielt verbessern will,
markiert eine Zeit lang nur sie und eine weitere.

### Eigene Strecke nachtrainieren

1. Strecke im Editor zeichnen und speichern.
2. Unter *KI trainieren* ein trainiertes Modell wählen (oder vorher **Kopieren**).
3. Die eigene Strecke **und** mindestens eine der eingebauten markieren. Nur die eigene allein geht
   auch, dann vergisst das Modell aber mit der Zeit die anderen etwas.
4. Trainieren, bis die Bestzeit auf der neuen Strecke kaum noch fällt. Mit einem gut trainierten
   Modell reichen oft wenige Minuten.

## Lernverfahren

Die Standardwerte funktionieren für alle Strecken. Ändern lohnt sich nur gezielt.

| Einstellung | Standard | Wirkung |
|---|---|---|
| **Lernrate** | 3·10⁻⁴ | Schrittweite beim Anpassen der Gewichte. Wird das Training instabil (Tempo bricht ein, Unfälle steigen wieder), auf 1·10⁻⁴ senken. Für den Feinschliff nach vielen Millionen Schritten ebenfalls 1·10⁻⁴. |
| **Rollout-Länge** | 64 | Entscheidungen pro Auto, bevor gelernt wird. × Fahrzeuge = Datenmenge pro Lernschritt (2048 × 64 = 131 072). |
| **Durchläufe (Epochs)** | 4 | Wie oft die gesammelten Daten pro Lernschritt genutzt werden |
| **Minibatches** | 8 | In so viele Teile werden die Daten pro Durchlauf aufgeteilt |
| **Weitsicht (Gamma)** | 0,995 | Wie stark spätere Belohnung zählt. 0,995 ≈ 10 s Vorausschau. Mit 0,99 bremst die KI vor langen Geraden-Ende-Haarnadeln schlechter. |
| **GAE Lambda** | 0,95 | Glättung der Vorteilsschätzung |
| **Clip** | 0,2 | Wie weit sich das Fahrverhalten pro Lernschritt höchstens ändern darf |
| **Entdeckerdrang (Entropie)** | 0,001 | Belohnt Streuung. Höher = probiert länger Neues aus, wird langsamer präzise. |
| **KL-Bremse** | 0,03 | Bricht einen Lernschritt ab, wenn sich das Verhalten zu stark ändert. 0 = aus. |

## Belohnung

| Einstellung | Standard | Wirkung |
|---|---|---|
| **Fortschritt pro Meter** | 0,1 | Hauptbelohnung |
| **Unfall (Wand)** | −10 | Höher (z. B. −20) = vorsichtiger, etwas langsamer |
| **Feststecken / Falschfahren** | −3 | Strafe nach 3 s Stillstand bzw. 2 s falscher Richtung |
| **Berührung anderer Autos** | −0,08 | pro m/s Stoßstärke. −0,15 bis −0,3 = fairere KI, die dir Platz lässt |
| **Überholen** | 0,5 | pro gewonnenem Platz in der Gruppe. Höher = aggressiver |
| **Zeitstrafe pro Entscheidung** | −0,005 | gegen Herumtrödeln |

Was die Belohnungen genau bewirken, steht in [So lernt die KI](ki.md#belohnung). Änderungen wirken ab
dem nächsten Trainingsstart und werden im Modell gespeichert.

### Belohnungen gegeneinander abwägen

Die KI vergleicht nur Zahlen. Entscheidend ist deshalb das Verhältnis, nicht der einzelne Wert. Bei
0,1 pro Meter Fortschritt gilt:

| Ereignis | Wert | entspricht |
|---|---|---|
| Überholen (Standard 0,5) | +0,5 | 5 m Fortschritt |
| Überholen auf 2,0 | +2,0 | 20 m Fortschritt |
| Berührung mit 5 m/s Stoß (Standard −0,08) | −0,4 | 4 m |
| Unfall | −10 | 100 m |

Ein höherer Überholbonus motiviert zum Überholen, aber genauso zum Verteidigen (ein verlorener Platz
kostet gleich viel). Bei **Überholen 2,0 und Berührung −0,08** lohnt sich Vorbeidrücken: Der Stoß
kostet 0,4–0,8, der Platz bringt 2,0. Auch andere in die Mauer zu schieben zahlt sich aus, weil das
Opfer aus dem Stand neu startet und alle vorbeifahren. Für mehr, aber faires Überholen beide Werte
zusammen erhöhen, z. B. **Überholen 1,0 und Berührung −0,2**. Dann kostet ein 5-m/s-Stoß 1,0, und
nur sauberes Überholen lohnt sich. Diese Abwägung folgt aus den Zahlen und ist nicht gemessen; zum
Ausprobieren das Modell vorher **kopieren** und danach mit `cli.py test` vergleichen.

## Die Trainingsansicht

![Training im Turbo-Modus](images/3_training.png)

| Bedienelement | Wirkung |
|---|---|
| **Turbo** | so schnell wie möglich; das Bild wird nur etwa zehnmal pro Sekunde aktualisiert |
| **Live 1× … 8×** | Spielzeit in 1- bis 8-facher Echtzeit, flüssig zum Zuschauen. Bei 1× trifft jedes Auto 20 Entscheidungen pro Sekunde wie im Rennen; nach 64 Entscheidungen (3,2 s) folgt ein Lernschritt. Gelernt wird also weiter, nur mit weniger Erfahrung pro Minute. Auf der CPU ist der Unterschied zu Turbo klein (256 Autos: 5 120/s bei 1× gegen 7 000–9 000/s), auf der GPU mit vielen Autos groß. |
| **Übersicht / Verfolgen** | ganze Strecke oder Kamera hinter einem Auto. Auto anklicken = verfolgen, `Tab` = nächstes Auto |
| **Sensoren** | zeigt beim verfolgten Auto die 15 Abstandsstrahlen (rot = Mauer nah, grün = frei) |
| **‹ Streckenname ›** | bei mehreren Strecken umschalten (auch `Bild↑`/`Bild↓`) |
| **Pause / Weiter** | hält Simulation und Lernen an (`Leertaste`) |
| **Speichern** | sofort speichern. Automatisch wird alle 5 Minuten und beim Beenden gespeichert. |
| **Beenden** | speichert und geht zurück |
| **Gegen KI fahren** | speichert und öffnet das Rennmenü mit diesem Modell |

Mausrad zoomt, rechte Maustaste zieht die Ansicht. Tasten `1`–`5` wählen das Tempo.

### Die Werte rechts

| Wert | Bedeutung | Gute Entwicklung |
|---|---|---|
| Entscheidungen gesamt | alle Fahrentscheidungen aller Autos seit dem Anlegen | steigt |
| Lernschritte | Anzahl PPO-Updates | steigt |
| Tempo der Simulation | Entscheidungen pro Sekunde inkl. Lernen | hängt von Gerät und Fahrzeugzahl ab |
| Gefahrene Strecke | Summe aller Autos | |
| Ø Tempo | Durchschnitt aller Autos im letzten Lernschritt (inkl. Neustarts aus dem Stand) | steigt von ~10 auf über 100 km/h |
| Meter pro Unfall | gefahrene Meter aller Autos im letzten Lernschritt ÷ Mauerkontakte darin (Autoberührungen und Feststecken zählen nicht) | steigt von ~50 m auf über 10 000 m |
| Berührungen pro km | Autokontakte | fällt |
| Bestzeiten | schnellste saubere Runde je Strecke; „neu!“ bei Verbesserung | fallen |

Die Kurven unten zeigen Ø Tempo, Meter pro Unfall, Belohnung pro Entscheidung und die Bestzeit der
angezeigten Strecke über die Entscheidungen. Dünne Linie = Rohwert, dicke = geglättet.

**Meter pro Unfall springt stark**, weil eine gute KI pro Lernschritt nur 0–2 Unfälle hat. Ohne
Unfall wird durch 1 geteilt, dann steht dort einfach die gesamte gefahrene Strecke des Lernschritts
(256 Autos: rund 23 000 m, 2048 Autos: rund 180 000 m). Werte daher nur bei gleicher Fahrzeugzahl
vergleichen; das Diagramm schneidet bei 50 000 m ab.

### Woran man sieht, wie gut die KI ist

Am direktesten an den **Bestzeiten**. Zum Einordnen die Werte aus dem CPU-Test (Hochgeschwindigkeitsring /
Kurvenkönig / Stadtkurs / Serpentinen):

| Stand | Bestzeiten im Training |
|---|---|
| programmierter Vergleichsfahrer | 1:24,7 / 1:37,0 / 1:44,8 / 2:22,8 |
| KI nach 2,5 Mio Entscheidungen | 1:28,3 / 1:41,1 / 1:51,0 / 2:38,9 |
| KI nach 21 Mio Entscheidungen | 1:14,7 / 1:24,7 / 1:33,6 / 2:04,8 |

Die Trainings-Bestzeiten sind die schnellsten aus Tausenden Runden mit Streuung; im Rennen fährt die
KI 1–6 s langsamer. Fertig ist ein Modell, wenn die Bestzeiten über längere Zeit kaum noch fallen.
Der ehrlichste Test ist ein Rennen: *KI gegen KI (zuschauen)*, *Zeitfahren* gegen die KI-Bestzeit oder
`python cli.py test --modell NAME --strecke Kurvenkönig --gegner 5 --runden 3`.

**Typischer Verlauf:** Erst steigt das Tempo schnell, weil die KI Gas geben lernt. Dann gibt es oft
eine Phase mit vielen Unfällen (zu schnell in die Kurven), danach steigen Meter pro Unfall steil an.
Die Bestzeiten erscheinen, sobald die ersten Autos eine ganze Runde ohne Unfall schaffen, und fallen
danach über lange Zeit langsam weiter.

**Wenn etwas schiefläuft:**

| Beobachtung | Abhilfe |
|---|---|
| Tempo bleibt nach 1 Mio Entscheidungen unter 30 km/h | Belohnung auf Standardwerte, Lernrate 3·10⁻⁴ |
| Tempo bricht nach gutem Verlauf ein, Unfälle steigen | Lernrate auf 1·10⁻⁴; falls vorher eine Kopie angelegt wurde, mit ihr weitermachen |
| Viele Berührungen im Rennen | *Berührung anderer Autos* auf −0,2, weitertrainieren |
| KI wird auf eigener Strecke nicht besser | Strecke im Editor prüfen (zu eng?), mehr Gruppen auf diese Strecke (nur sie markieren) |
| „Grafikspeicher voll“ | weniger Fahrzeuge gleichzeitig |

## Training pausieren und später weitermachen

**Pause** hält nur an. **Beenden** speichert Gewichte, Optimierer, Normierung und Verlauf. Beim
nächsten **Training starten** mit demselben Modell geht es nahtlos weiter, auch mit anderen
Einstellungen (mehr Fahrzeuge, andere Strecken, andere Belohnung). Wird das Fenster während des
Trainings geschlossen, wird ebenfalls gespeichert. Bei einem Absturz fehlen höchstens die letzten
5 Minuten.

Für lange Läufe ohne Fenster: [`cli.py train`](dateien-und-kommandozeile.md#kommandozeile).
