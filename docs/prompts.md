# Entstehung des Projekts – die Prompts

Code und Dokumentation dieses Projekts sind im Dialog mit **Claude** (Anthropic, Modell Claude Opus 5.5)
entstanden, als Gegenstück zu [EigenGPT](https://github.com/Neon153/EigenGPT): dort ein Sprachmodell,
hier eine KI, die etwas steuert. Diese Seite hält fest, welche Prompts dazu geführt haben und was
dabei herauskam.

Die Prompts stehen hier **wörtlich**, einschließlich Tippfehlern, weil genau diese Formulierungen
zum Ergebnis geführt haben. Claudes Antworten sind nicht abgedruckt; ihr Ergebnis ist der Code und
die Dokumentation in diesem Projekt. Zu jedem Prompt steht außerdem, welche Entscheidungen Claude
getroffen hat, ohne dass sie verlangt waren. Diese Punkte sollte man kennen, wenn man den Code
verändert.

## Übersicht

| # | Datum | Prompt (Kurzform) | Ergebnis |
|---|---|---|---|
| 1 | 08.12.2026 | Autorenn-KI, die sich selbst das Fahren beibringt, Fahrzeugzahl einstellbar, Rennen gegen die KI, herausfordernde Strecke | vier Rückfragen von Claude |
| 2 | 08.12.2026 | Antworten auf die Rückfragen | das komplette Projekt |
| 3 | 08./09.12.2026 | Fragen zu Live-Modus, Fortschritt, mehreren Strecken, Meter pro Unfall, Überholbonus | Antworten; Erklärungen in die Doku übernommen |
| 4 | 09.12.2026 | Wohin auf GitHub, dann pushen | dieses Repository |

---

## 1. Die Idee

> Ich möchte nun passend zum LLM eine Ki die etwas steuern kann und durch versuchen sich selbst
> verbessert. Folgendes hab ich mir vorgestellt eine Autorenn Ki auf einer Rennstrecke, die sich
> selbst das Fahren bei bringt auf der Strecke. In den Optionen soll man sagen können wie viele
> Fahrzeuge gleichzeitig zum lernen eingesetzt werden sollen um einfach den Lernprozess zu
> beschleunigen. Gegen diese Ki soll es möglich sein, dann rennen zu fahren. Die Rennstrecke soll
> selbstverständlich herausfordernd sein. Bei fragen oder Unklarheiten frage nach

**Ergebnis:** Noch kein Code. Claude hat vier Punkte zurückgefragt, die das Projekt grundlegend
verändern würden und sich nicht aus dem Prompt ergaben.

## 2. Die Antworten auf die Rückfragen

Die Rückfragen kamen als Auswahl zum Anklicken. Gewählt wurde:

| Rückfrage | Antwort |
|---|---|
| Darstellung | **2D von oben (Empfohlen)** – Python mit pygame |
| Lernverfahren | **Reinforcement Learning (Empfohlen)** – PPO mit PyTorch auf der RTX 5060 Ti |
| Strecke | **Mehrere Strecken mit hoher Herausforderung + selbst zeichnen** |
| Kollisionen zwischen Autos | **Ja, mit Kollisionen** |

**Ergebnis:** das komplette Projekt: vektorisierte Simulation, PPO-Training, vier Strecken,
Strecken-Editor, Rennen gegen die KI, Oberfläche, Kommandozeile, Setup- und Startskripte für
Windows und Linux und diese Dokumentation.

**Entscheidungen von Claude:**
- **Simulation komplett in PyTorch** statt einer Physik-Bibliothek wie Box2D: Alle Autos werden als
  Vektoren gleichzeitig gerechnet, auf der GPU Tausende parallel. Training und Rennen nutzen
  dieselbe Physik, dadurch fährt die KI im Rennen genau so wie im Training.
- **Sensoren statt Bild:** Die KI bekommt 66 Zahlen (Abstandsstrahlen, Gegner, Fahrzustand,
  Streckenverlauf voraus) statt der Pixel. Das lernt um Größenordnungen schneller und funktioniert
  auf neuen Strecken. Siehe [So lernt die KI](ki.md#was-die-ki-sieht-66-sensorwerte).
- **Zusätzliche Einstellung „Autos pro Gruppe“:** Kollisionen verlangen, dass Autos sich eine
  Strecke teilen. Tausende Autos auf einer Strecke wären aber ein Stau. Deshalb gibt es neben den
  *Fahrzeugen gleichzeitig* Gruppen, die unabhängig voneinander fahren.
- **Unfall im Training = Neustart an derselben Stelle**, im Rennen dagegen Abprallen. So übt die KI
  die Stelle, an der sie gescheitert ist, und das Rennen bleibt spielbar.
- **Streckenverlauf voraus als Sensor**, wie ein Fahrer, der die Strecke kennt. Ohne ihn müsste die
  KI Bremspunkte bei 200 km/h aus 120 m Sichtweite ableiten.
- **Strecken als Eckpunkte mit Kurvenradius** für die eingebauten Strecken, Catmull-Rom-Spline für
  den Editor, dazu feste Prüfregeln (Breite, Radius, Abstand der Streckenteile).
- **Faire KI:** gleiche Physik wie der Spieler, kein Gummiband-Effekt. Die KI-Stärke senkt nur die
  Motorleistung, das gelernte Fahrverhalten bleibt.
- **Runden zählen nur sauber**, also ohne Unfall oder Zurücksetzen. Sonst würde Abkürzen über einen
  Neustart belohnt.
- **pygame-ce** statt des klassischen pygame (aktiv gepflegt, aktuelle SDL-Version), eigene
  Widgets statt einer GUI-Bibliothek.
- **Training als Generator** im selben Thread wie das Fenster statt mit Threads; die Statistik wird
  auf der GPU gesammelt, damit die GPU nicht nach jedem Schritt auf die CPU warten muss.
- **Kein vortrainiertes Modell im Projekt:** Die KI soll sich das Fahren auf deinem PC selbst
  beibringen; `modelle/` ist leer.

**Wie die Vorgabe hinterfragt wurde:**
- *„wie viele Fahrzeuge gleichzeitig … um einfach den Lernprozess zu beschleunigen“*: stimmt, aber
  nicht beliebig. Auf der GPU kosten zusätzliche Autos fast nichts, bis die Karte ausgelastet ist;
  auf der CPU wird jeder Schritt entsprechend langsamer. Und mehr Autos liefern mehr Daten pro
  Lernschritt, nicht mehr Lernschritte. Deshalb gibt es [Empfehlungen für GPU und CPU](training.md#gute-werte),
  und `check_gpu.py` misst, ab wann deine Karte nicht mehr schneller wird.
- *„herausfordernd“*: Eine Strecke kann so schwer sein, dass sie gar nicht fahrbar ist (Kurvenradius
  kleiner als die halbe Fahrbahnbreite, Fahrbahnen, die sich berühren). Die Herausforderung kommt
  deshalb aus Bremspunkten, Haarnadeln am Ende langer Geraden, Schikanen und Mauern ohne
  Auslaufzone. Ob alle vier Strecken fahrbar sind, wurde mit einem einfachen programmierten Fahrer
  geprüft, der jede Strecke viermal ohne Unfall umrundet hat. Der Editor lässt nur fahrbare
  Strecken speichern.
- *„durch versuchen sich selbst verbessert“*: Es gibt keine versteckte Ideallinie und keinen Lehrer.
  Der programmierte Vergleichsfahrer dient nur zum Testen und wird im Training nicht benutzt.
- *„mit Kollisionen“*: Im Training ist eine Mauer ein Unfall, im Rennen nicht. Das ist eine bewusste
  Abweichung: Die KI soll lernen, dass Mauern tabu sind; der Spieler soll nach einem Fehler
  weiterfahren können.

**Prüfung:** In Claudes Umgebung gab es keine GPU (2 CPU-Kerne). Getestet wurde:
- die Physik mit dem programmierten Vergleichsfahrer auf allen vier Strecken (vier Runden je Strecke
  ohne Unfall, Rundenzeiten bis auf 0,2 s gleich)
- die Sensorstrahlen gegen eine Brute-Force-Messung (mittlere Abweichung 0,65 m)
- zwei PPO-Trainings auf der CPU, 30 und weitere 28 Minuten, mit allen vier Strecken und
  Vierergruppen; danach Rennen KI gegen KI ohne Grafik ([Ergebnisse](leistung-und-grenzen.md))
- alle Bildschirme mit unsichtbarem Fenster, automatisch gesteuert und fotografiert (die
  Screenshots in dieser Doku), einschließlich Freihand-Zeichnen im Editor, Laden, Pause,
  Zieleinlauf
- die Kommandozeile und das Laden der Modelle mit `weights_only=True`

**Dabei gefundene und vor der Auslieferung behobene Fehler:**
- Die ersten Strecken waren zu harmlos: Ein Spline durch wenige Punkte rundet jede Ecke ab. Neu
  gebaut aus Eckpunkten mit festem Kurvenradius.
- In den Serpentinen passten die Radien zweier Ecken nicht auf die Kante dazwischen (Fehlermeldung
  beim Bau); die Abfahrt wurde neu angelegt.
- Das Vorzeichen der Strafe für Autoberührungen war vertauscht: Die KI wäre für Rempeln
  **belohnt** worden. Vor dem ersten Lerntest beim Durchsehen gefunden.
- Die Sensorstrahlen waren bei flachem Winkel zur Mauer bis zu 20 m zu kurz (zu wenige
  Sphere-Tracing-Schritte). Gegen eine Referenz gemessen und auf 36 Schritte erhöht.
- Die Episodenlänge von 90 s war kürzer als Anfahrt plus eine ganze Runde, es entstanden nie
  Rundenzeiten. Jetzt 240 s.
- Die Streckenprüfung dauerte 0,4–0,8 s (jeder Punkt gegen jeden). Jetzt grob mit jedem vierten
  Punkt und nur an Verdachtsstellen genau: 40–180 ms, flüssig im Editor.
- Oberfläche: Ereignisse wurden vor dem ersten Layout verarbeitet (Absturz beim Öffnen des Editors),
  Freihand nutzte die globale statt der Ereignis-Mausposition, das Häkchen-Zeichen fehlt in
  manchen Schriften (jetzt gezeichnet).
- Pro Simulationsschritt gab es mehrere CPU-GPU-Synchronisationen (Statistik, boolesches Indizieren
  beim Neustart). Umgebaut, sodass beim Sammeln nicht synchronisiert wird.

**Erfahrungen:**
- Schon auf zwei CPU-Kernen fuhr die KI nach gut 4 Minuten saubere Runden auf allen vier Strecken.
  Nach knapp einer Stunde war sie im Rennen überall 5–10 % schneller als der programmierte
  Vergleichsfahrer, auch auf einer Strecke, die sie nie trainiert hatte. Der Engpass ist die
  Simulation, nicht das Netz.
- Im Pulk fuhren die KIs anfangs als „Perlenkette“ mit vielen Berührungen hintereinander her.
  Die Strafe für Berührungen wurde daraufhin von −0,04 auf −0,08 verdoppelt;
  [gemessene Wirkung](leistung-und-grenzen.md#rennen-ki-gegen-ki).

## 3. Fragen nach dem ersten Ausprobieren

> Was hat das Live 1x usw zu bedeuten

> Woran sehe ich wie gut die Ki mittlerweile ist

> Was passiert genau wenn ich alle 4 Strecken gleichzeitig lernen lasse, wird das ein großes Netz das
> alle 4 Strecken beherrscht?

> Was heißt Meter pro Unfall?

> Ist bei Belohnung bei Überholen, ein hörer wet also 2.0 besser also motiviert das die Ki mehr zu
> überholen oder was heißt das genau

**Ergebnis:** Antworten im Chat, kein neuer Code. Weil die Fragen zeigten, dass die Doku hier zu knapp
war, stehen die Erklärungen jetzt in [Training](training.md): Live-Modus gegen Turbo, woran man die
Qualität der KI erkennt (mit Vergleichszeiten), ein Netz für alle Strecken, die Obergrenze von
*Meter pro Unfall* und das Abwägen der Belohnungen.

**Wie die Vorgabe hinterfragt wurde:**
- *„ein höherer Wert also 2.0 besser?“*: Höher heißt nicht besser, entscheidend ist das Verhältnis
  zu den anderen Belohnungen. Mit Überholen 2,0 und der Standard-Berührungsstrafe lohnt sich
  Vorbeidrücken und sogar das Abdrängen in die Mauer. Für faires Überholen müssen beide Werte
  gemeinsam steigen. Das ist aus den Zahlen abgeleitet, nicht gemessen.
- *„ein großes Netz, das alle 4 Strecken beherrscht?“*: Es bleibt dasselbe Netz in der gewählten
  Größe. Größer muss es nicht werden, weil es keine Strecke auswendig lernt, sondern Kurven fahren.
- *Meter pro Unfall*: Der Wert hat eine Obergrenze, die von der Fahrzeugzahl abhängt (ohne Unfall
  steht dort die ganze gefahrene Strecke). Werte sind daher nur bei gleicher Fahrzeugzahl vergleichbar.

## 4. Veröffentlichung auf GitHub

> Wo auf Github würdest du es pushen

> https://github.com/Neon153/EigenRacer
> Ich habs über die App erstellt also das Repo check mal kur ob alles passt und anschließend push es

**Ergebnis:** Dieses Repository. Vorher geprüft: öffentlich, leer, Standard-Branch `main`.

**Entscheidungen von Claude:**
- **Eigenes Repository** statt eines Unterordners in EigenGPT: andere Abhängigkeiten, eigene
  Installation und Doku. Die Verbindung stellen ein Link im README und diese Seite her.
- **Nicht im Repository:** trainierte Modelle (`modelle/`) und persönliche Rundenrekorde
  (`rekorde.json`), beide in der `.gitignore`. Das CPU-Testmodell aus der Entwicklung ist nicht
  dabei, die KI lernt auf dem eigenen Rechner.
- Vor dem Push wurde die Doku mit den Antworten aus Abschnitt 3 ergänzt und der `git clone`-Befehl
  eingetragen.

**Mögliche nächste Prompts:**
- „Hier ist die Ausgabe von check_gpu.py auf meiner RTX 5060 Ti – welche Fahrzeugzahl soll ich nehmen?“
- „Füge Windschatten hinzu, damit Überholen auf Geraden leichter wird“
- „Trainiere zusätzlich auf zufällig erzeugten Strecken“
- „Ein Geister-Auto meiner besten Runde im Zeitfahren“
- „Split-Screen für zwei Spieler“
