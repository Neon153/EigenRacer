# Leistung und Grenzen

## Gemessen auf der CPU

Alle Zahlen auf dieser Seite stammen aus Claudes Testumgebung: eine Cloud-VM mit **2 CPU-Kernen,
ohne GPU**. Trainiert wurde mit den [Standardwerten](training.md#gute-werte) für die CPU:
256 Autos in Vierergruppen, alle vier Strecken, Netz „mittel“. Erst 30 Minuten, dann mit der
verdoppelten Strafe für Berührungen (−0,08 statt −0,04) weitere 28 Minuten.

### Lernkurve

| Entscheidungen | Trainingszeit | Ø Tempo | Bestzeiten im Training (Hochgeschw. / Kurvenkönig / Stadtkurs / Serpentinen) |
|---|---|---|---|
| 0,25 Mio | 0,5 min | 60 km/h | – |
| 1,0 Mio | 2 min | 77 km/h | 1:50,4 / – / – / – |
| 2,0 Mio | 4,5 min | 91 km/h | 1:33,8 / 1:44,3 / 1:58,7 / – |
| 2,5 Mio | 5,5 min | 93 km/h | 1:28,3 / 1:41,1 / 1:51,0 / 2:38,9 |
| 5,0 Mio | 13 min | 99 km/h | 1:21,2 / 1:32,2 / 1:42,7 / 2:24,6 |
| 8,5 Mio | 30 min | 107 km/h | 1:16,5 / 1:27,0 / 1:36,6 / 2:12,1 |
| 21,4 Mio | 58 min | 105 km/h | 1:14,7 / 1:24,7 / 1:33,6 / 2:04,8 |

Die Trainingszeiten sind Wanduhrzeit; zeitweise liefen parallel Oberflächentests, die echte Zeit
auf einer freien CPU ist also eher kürzer. Das Ø Tempo ist der Schnitt **aller** Autos inklusive Neustarts aus dem Stand und Gedränge in den
Gruppen, daher deutlich unter dem Tempo einer schnellen Runde. Die Bestzeiten im Training sind die
schnellsten von Tausenden Runden mit Zufallsstreuung.

### Rundenzeiten im Rennen

Ein KI-Auto allein, ohne Streuung, beste von drei Runden (`cli.py test`), verglichen mit einem
einfachen programmierten Fahrer (Zielpunkt auf der Mittellinie, Tempo aus der Kurvenkrümmung voraus
mit 85 % der Haftgrenze). Der programmierte Fahrer dient nur als Maßstab und hat mit dem Training
nichts zu tun.

| Strecke | Programmierter Fahrer | KI nach 8,5 Mio | KI nach 21,4 Mio |
|---|---|---|---|
| Kurvenkönig | 1:37,0 | 1:29,8 | 1:27,9 |
| Hochgeschwindigkeitsring | 1:24,7 | – | 1:19,6 |
| Stadtkurs | 1:44,8 | 1:35,8 ¹ | 1:35,1 |
| Serpentinen | 2:22,8 | – | 2:10,6 |
| **Testkurs (nie trainiert)** | 1:00,0 | – | 0:56,9 |

¹ im Rennen mit sechs Autos gemessen

Die KI ist überall 5–10 % schneller als der programmierte Fahrer, fährt ohne Wandkontakt und
kommt auch auf einer Strecke zurecht, die sie im Training nie gesehen hat (der Testkurs aus dem
[Editor-Screenshot](strecken.md#der-editor), 1,8 km). Im Rennen ohne Streuung ist sie 1–6 s langsamer
als ihre Trainings-Bestzeit; die ist eben die schnellste aus Tausenden Versuchen.

### Rennen KI gegen KI

Sechs KI-Autos, zwei Runden, stehender Start (`cli.py test --gegner 6 --runden 2`), Modell nach
21,4 Mio Entscheidungen:

| Strecke | Sieger startete von | Abstand Erster–Letzter | Autokontakte je Auto | Wandkontakte je Auto |
|---|---|---|---|---|
| Kurvenkönig | Platz 3 | 6,8 s | 14–92 | 0–7 |
| Stadtkurs | Platz 3 | 2,8 s | 53–115 | 1–14 |

*Kontakte* zählen Physikschritte (1/60 s) mit einem Stoß über 1 m/s; 60 Kontakte entsprechen also
etwa einer Sekunde Berührung in zwei Runden. Die Reihenfolge ändert sich im Rennen, es wird also
überholt. Die Autos fahren aber eng im Pulk und berühren sich oft; Wandkontakte entstehen fast nur,
wenn ein Auto von einem anderen in die Mauer geschoben wird. Die verdoppelte Strafe für Berührungen
hat in diesen kurzen Tests **keine messbare Verbesserung** gebracht (nach 8,5 Mio auf dem Stadtkurs:
6–97 Autokontakte, 0–2 Wandkontakte). Dafür braucht es vermutlich deutlich mehr Training, also die GPU.

### Tempo

| Messung | 2 CPU-Kerne |
|---|---|
| Simulation allein, 64 Autos | 9 900 Entscheidungen/s |
| Simulation allein, 256 Autos | 21 000 Entscheidungen/s |
| Simulation allein, 1024 Autos | 37 000 Entscheidungen/s |
| Training (Simulation + Lernen), 256 Autos | 7 000–9 000 Entscheidungen/s |
| Rennen mit 6 Autos | rund 2,7 ms pro Physikschritt, also 6-mal schneller als Echtzeit |

## Auf der RTX 5060 Ti

**Noch nicht gemessen.** Was sich sicher sagen lässt: Jeder Simulationsschritt besteht aus einer
festen Zahl kleiner GPU-Operationen (einige Hundert), egal wie viele Autos fahren. Bis zu einigen
Tausend Autos ist die Karte damit nicht ausgelastet, die Zeit pro Schritt bleibt fast gleich und die
Entscheidungen pro Sekunde steigen fast proportional zur Fahrzeugzahl. Auf der CPU dagegen wächst
die Zeit pro Schritt mit jedem Auto. Deshalb ist der Vorsprung der GPU bei 2048 Autos ein
Vielfaches dessen bei 256.

`check_gpu.py` misst das Simulationstempo für 256, 1024 und 4096 Autos. Wenn 4096 kaum schneller ist
als 1024, ist die Karte ausgelastet, und mehr Fahrzeuge bringen nichts mehr. Die Zahl
*Tempo der Simulation* in der Trainingsansicht zeigt den echten Wert inklusive Lernen.

Speicher ist kein Engpass: Simulation, Rollout-Speicher und Netz brauchen bei 4096 Autos zusammen
deutlich unter 1 GB VRAM, dazu kommt der Grundbedarf von CUDA (einige Hundert MB).

## Grenzen

| Grenze | Erklärung |
|---|---|
| **Fahrphysik ist arcadig** | Einspurmodell mit Haftgrenze, ohne Gewichtsverlagerung, Reifentemperatur, Schaden, Windschatten oder Aerodynamik. Reicht für spannende Rennen, ist aber keine Simulation. |
| **Die KI kennt die Strecke** | Sie bekommt den Streckenverlauf bis 120 m voraus als Zahlen. Ein menschlicher Fahrer sieht das auf dem Bildschirm auch, die KI muss es aber nicht erst erkennen. |
| **Pulkverhalten** | Die KI überholt, fährt im Pulk aber eng und rempelt (siehe oben). Mehr Training mit Gruppen und eine höhere Berührungsstrafe sollten helfen; gemessen ist das noch nicht. |
| **Gegen dich** | Die KI hat im Training nur gegen ihresgleichen gefahren. Wer sehr anders fährt (z. B. absichtlich bremst oder rammt), bringt sie eher aus dem Konzept. |
| **Tastatur gegen KI** | Bei 100 % ist die KI schneller als ein einfacher programmierter Fahrer; mit Tastatur hat man es schwer. Dafür gibt es die KI-Stärke. |
| **Keine Kreuzungen** | Strecken sind einfache Rundkurse ohne Brücken; eine Acht geht nicht. |
| **Ein Modell pro Rennen** | Alle KI-Autos eines Rennens benutzen dasselbe Modell. |
| **Oberfläche während Turbo** | Das Training läuft im Fenster-Thread; im Turbo-Modus wird das Bild nur etwa zehnmal pro Sekunde erneuert. |
| **Nicht getestet** | Gamepads, Vollbild unter Windows, Training auf der GPU. |
