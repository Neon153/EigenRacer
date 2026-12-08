# Fehlersuche

| Problem | Ursache und Lösung |
|---|---|
| `setup_windows.bat`: *Python nicht gefunden* | Python von python.org installieren und „Add python.exe to PATH“ anhaken. Danach ein **neues** Konsolenfenster öffnen. |
| `pygame-ce` lässt sich nicht installieren | Für die Python-Version gibt es noch kein fertiges Paket (z. B. ganz neues Python). Python 3.12 oder 3.13 nehmen, `.venv` löschen, Setup erneut starten. |
| Unten steht *Keine CUDA-GPU gefunden* | PyTorch ohne CUDA installiert oder Treiber zu alt. `check_gpu.py` ausführen; steht beim Versionsstring kein `+cu128`/`+cu130`: `.venv\Scripts\python.exe -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128`. Siehe [Installation](installation.md#pytorch-für-die-rtx-50er-serie). |
| *no kernel image is available* / *sm_120 is not compatible* | PyTorch-Build ohne Blackwell-Unterstützung, wie oben neu installieren. |
| *Training abgebrochen: Grafikspeicher voll* | Weniger *Fahrzeuge gleichzeitig* oder kleinere Rollout-Länge. Mit 16 GB sollten mehrere Tausend Autos passen. |
| Training sehr langsam | Rechengerät auf GPU? Turbo statt Live? Bei mehreren Tausend Autos auf der CPU ist ein Lernschritt sehr lang – auf der CPU 128–256 nehmen. |
| Das Fenster reagiert während des Trainings träge | Im Turbo-Modus wird das Bild nur etwa zehnmal pro Sekunde erneuert, das ist gewollt. Live-Modus oder Pause wählen, um flüssig zu schauen. |
| *Modell erwartet N Sensorwerte, diese Version liefert 66* | Das Modell stammt aus einer Version mit anderen Sensoren. Neues Modell anlegen. |
| Die KI fährt im Rennen in mich hinein | Modell mit *Autos pro Gruppe* ≥ 4 trainieren; *Berührung anderer Autos* stärker bestrafen (z. B. −0,2) und weitertrainieren. |
| Die KI fährt auf meiner Strecke schlecht | Auf dieser Strecke nachtrainieren, siehe [Training](training.md#eigene-strecke-nachtrainieren). |
| KI-Autos stehen nach dem Start herum | Das Modell ist noch untrainiert (0 Schritte) oder nur sehr kurz trainiert. |
| Editor: *Streckenteile liegen zu dicht beieinander* | Die markierte Stelle auseinanderziehen oder die Strecke mit **Größer** skalieren. Zwischen den Rändern müssen 6 m Platz für die Mauer sein. |
| Editor: *Kurve zu eng für die Breite* | Punkte an der markierten Stelle auseinanderziehen, **Glätten** oder dort die Breite verringern. |
| Editor: eingebaute Strecke lässt sich nicht speichern | Eingebaute Strecken sind geschützt, unter neuem Namen speichern. |
| Gamepad wird nicht erkannt | Vor dem Start anschließen. Unterstützt wird die SDL-Standardbelegung (Xbox-kompatibel); andere Controller können vertauschte Achsen haben. |
| Fenster zu groß oder zu klein | Das Fenster ist frei skalierbar; `F11` = Vollbild. Bei Windows-Skalierung über 100 % ist die Schrift kleiner, aber scharf. |
| Fehlermeldung unten im Fenster | Die vollständige Meldung steht im Konsolenfenster, das mit `start_windows.bat` geöffnet wurde. Bricht das Training mit einem Fehler ab, wird der letzte Stand gespeichert. |
