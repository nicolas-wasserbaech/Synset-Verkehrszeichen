# iPhone-App: Verkehrszeichen live erkennen und aufnehmen

**Als Nächstes am Mac (14.12.2026):** Das CNN hat eine 44. Klasse „Sonstiges“ bekommen und verwirft damit Halteverbote. Die App enthält noch das alte Core-ML-Modell, bis `model/export_coreml.py` auf dem Mac neu gelaufen ist. Danach die Unit-Tests ausführen; `expected.json` gehört schon zum neuen CNN.

Stand: 13.12.2026. Schritte 0 bis 8 sind umgesetzt; Video- und Foto-Aufnahme auf dem iPhone noch vom Nutzer zu prüfen. Weiter mit Schritt 9. Kamera auf dem iPhone geprüft: 30 Bilder/s und 30 Erkennungen/s.

## Zuerst: Das machst du selbst

### Am Windows-PC

- [ ] `.gitignore`, `ios/` und `model/generate_app_data.py` committen und pushen.
- [ ] Die 30 Testbilder `ios/TestData/*.png` (43 MB) auf einen USB-Stick oder in die Cloud kopieren. Sie sind absichtlich nicht im Repo.

### Am Mac: Programme einrichten

- [ ] **Platz schaffen:** etwa 40 GB frei, Xcode ist groß.
- [ ] **Xcode** aus dem App Store installieren, einmal öffnen und die iOS-Komponenten mitinstallieren. Die Xcode-Version muss zur iOS-Version deines iPhones passen, also am besten beides aktuell halten.
- [ ] **Homebrew** nach der Anleitung auf [brew.sh](https://brew.sh) installieren, danach im Terminal:
  ```
  brew install python@3.12 xcodegen gh
  ```
- [ ] **Claude Code** installieren:
  ```
  curl -fsSL https://claude.ai/install.sh | bash
  ```
- [ ] **Repo holen:**
  ```
  gh auth login
  gh repo clone Scurby-git/Synset-Verkehrszeichen
  ```
- [ ] **Testbilder** vom Stick nach `Synset-Verkehrszeichen/ios/TestData/` kopieren, neben `expected.json`.

### Mac und iPhone verbinden

- [ ] In Xcode unter *Settings > Accounts* mit deinem Apple-Account anmelden. Der kostenlose reicht („Personal Team“).
- [ ] iPhone per Kabel anschließen, „Diesem Computer vertrauen“ bestätigen und Xcode geöffnet lassen.
- [ ] Am iPhone *Einstellungen > Datenschutz & Sicherheit > Entwicklermodus* einschalten und neu starten. Der Punkt erscheint erst, wenn das iPhone mit Xcode verbunden war.
- [ ] Ein paar Minuten Fahrvideo im Querformat aufnehmen (Beifahrer). Das brauchen wir ab Schritt 4.

### Loslegen

Im Terminal:

```
cd Synset-Verkehrszeichen
claude
```

Dann eingeben:

> Lies `ios/PLAN.md` und beginne mit Schritt 1. Arbeite Schritt für Schritt und zeig mir nach jedem Schritt das Ergebnis, bevor du weitermachst.

Beim ersten Start der App meldet das iPhone einen nicht vertrauenswürdigen Entwickler. Dann unter *Einstellungen > Allgemein > VPN & Geräteverwaltung* deinem Account vertrauen.

---

## Context

Die Erkennung läuft bisher nur als Python-Skript auf gespeicherten Bildern. Ziel ist eine kleine iPhone-App, die beim Fahren filmt und erkannte Verkehrszeichen live anzeigt: Livebild mit Boxen, dazu das zuletzt erkannte Zeichen groß. **Die Fahrt soll sich aufnehmen lassen, sodass im Video zu sehen ist, wie die Erkennung live passiert.**

Rahmen: Uni-/Schulpräsentation, kein App Store, eigener Mac, iPhone 15 oder neuer. Die App muss sich auch ohne Autofahrt vorführen lassen. Antworten und App-Texte auf Deutsch. Code, Kommentare und alle Datei- und Ordnernamen auf Englisch, Kommentare kurz.

## Was schon da ist

| Datei | Inhalt |
|---|---|
| `model/traffic_sign_yolo.pt` | YOLO26n, findet Zeichen (eine Klasse „Verkehrszeichen“), trainiert auf GTSDB mit 1280 px |
| `model/traffic_sign_model.keras` | CNN, bestimmt eine von 43 Klassen oder 43 = „Sonstiges“ (z. B. Halteverbot, wird nie angezeigt), Eingabe 64x64, trainiert auf künstlichen Synset-Bildern und den echten Zeichen der GTSDB-Bilder 0–539 (98,1 % auf den Synset-Testbildern, 361 von 361 auf den GTSDB-Testbildern 600–899) |
| `model/yolo_bb_detection.py` | Python-Pipeline. Vorlage für Swift: `crop_box`, `detect_and_classify`, `iou`, `CONF = 0.5`, `RAND = 0.25` |
| `model/CNN_training.py` | Aufbau und Training des CNN (startet beim Import das Training, also nicht importieren) |

Auf dem Mac zu beachten:
- **`data/` liegt nicht im Repo.** `yolo_bb_detection.py` liest beim Import den Synset-Ordner und lässt sich dort deshalb nicht importieren. Nur als Vorlage lesen.
- **`requirements.txt` ist nur für den Windows-PC** (CUDA-Version von PyTorch, NumPy zu neu für den Export).

## Lösung

Native App mit **Swift, SwiftUI und Core ML**. Beide Modelle laufen auf dem iPhone, ohne Server und ohne Internet.

```
Kamera oder Video (1920x1080)
  -> auf 960x544 verkleinern -> YOLO -> Boxen filtern (Konfidenz 0,5 + NMS)
  -> jede Box mit 25 % Rand aus dem vollen Bild schneiden, 64x64 -> CNN -> Klasse
  -> über mehrere Bilder verfolgen und bestätigen
  -> Anzeige  +  Aufnahme (Bild mit Boxen und erkanntem Zeichen als Video)
```

### Gemessene Grundlagen

Auf den 300 GTSDB-Testbildern (Box + Klasse), gemessen mit dem alten CNN ohne „Sonstiges“:

| YOLO-Variante | Precision | Recall |
|---|---|---|
| 1280 px, mit NMS (Python heute) | 93,1 % | 97,2 % |
| **960x544, mit NMS (so rechnet die App)** | **95,5 %** | **95,0 %** |
| 960x576, mit NMS | 93,5 % | 95,8 % |
| 960x576, NMS-freie Ausgabe | 93,6 % | 93,6 % |
| 640 px, mit NMS | 93,5 % | 88,1 % |

- **960 px** spart fast die Hälfte der Bildpunkte und kostet 2,2 Punkte Recall, dafür gibt es weniger Fehlalarme. 960x544 passt zum 16:9-Bild der Kamera.
- **NMS selbst in Swift:** Die NMS-freie Ausgabe wäre bequemer, verliert aber 2,2 Punkte Recall.
- **CNN über PyTorch exportieren:** Das nachgebaute Netz mit den Keras-Gewichten liefert bei allen 361 Testzeichen dieselbe Klasse (max. Abweichung 0,0024).

## Schritte

### 0. Vorbereitung am Windows-PC (erledigt)

Nur dort liegen die Datensätze.

- `model/generate_app_data.py` hat erzeugt:
  - `ios/Verkehrszeichen/Resources/classes.json`: ID, lesbarer Name, Bildname (Klassenliste siehe Anhang).
  - `ios/TestData/expected.json`: für 30 GTSDB-Testbilder die Boxen, Konfidenzen und Klassen aus Python, gerechnet mit `imgsz=(544, 960)`, `rect=False`.
- `.gitignore` enthält Xcode-Ausgaben, `ios/*.xcodeproj/` (wird aus `project.yml` erzeugt), `ios/Local.xcconfig` und `ios/TestData/*.png`.
- Die 30 Testbilder kommen nicht ins Repo. Der Nutzer kopiert sie nach `ios/TestData/`. Fehlen sie, lassen sie sich aus `FullIJCNN2013.zip` wiederherstellen (1,7 GB, Adresse steht als `gtsdb_url` in `model/yolo_bb_detection.py`; dort `.ppm`, als `.png` speichern).

### 1. Modelle nach Core ML exportieren (Mac)

Neu: `model/export_coreml.py` und `model/requirements-export.txt`. Eigene Umgebung mit Python 3.12: `ultralytics`, `torch`, `keras`, `coremltools>=9.0`, `numpy<=2.3.5`, `opencv-python`. Unter Windows bricht Ultralytics diesen Export ab.

- **YOLO:** `YOLO('traffic_sign_yolo.pt').export(format='coreml', imgsz=(544, 960), quantize=16)`. `nms` **nicht** setzen: `nms=False` würde die schlechtere NMS-freie Ausgabe exportieren. Eingabe ist ein RGB-Bild. Die Ausgabe in PyTorch ist `(1, 5, 10710)`: Mitte x, Mitte y, Breite, Höhe in Pixeln, Konfidenz. Nach dem Export nachprüfen.
- **CNN:** Gewichte in PyTorch übertragen (Code im Anhang), dann mit `coremltools` umwandeln. Das CNN wurde mit **BGR**-Bildern trainiert: `ct.ImageType(scale=1/255, color_layout=ct.colorlayout.BGR)`.
- **Kontrolle:** Core-ML-Ergebnis mit `expected.json` vergleichen (60 erkannte Zeichen, davon 59 mit richtiger Klasse).

Ergebnis: `SignDetector.mlpackage` und `SignClassifier.mlpackage` in `ios/Verkehrszeichen/Models/`.

### 2. Xcode-Projekt anlegen

Projektdatei über XcodeGen (`ios/project.yml`), damit sie im Repo lesbar bleibt. iOS 17 oder neuer, Hoch- und Querformat (anfangs nur Querformat, in Schritt 5 erweitert). Berechtigungstexte: Kamera und „Zu Fotos hinzufügen“. Kein Mikrofon.

### 3. Erkennung in Swift, zuerst mit Einzelbildern (erledigt)

Dateien in `Verkehrszeichen/Detection/`. Sie heißen nicht `SignDetector.swift`/`SignClassifier.swift`, weil Xcode für die Modelle gleichnamige Dateien erzeugt. Die Modelle werden über `ModelLoader` geladen, nicht über die erzeugten Klassen: Die sind wegen `SWIFT_DEFAULT_ACTOR_ISOLATION = MainActor` an den Main Actor gebunden, die Erkennung läuft aber im Hintergrund.

Ergebnis auf dem iPhone (Neural Engine): 60/60 Zeichen wie Python, IoU mindestens 0,94, Konfidenz höchstens 0,026 daneben, 59/60 gleiche Klasse (die Abweichung ist das Zeichen, bei dem Python nur 38 % sicher war), 59/60 richtig.

Geschwindigkeit (`TimingTests`, 1920x1080): 12 ms pro Bild, davon 7,5 ms Skalierung und etwa 4 ms YOLO. Dafür wird das App-Target auch im Debug-Build optimiert (`SWIFT_OPTIMIZATION_LEVEL: -O`); ohne Optimierung waren es 617 ms.

- `Detector.swift`: Bild seitengetreu auf 960x544 bringen, Rest mittig mit Grau (114) füllen wie Ultralytics. YOLO ausführen, Konfidenz ab 0,5, NMS mit IoU 0,7, Boxen ins Originalbild zurückrechnen.
- `Classifier.swift`: `crop_box` genau übertragen: Rand 0,25 je Seite, auf ganze Pixel abschneiden, am Bildrand begrenzen, auf 64x64 strecken. Verkleinern mit Flächenmittelung (entspricht `INTER_AREA`), vergrößern bilinear.
- Recheneinheit `.cpuAndNeuralEngine`, laut Ultralytics die Voreinstellung des offiziellen iOS-SDK.
- `ImageProcessing.swift`: Größenänderung wie `cv2.resize`, `SignRecognizer.swift`: beides zusammen.
- Unit-Test gegen `expected.json` (`RecognitionTests.swift`). **Erst weiter, wenn er besteht.** Falsche Farbreihenfolge oder falscher Zuschnitt fallen sonst nur als „schlechte Erkennung“ auf.

### 4. Video-Modus (erledigt)

`VideoSource.swift`: Video aus der Fotomediathek in Echtzeit abspielen und durch die Erkennung schicken. Das kommt vor der Kamera, weil es sich am Schreibtisch testen lässt und die Absicherung für die Präsentation ist.

Umgesetzt:
- `Sources/FrameSource.swift`: gemeinsame Schnittstelle (`AsyncThrowingStream<Frame>`), die Kamera in Schritt 5 nutzt sie mit.
- `Sources/VideoSource.swift`: `AVAssetReader` mit Video-Komposition (Bilder kommen aufrecht, wie das Video ausgerichtet ist), BGRA, im Takt der Zeitstempel, auf Wunsch in Schleife mit fortlaufender Zeit. 4K-Videos werden in voller Größe gelesen; das kostet mehr Rechenzeit beim Verkleinern.
- `Pipeline/RecognitionPipeline.swift`: zeigt jedes Bild, erkennt nur, wenn die Erkennung frei ist (sonst wird das Bild übersprungen), zählt Bilder/s und Erkennungen/s. Die Modelle laufen im `RecognitionWorker` (Actor) abseits des Main Actors.
- `Views/FrameView.swift`: Anzeige über `AVSampleBufferDisplayLayer`, Boxen mit Namen als Overlay. Wird in Schritt 8 durch `OverlayRenderer` ersetzt.
- `ContentView.swift`: einfache Testoberfläche. Bildschirm bleibt an, solange eine Quelle läuft.
- Nachträglich: Videos lassen sich anhalten, per Zeitleiste spulen und in 5-s-Schritten vor- und zurückspringen (`PlaybackControl`, `VideoPlayback`, `PlaybackBar`). `Frame.time` ist die fortlaufende Echtzeit des Streams, nicht die Position im Video.
- Nachträglich: Boxen mit Klassensicherheit unter 50 % werden nicht angezeigt (`RecognitionPipeline.minClassConfidence`). Auf den Testbildern lagen alle echten Schilder bei mindestens 73 %, die einzige Box darunter (38 %) war eine Fehlerkennung. Gefiltert wird nur die Anzeige, die Rohdaten gehen weiter an Schritt 6.
- Tests (`VideoSourceTests.swift`): Echtzeit-Takt, Schleife und Erkennung im dekodierten Bild, mit einem im Test erzeugten Video.

### 5. Live-Kamera (erledigt)

`CameraSource.swift`: Rückkamera (1x), 1920x1080, 30 Bilder/s. Ist die Erkennung noch beschäftigt, überspringt sie Bilder, damit die Anzeige nicht hinterherhinkt. Der Bildschirm bleibt an.

Kamera und Video liefern ihre Bilder über dieselbe Schnittstelle (`FrameSource`), damit Erkennung, Anzeige und Aufnahme nur einmal gebaut werden.

Umgesetzt:
- `Sources/CameraSource.swift`: `AVCaptureSession` mit `.hd1920x1080`, Weitwinkel-Rückkamera, 30 Bilder/s fest, BGRA, `alwaysDiscardsLateVideoFrames`. Der Stream hält nur das neueste Bild; ist die Erkennung beschäftigt, überspringt die Pipeline Bilder.
- Drehung: Die App läuft im Hoch- und Querformat (nicht kopfüber); iOS dreht die Oberfläche mit der üblichen Animation. `RotationCoordinator` liefert den Winkel zum Horizont, die Verbindung dreht die Kamerabilder entsprechend, damit die Schilder aufrecht ins Modell gehen.
- **Hochformat erkennt schlechter:** Ein Hochformatbild (1080x1920) wird auf 306x544 verkleinert statt auf 960x540, Schilder sind also nur knapp ein Drittel so groß und werden später erkannt. Zum Fahren Querformat nutzen. Abhilfe wäre ein zweites YOLO-Export mit `imgsz=(960, 544)` für Hochformat.
- Tippen auf das Bild blendet die Bedienelemente aus und wieder ein. App-Icon: Warndreieck (`Assets.xcassets/AppIcon.appiconset/AppIcon.png`).
- `Sources/PhotoSource.swift`: Fotos aus der Mediathek, EXIF-Drehung angewendet, lange Seite höchstens 1920 px, nach sRGB umgerechnet.
- Tests: Fotos (`PhotoSourceTests`). Die Kamera selbst lässt sich nicht automatisch testen.

### 6. Verfolgen und bestätigen (erledigt)

`SignTracker.swift`: Boxen über Bilder hinweg per IoU zuordnen und die CNN-Wahrscheinlichkeiten mitteln. Groß angezeigt wird ein Zeichen erst nach 3 Treffern und ab 70 % mittlerer Konfidenz. Das unterdrückt Flackern und einzelne Fehlalarme. Die Werte sind Startwerte und werden an echten Fahrvideos eingestellt.

Umgesetzt in `Pipeline/SignTracker.swift`:
- Zuordnung gierig nach bester IoU, Schwelle 0,3 (niedriger als NMS, weil Schilder sich zwischen Bildern bewegen und wachsen).
- Ein Track verfällt nach 0,5 s ohne Treffer, unabhängig von der Erkennungsrate.
- „Sonstiges“ (`SignClass.otherID`) wird nie bestätigt und nie gezeichnet.
- Bestätigt nach 3 Treffern und mindestens 70 % gemittelter Sicherheit; gemeldet einmal je Track (erneut nur, wenn die gemittelte Klasse wechselt).
- `SignHistory`: zuletzt bestätigte Zeichen, neueste zuerst, höchstens 4. Dieselbe Klasse innerhalb von 5 s gilt als dasselbe Schild (z. B. wenn ein Track abreißt).
- Anzeige: Boxen zeigen die gemittelte Klasse des Tracks, grün = bestätigt, gelb = noch nicht. Ausgeblendet unter 50 % gemittelter Sicherheit. Einfache Textliste der bestätigten Zeichen (`SignPanel`), wird in Schritt 7 gestaltet.
- Tests: `SignTrackerTests`.

### 7. Oberfläche (erledigt)

`ContentView.swift`: Livebild mit Boxen, ~~rechts~~ das zuletzt bestätigte Zeichen groß, darunter die letzten drei klein. Großer Aufnahmeknopf, Umschalter Kamera/Video, zuschaltbare Anzeige der Bilder pro Sekunde. Für die 43 Zeichen Bilder von Wikimedia Commons, Lizenz jeweils prüfen; notfalls nur Text.

Schon umgesetzt:
- Schildbilder: 43 amtliche Grafiken von Wikimedia Commons als 512-px-PNG im Asset-Katalog (`Assets.xcassets/Signs/sign_00` … `sign_42`, Namen aus `classes.json`). 42 gemeinfrei, Zeichen 278-58 (Ende Tempo 80) unter CC BY-SA 4.0; Quellen und Lizenzen in `Resources/SIGN_IMAGE_CREDITS.md`. Klasse 24 (Verengung rechts) ist StVO-Zeichen 121-10.
- Blase mit den bestätigten Zeichen (`SignPanel.swift`): rastet an 6 Positionen ein (Ecken, oben und unten mittig), im Hochformat nur an den 4 Ecken; eine Mitte wird dort zur linken Ecke derselben Seite. Man wirft sie: Die Loslass-Position wird mit der Geschwindigkeit hochgerechnet (Faktor 1,5), dann federt sie zur nächsten Position. Standard unten links, wird gespeichert. Neuestes Zeichen groß mit Bild, die drei davor klein.
- Verlauf (`SignHistoryView.swift`): Tippen auf die Blase oder „Verlauf“ zeigt alle bestätigten Zeichen der Sitzung mit Bild, Uhrzeit und Sicherheit; bleibt nach „Stopp“ erhalten, lässt sich löschen.
- Box-Beschriftungen im Bild mit kleinem Schildsymbol.

- Obere Leiste: Umschalter Kamera/Mediathek (Mediathek öffnet die Auswahl, „Auswählen“ für ein weiteres Foto/Video), Bilder/s-Anzeige zuschaltbar (Tacho-Symbol, wird gespeichert), Verlauf. Die Kamera startet beim Öffnen der App.
- Großer Aufnahmeknopf: im Querformat rechts mittig, im Hochformat unten mittig. Bleibt beim Ausblenden der Bedienung sichtbar, ebenso roter Punkt mit Laufzeit und Meldungen.

### 8. Fahrt aufnehmen (umgesetzt, auf dem iPhone zu prüfen)

`OverlayRenderer.swift` und `DriveRecorder.swift`:

- **Inhalt:** Jedes Kamerabild mit den aktuellen Boxen, Namen und dem großen Zeichen, also das, was live zu sehen ist. Die Bedienknöpfe sind nicht im Video.
- **Flüssig:** Es werden alle 30 Bilder pro Sekunde geschrieben, auch wenn die Erkennung langsamer ist. Dazwischen gelten die letzten Boxen.
- **Gleiche Darstellung:** `OverlayRenderer` zeichnet für Anzeige und Aufnahme, damit beide übereinstimmen.
- **Technik:** `AVAssetWriter`, 1920x1080, HEVC mit etwa 10 Mbit/s, also rund 75 MB pro Minute. Kein Ton.
- **Bedienung:** Ein Tipp startet, ein Tipp stoppt. Roter Punkt und Laufzeit zeigen die laufende Aufnahme. Danach landet das Video in der Fotomediathek.
- **Absicherung:** Datei in kurzen Abschnitten schreiben (`movieFragmentInterval`), damit bei einem Absturz nicht alles verloren ist. Bei Anruf, App-Wechsel oder wenig Speicher sauber beenden und sichern.
- **Auch im Video-Modus:** So lässt sich ein altes Fahrvideo nachträglich mit Erkennung exportieren.

Umgesetzt:
- `Recording/OverlayRenderer.swift`: zeichnet Boxen (mit Symbol und gemittelter Klasse) und die Blase mit Core Graphics/Core Text in eine Kopie des Bilds. **Abweichung vom Plan:** Die Live-Anzeige bleibt in SwiftUI (die Blase muss sich werfen lassen); der Renderer bildet sie mit denselben Farben, Größen (in Punkten, 393 pt = kürzere Bildseite) und derselben Position nach. Hintergrund der Blase deshalb einheitlich schwarz 45 % statt Material.
- `Recording/DriveRecorder.swift` (Actor): `AVAssetWriter`, HEVC, 10 Mbit/s, Größe vom ersten Bild (abweichende Bilder, z. B. nach Drehen, mit schwarzen Rändern), `movieFragmentInterval` 2 s, jedes angezeigte Bild mit den letzten Boxen, kein Ton.
- `Recording/RecordingController.swift`: Start/Stopp, sichert über `PHPhotoLibrary` (nur Hinzufügen) in Fotos. Beendet und sichert bei App-Wechsel (Hintergrund, mit Hintergrund-Zeit), Speicherwarnung und wenig freiem Speicher (Start erst ab 1 GB frei, Stopp unter 500 MB). Dateien liegen bis zum Sichern in Application Support/Recordings; Reste nach einem Absturz werden beim nächsten Start gesichert.
- Quellenwechsel beendet und sichert eine laufende Aufnahme. Ein Foto aus der Mediathek lässt sich nicht als Video aufnehmen.
- **Zusätzlich: Foto-Aufnahme.** Weißer Auslöser neben dem roten Knopf (quer darüber, hochkant rechts daneben). Sichert das aktuelle Bild mit Boxen und Blase als JPEG (Qualität 0,92) in Fotos, mit kurzem Blitz. Geht bei Kamera, Video und Mediathek-Foto, auch während einer Videoaufnahme. Auflösung wie das angezeigte Bild (Kamera 1920x1080). `Recording/PhotoCapture.swift` nutzt denselben `OverlayRenderer`; `Recording/PhotoLibrary.swift` sichert Videos und Fotos.
- Tests: `RecordingTests` (Einrasten, Overlay-Pixel, Foto als JPEG in richtiger Größe, HEVC-Datei mit richtiger Größe und Dauer, leere Aufnahme).

### 9. Auf dem iPhone testen und Präsentation vorbereiten

- Geschwindigkeit und Erwärmung 20 Minuten lang **mit laufender Aufnahme** messen. **Ziel: mindestens 15 Erkennungen/s, Aufnahme durchgehend 30 Bilder/s.**
- Wird es verfehlt: zuerst INT8 (`quantize=8`), dann weniger Erkennungen pro Sekunde, erst zuletzt 640 px.
- Schaffen wir deutlich mehr: 1280 px ausprobieren, das erkennt Zeichen früher.

## Grenzen und Risiken

- **Geschwindigkeit ist noch offen.** Ultralytics nennt für YOLO26n bei 640 px 3,8 ms pro Bild auf einem iPhone 17 Pro. Für iPhone 15/16 und 960 px wurden keine Messwerte gefunden. Die Aufnahme kostet zusätzlich Leistung und Wärme.
- **Reichweite:** Geschätzt wird ein 60-cm-Schild ab etwa 35 m erkannt. Bei 100 km/h bleibt gut eine Sekunde.
- **Nur 43 Zeichen:** Halteverbot, Radweg, Ortsschild usw. soll das CNN als „Sonstiges“ verwerfen. Auf GTSDB gelang das bei 12 von 13 echten Halteverboten; Fehltreffer wie Logos oder Hausgiebel rutschen noch eher durch. Besser wird es mit eigenen Ausschnitten (`model/ausschnitte_sammeln.py`).
- **Andere Kamera:** GTSDB wurde nicht mit einem iPhone aufgenommen. Nacht, Regen und Spiegelungen in der Scheibe sind ungetestet.
- **Datenschutz:** Aufnahmen zeigen Kennzeichen und Personen. Dauerhaftes, anlassloses Filmen im Straßenverkehr ist in Deutschland datenschutzrechtlich unzulässig. Deshalb nur kurze, bewusst gestartete Aufnahmen, kein automatischer Start, und Kennzeichen und Gesichter vor dem Zeigen oder Veröffentlichen unkenntlich machen.
- **Im Auto:** iPhone fest in der Halterung, Bedienung nur durch Beifahrer. Es ist eine Demo, kein Fahrassistent.
- **Signierung:** Mit kostenlosem Apple-Account läuft die App 7 Tage, danach neu aus Xcode installieren. Also kurz vor der Präsentation installieren, oder 99 USD/Jahr zahlen.
- **Lizenz:** Ultralytics steht unter AGPL-3.0. Wird die App weitergegeben, muss der Quellcode mit veröffentlicht werden oder eine andere Lizenz her.

## Dateien

```
model/generate_app_data.py       vorhanden, läuft nur unter Windows mit data/
model/export_coreml.py           neu, Mac
model/requirements-export.txt    neu, Mac
ios/PLAN.md                      dieser Plan
ios/project.yml                  XcodeGen
ios/TestData/                    expected.json (Bilder nicht im Repo)
ios/Verkehrszeichen/             Swift-Dateien, Models/, Resources/classes.json
ios/VerkehrszeichenTests/        Unit-Tests
```

## Prüfung

1. **Export:** Core ML und Python liefern auf den 30 Testbildern dieselben Klassen und praktisch gleiche Boxen (IoU über 0,9).
2. **Swift:** Unit-Tests bestätigen dasselbe in der App.
3. **Video:** Eigenes Fahrvideo durchlaufen lassen und richtige, falsche und verpasste Zeichen zählen.
4. **Aufnahme:** 10 Minuten aufnehmen. Das Video ist vollständig, ruckelt nicht, und die Boxen sitzen wie in der Live-Anzeige. Einmal mitten in der Aufnahme die App wechseln: Das Video muss trotzdem gesichert sein.
5. **Live:** Erst Schilder zu Fuß filmen, dann eine Fahrt mit Beifahrer. Erkennungen/s und Temperatur notieren.
6. **Generalprobe:** Flugmodus an, Video-Modus starten, alles muss ohne Netz laufen.

## Anhang

### CNN-Gewichte nach PyTorch übertragen (geprüft)

```python
import os
os.environ['KERAS_BACKEND'] = 'torch'
import keras, torch
from torch import nn

k = keras.models.load_model('model/traffic_sign_model.keras')
schichten, c = [], 3
for f in (32, 64, 128, 256):
    for _ in range(2):
        schichten += [nn.Conv2d(c, f, 3, padding=1, bias=False), nn.BatchNorm2d(f, eps=1e-3), nn.ReLU()]
        c = f
    schichten.append(nn.MaxPool2d(2))
netz = nn.Sequential(*schichten, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, k.output_shape[-1]), nn.Softmax(1)).eval()

quelle = [s for s in k.layers if s.get_weights()]
ziel = [s for s in netz if isinstance(s, (nn.Conv2d, nn.BatchNorm2d, nn.Linear))]
assert len(quelle) == len(ziel)
t = torch.from_numpy
with torch.no_grad():
    for q, z in zip(quelle, ziel):
        w = q.get_weights()
        if isinstance(z, nn.Conv2d):
            z.weight.copy_(t(w[0].transpose(3, 2, 0, 1).copy()))
        elif isinstance(z, nn.Linear):
            z.weight.copy_(t(w[0].T.copy())); z.bias.copy_(t(w[1]))
        else:
            z.weight.copy_(t(w[0])); z.bias.copy_(t(w[1]))
            z.running_mean.copy_(t(w[2])); z.running_var.copy_(t(w[3]))
# Eingabe: (N, 3, 64, 64), BGR, Werte 0-1. Die Skalierung 1/255 steckt im Keras-Modell, hier nicht.
```

### Die 43 Klassen

0 Geschwindigkeit20, 1 Geschwindigkeit30, 2 Geschwindigkeit50, 3 Geschwindigkeit60, 4 Geschwindigkeit70, 5 Geschwindigkeit80, 6 EndeGeschwindigkeit80, 7 Geschwindigkeit100, 8 Geschwindigkeit120, 9 Ueberholverbot, 10 UeberholverbotKraftfahrzeuge, 11 Vorfahrt, 12 Vorfahrtsstrasse, 13 VorfahrtGewaehren, 14 Stop, 15 VerbotFahrzeugeAllerArt, 16 VerbotFuerKraftfahrzeugeUeberDreiKommaFuenfTonnen, 17 VerbotDerEinfahrt, 18 Gefahrenstelle, 19 KurveLinks, 20 KurveRechts, 21 DoppelkurveZunaechstLinks, 22 UnebeneFahrbahn, 23 SchleuderOderRutschgefahr, 24 EinseitigVerengteFahrbahnRechts, 25 Arbeitsstelle, 26 Lichtzeichenanlage, 27 FussgaengerRechts, 28 KinderRechts, 29 RadverkehrRechts, 30 SchneeOderEisglaette, 31 WildwechselRechts, 32 EndeSaemtlicherBegrenzungen, 33 VorgeschriebeneFahrtrichtungRechts, 34 VorgeschriebeneFahrtrichtungLinks, 35 VorgeschriebeneFahrtrichtungGeradeaus, 36 VorgeschriebeneFahrtrichtungGeradeausOderRechts, 37 VorgeschriebeneFahrtrichtungGeradeausOderLinks, 38 VorgeschriebeneVorbeifahrtRechts, 39 VorgeschriebeneVorbeifahrtLinks, 40 Kreisverkehr, 41 EndeUeberholverbot, 42 EndeUeberholverbotKraftfahrzeuge

### Quellen

- [Ultralytics: Core-ML-Export für YOLO26](https://docs.ultralytics.com/integrations/coreml) (Format, Recheneinheit, Geschwindigkeit)
- [Apple: Choosing a Membership](https://developer.apple.com/support/compare-memberships) (7-Tage-Grenze)
- [Apple: coremltools Releases](https://github.com/apple/coremltools/releases)
