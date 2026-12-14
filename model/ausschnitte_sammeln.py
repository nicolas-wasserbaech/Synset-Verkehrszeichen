"""Sammelt echte Schild-Ausschnitte aus Fahrvideos, um das CNN zu verbessern (vor allem die Klasse Sonstiges).

Ablauf:
1. Videos nach data/fahrvideos/ legen. Rohe Kameravideos nehmen, keine Aufnahmen aus der App:
   Dort sind die Boxen eingezeichnet.
2. python model/ausschnitte_sammeln.py
   YOLO schneidet alle Treffer aus, das CNN sortiert sie nach data/vorsortiert/<Klasse>/ vor.
3. data/vorsortiert/ im Explorer mit großen Symbolen durchsehen und falsch einsortierte Bilder in den
   richtigen Ordner ziehen (Regeln unten).
4. python model/ausschnitte_sammeln.py --uebernehmen
   Verschiebt die geprüften Bilder nach data/daten_echt/<Klasse>/.
5. In echte_daten.py unter TEST_FAHRTEN festlegen, welche Fahrten nur zum Testen dienen,
   dann CNN_training.py neu starten.

Was gehört wohin?
- 43_Sonstiges: Halte- und Parkverbote, Hinweis- und Richtungsschilder, einzelne Zusatzzeichen, Rückseiten von
  Schildern und Fehltreffer von YOLO (Ampeln, Lampen, Werbung, Rücklichter).
- Bekannte Klasse: auch wenn das Schild schief oder schmutzig ist.
- Löschen: Ausschnitte, auf denen man selbst nicht erkennt, was es ist.
- Nicht nur Sonstiges sammeln, sondern auch die richtig erkannten Zeichen übernehmen. Sonst gibt es Bilder dieser
  Kamera nur in Sonstiges, und das CNN lernt "sieht aus wie diese Kamera -> Sonstiges".
"""
import argparse
import collections
import os
import shutil

# Wie in CNN_training.py: muss vor dem ersten Keras-Import gesetzt werden
os.environ['KERAS_BACKEND'] = 'torch'

import cv2

from echte_daten import bilder_in, daten_echt_dir, fahrt_von, fahrvideos_dir, ordner_anlegen, vorsortiert_dir
from yolo_bb_detection import class_labels, cnn_model_path, cut_box, detect_and_classify, yolo_model_path

JEDES_N_TE_BILD = 5     # sonst entstehen sehr viele fast gleiche Ausschnitte desselben Schilds
VIDEO_ENDUNGEN = ('.mp4', '.mov', '.avi', '.mkv', '.m4v')


def sammle_video(yolo, cnn, pfad):
    """Schneidet alle YOLO-Treffer eines Videos aus und sortiert sie nach der Vorhersage des CNN ein."""
    fahrt = os.path.splitext(os.path.basename(pfad))[0]
    video = cv2.VideoCapture(pfad)
    if not video.isOpened():
        raise OSError(f'Video nicht lesbar: {pfad}')
    anzahl = collections.Counter()
    nr = 0
    while video.grab():     # grab() überspringt Bilder, ohne sie umzuwandeln
        if nr % JEDES_N_TE_BILD == 0:
            ok, img = video.retrieve()
            if not ok:
                break
            for i, d in enumerate(detect_and_classify(yolo, cnn, img)):
                label = class_labels[d['klasse']]
                ordner = os.path.join(vorsortiert_dir, label)
                os.makedirs(ordner, exist_ok=True)
                # Fahrt und Bildnummer im Namen: daraus ergibt sich später die Aufteilung in Training und Test
                ziel = os.path.join(ordner, f'{fahrt}_f{nr:06d}_{i}.png')
                if not cv2.imwrite(ziel, cut_box(img, d['box'])):
                    raise OSError(f'Ausschnitt nicht speicherbar: {ziel}')
                anzahl[label] += 1
        nr += 1
    video.release()
    print(f'{fahrt}: {nr} Bilder, {sum(anzahl.values())} Ausschnitte')
    for label, n in anzahl.most_common():
        print(f'  {n:5d}  {label}')


def sammeln():
    videos = [v for v in sorted(os.listdir(fahrvideos_dir)) if v.lower().endswith(VIDEO_ENDUNGEN)]
    if not videos:
        print(f'Keine Videos in {fahrvideos_dir}')
        return
    # Schon verarbeitete Fahrten nicht noch einmal ausschneiden, sonst kämen sortierte Bilder ungeprüft zurück
    fertig = {fahrt_von(datei) for ordner in (vorsortiert_dir, daten_echt_dir) for _, _, datei in bilder_in(ordner)}
    offen = [v for v in videos if os.path.splitext(v)[0] not in fertig]
    for v in videos:
        if v not in offen:
            print(f'{v}: schon verarbeitet, übersprungen')
    if not offen:
        return

    import keras
    from ultralytics import YOLO

    yolo = YOLO(yolo_model_path)
    cnn = keras.models.load_model(cnn_model_path)
    for v in offen:
        sammle_video(yolo, cnn, os.path.join(fahrvideos_dir, v))
    print(f'\nJetzt prüfen und falsch einsortierte Bilder verschieben: {vorsortiert_dir}')


def uebernehmen():
    anzahl = collections.Counter()
    for klasse, ordner, datei in list(bilder_in(vorsortiert_dir)):
        ziel = os.path.join(daten_echt_dir, class_labels[klasse], datei)
        if os.path.exists(ziel):
            print(f'Schon vorhanden, nicht verschoben: {ziel}')
            continue
        shutil.move(os.path.join(ordner, datei), ziel)
        anzahl[class_labels[klasse]] += 1
    print(f'{sum(anzahl.values())} Bilder nach {daten_echt_dir} verschoben')
    for label, n in anzahl.most_common():
        print(f'  {n:5d}  {label}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Schild-Ausschnitte aus Fahrvideos sammeln')
    parser.add_argument('--uebernehmen', action='store_true',
                        help='geprüfte Bilder von data/vorsortiert/ nach data/daten_echt/ verschieben')
    args = parser.parse_args()
    ordner_anlegen()
    if args.uebernehmen:
        uebernehmen()
    else:
        sammeln()
