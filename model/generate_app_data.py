"""Erzeugt die Daten, die die iPhone-App aus den Datensätzen braucht (siehe ios/PLAN.md, Schritt 0).

Läuft nur dort, wo data/ liegt (Windows-PC):
    ios/Verkehrszeichen/Resources/classes.json   Klassen-ID -> lesbarer Name und Bildname
    ios/TestData/*.png                          30 GTSDB-Testbilder (nicht im Repo)
    ios/TestData/expected.json                  was die Python-Pipeline auf diesen Bildern erkennt

Core-ML-Export und Swift-Code müssen auf denselben Bildern dasselbe liefern wie expected.json.
"""
import json
import os

# Wie in CNN_training.py: muss vor dem ersten Keras-Import gesetzt werden
os.environ['KERAS_BACKEND'] = 'torch'

import cv2
import keras
from ultralytics import YOLO

from yolo_bb_detection import (CONF, RAND, SONSTIGES, class_labels, classify_crops, cnn_model_path, gtsdb_raw_dir,
                               parent_dir, read_ground_truth, split_of, yolo_model_path)

ios_dir = os.path.join(parent_dir, 'ios')
resources_dir = os.path.join(ios_dir, 'Verkehrszeichen', 'Resources')
testdaten_dir = os.path.join(ios_dir, 'TestData')

EINGABE = (544, 960)      # Höhe, Breite der YOLO-Eingabe in der App (16:9, durch 32 teilbar)
NMS_IOU = 0.7
ANZAHL_MIT = 26           # Testbilder mit Zeichen
ANZAHL_OHNE = 4           # Testbilder ohne Zeichen

# Index = Klassen-ID
ANZEIGENAMEN = [
    'Tempo 20', 'Tempo 30', 'Tempo 50', 'Tempo 60', 'Tempo 70', 'Tempo 80', 'Ende Tempo 80', 'Tempo 100',
    'Tempo 120', 'Überholverbot', 'Überholverbot für Lkw', 'Vorfahrt', 'Vorfahrtstraße', 'Vorfahrt gewähren',
    'Stop', 'Verbot für Fahrzeuge aller Art', 'Verbot für Fahrzeuge über 3,5 t', 'Verbot der Einfahrt',
    'Gefahrenstelle', 'Kurve links', 'Kurve rechts', 'Doppelkurve', 'Unebene Fahrbahn',
    'Schleuder- oder Rutschgefahr', 'Verengte Fahrbahn rechts', 'Arbeitsstelle', 'Ampel', 'Fußgänger', 'Kinder',
    'Radverkehr', 'Schnee- oder Eisglätte', 'Wildwechsel', 'Ende aller Verbote', 'Fahrtrichtung rechts',
    'Fahrtrichtung links', 'Fahrtrichtung geradeaus', 'Geradeaus oder rechts', 'Geradeaus oder links',
    'Rechts vorbeifahren', 'Links vorbeifahren', 'Kreisverkehr', 'Ende Überholverbot', 'Ende Überholverbot für Lkw',
]


def write_json(path, daten):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)
        f.write('\n')


def write_klassen():
    # Ohne Sonstiges: Die App zeigt diese Klasse nie an
    assert len(ANZEIGENAMEN) == SONSTIGES
    write_json(os.path.join(resources_dir, 'classes.json'),
               [dict(id=i, name=name, datensatz_name=label.split('_', 1)[1], bild=f'sign_{i:02d}')
                for i, (name, label) in enumerate(zip(ANZEIGENAMEN, class_labels[:SONSTIGES]))])


def select_images(gt):
    """Wählt Testbilder so, dass möglichst viele Klassen vorkommen, dazu einige ohne Zeichen."""
    test = [n for n in gt if split_of(n) == 'test']
    mit, gesehen = [], set()
    while len(mit) < ANZAHL_MIT:
        bestes = max((n for n in test if gt[n] and n not in mit),
                     key=lambda n: (len({g[4] for g in gt[n]} - gesehen), len(gt[n])))
        mit.append(bestes)
        gesehen |= {g[4] for g in gt[bestes]}
    ohne = [n for n in test if not gt[n]][:ANZAHL_OHNE]
    return sorted(mit + ohne)


def detect(yolo, cnn, img):
    """Wie detect_and_classify, aber mit der festen Eingabegröße der App (rect=False: Rand grau auffüllen)."""
    result = yolo.predict(img, imgsz=EINGABE, rect=False, conf=CONF, iou=NMS_IOU, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    klassen, probs = classify_crops(cnn, img, boxes)
    return [dict(box=[round(float(v), 2) for v in b], konfidenz=round(float(c), 4),
                 klasse=int(k), klassen_konfidenz=round(float(p), 4))
            for b, c, k, p in zip(boxes, result.boxes.conf.cpu().numpy(), klassen, probs)]


if __name__ == '__main__':
    write_klassen()

    gt = read_ground_truth()
    yolo = YOLO(yolo_model_path)
    cnn = keras.models.load_model(cnn_model_path)

    os.makedirs(testdaten_dir, exist_ok=True)
    bilder = []
    for name in select_images(gt):
        img = cv2.imread(os.path.join(gtsdb_raw_dir, name))
        datei = name[:5] + '.png'
        cv2.imwrite(os.path.join(testdaten_dir, datei), img)
        bilder.append(dict(datei=datei, breite=img.shape[1], hoehe=img.shape[0], erkannt=detect(yolo, cnn, img),
                           wahr=[dict(box=list(g[:4]), klasse=g[4]) for g in gt[name]]))

    write_json(os.path.join(testdaten_dir, 'expected.json'),
               dict(hinweis='box = [x1, y1, x2, y2] in Pixeln des Originalbilds',
                    eingabe_hoehe=EINGABE[0], eingabe_breite=EINGABE[1], konfidenz_min=CONF, nms_iou=NMS_IOU,
                    rand=RAND, bilder=bilder))
    print(f'{len(bilder)} Testbilder, {sum(len(b["erkannt"]) for b in bilder)} erkannte und '
          f'{sum(len(b["wahr"]) for b in bilder)} echte Zeichen, '
          f'{len({w["klasse"] for b in bilder for w in b["wahr"]})} verschiedene Klassen')
