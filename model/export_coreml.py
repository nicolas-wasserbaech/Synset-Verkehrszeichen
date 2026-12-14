"""Exportiert YOLO und CNN nach Core ML und prüft das Ergebnis (siehe ios/PLAN.md, Schritt 1).

Nur auf dem Mac, mit eigener Umgebung (Python 3.12, model/requirements-export.txt):
    .venv-export/bin/python model/export_coreml.py

Ergebnis:
    ios/Verkehrszeichen/Models/SignDetector.mlpackage     YOLO, Eingabe RGB 960x544, Ausgabe (1, 5, 10710)
    ios/Verkehrszeichen/Models/SignClassifier.mlpackage   CNN, Eingabe BGR 64x64, Ausgabe 44 Wahrscheinlichkeiten (43 = Sonstiges)

Die Kontrolle rechnet die 30 Testbilder aus ios/TestData/ mit den Core-ML-Modellen und vergleicht mit
expected.json. Vorverarbeitung, NMS und Zuschnitt sind hier bewusst von Hand geschrieben, genau so,
wie es später der Swift-Code machen muss.
"""
import json
import os
import shutil
import sys

# Wie in CNN_training.py: muss vor dem ersten Keras-Import gesetzt werden
os.environ['KERAS_BACKEND'] = 'torch'

import coremltools as ct
import cv2
import keras
import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from ultralytics import YOLO

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
models_dir = os.path.join(parent_dir, 'ios', 'Verkehrszeichen', 'Models')
testdaten_dir = os.path.join(parent_dir, 'ios', 'TestData')

yolo_model_path = os.path.join(current_dir, 'traffic_sign_yolo.pt')
cnn_model_path = os.path.join(current_dir, 'traffic_sign_model.keras')
detector_path = os.path.join(models_dir, 'SignDetector.mlpackage')
classifier_path = os.path.join(models_dir, 'SignClassifier.mlpackage')

EINGABE = (544, 960)    # Höhe, Breite
CNN_GROESSE = 64
GRAU = 114              # Füllfarbe beim Letterboxing, wie Ultralytics
UNSICHER = 0.5          # Klassenabweichung nur dann als Fehler werten, wenn Python mindestens so sicher war


# === Export ===

def export_detector():
    """YOLO mit Ultralytics exportieren. nms bleibt ungesetzt: NMS rechnen wir selbst (siehe PLAN.md)."""
    pfad = str(YOLO(yolo_model_path).export(format='coreml', imgsz=EINGABE, quantize=16))
    modell = ct.models.MLModel(pfad, skip_model_load=True)
    modell.short_description = 'Findet Verkehrszeichen (YOLO26n, GTSDB). Ausgabe: Mitte x, Mitte y, Breite, Höhe, Konfidenz.'
    if os.path.exists(detector_path):
        shutil.rmtree(detector_path)
    modell.save(detector_path)
    shutil.rmtree(pfad)   # Zwischenergebnis neben der .pt-Datei entfernen


def build_cnn():
    """Baut das Keras-CNN in PyTorch nach und überträgt die Gewichte (Code aus PLAN.md, Anhang)."""
    k = keras.models.load_model(cnn_model_path)
    schichten, c = [], 3
    for f in (32, 64, 128, 256):
        for _ in range(2):
            schichten += [nn.Conv2d(c, f, 3, padding=1, bias=False), nn.BatchNorm2d(f, eps=1e-3), nn.ReLU()]
            c = f
        schichten.append(nn.MaxPool2d(2))
    anzahl_klassen = k.output_shape[-1]
    netz = nn.Sequential(*schichten, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(256, anzahl_klassen), nn.Softmax(1)).eval()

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
    return k, netz


def export_classifier():
    k, netz = build_cnn()

    # Kurzer Abgleich Keras <-> PyTorch mit Zufallsbildern (Keras skaliert selbst mit 1/255, PyTorch nicht)
    x = np.random.default_rng(0).uniform(0, 255, (8, CNN_GROESSE, CNN_GROESSE, 3)).astype(np.float32)
    p_keras = k.predict(x, verbose=0)
    with torch.no_grad():
        p_torch = netz(torch.from_numpy(x.transpose(0, 3, 1, 2) / 255)).numpy()
    print(f'CNN Keras <-> PyTorch: max. Abweichung {np.abs(p_keras - p_torch).max():.5f}')

    beispiel = torch.zeros(1, 3, CNN_GROESSE, CNN_GROESSE)
    traced = torch.jit.trace(netz, beispiel)
    modell = ct.convert(
        traced,
        # Das CNN wurde mit BGR-Bildern (cv2.imread) trainiert
        inputs=[ct.ImageType(name='bild', shape=beispiel.shape, scale=1 / 255, color_layout=ct.colorlayout.BGR)],
        outputs=[ct.TensorType(name='wahrscheinlichkeiten')],
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=ct.precision.FLOAT16,
    )
    modell.short_description = ('Bestimmt eines von 43 Verkehrszeichen (GTSRB-Klassen-IDs) oder 43 = Sonstiges. '
                                'Eingabe 64x64.')
    modell.input_description['bild'] = 'Ausschnitt um das Zeichen, 64x64'
    modell.output_description['wahrscheinlichkeiten'] = 'Wahrscheinlichkeit je Klasse, Index = Klassen-ID'
    if os.path.exists(classifier_path):
        shutil.rmtree(classifier_path)
    modell.save(classifier_path)


# === Pipeline mit Core ML (Vorlage für Swift) ===

def letterbox(img):
    """Seitengetreu auf 960x544 verkleinern, Rest mittig grau füllen. Wie LetterBox in Ultralytics."""
    h, w = img.shape[:2]
    r = min(EINGABE[0] / h, EINGABE[1] / w)
    neu_w, neu_h = round(w * r), round(h * r)
    dx, dy = (EINGABE[1] - neu_w) / 2, (EINGABE[0] - neu_h) / 2
    links, oben = round(dx - 0.1), round(dy - 0.1)
    rechts, unten = round(dx + 0.1), round(dy + 0.1)
    if (neu_w, neu_h) != (w, h):
        img = cv2.resize(img, (neu_w, neu_h), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, oben, unten, links, rechts, cv2.BORDER_CONSTANT, value=(GRAU, GRAU, GRAU))
    return img, r, links, oben


def detect(detector, img, conf, nms_iou):
    """img: BGR. Liefert Boxen [x1, y1, x2, y2] im Originalbild und ihre Konfidenzen."""
    eingabe, r, links, oben = letterbox(img)
    ausgabe = detector.predict({'image': Image.fromarray(cv2.cvtColor(eingabe, cv2.COLOR_BGR2RGB))})
    roh = np.asarray(next(iter(ausgabe.values())), dtype=np.float32)[0]   # (5, 10710)
    cx, cy, bw, bh, konf = roh
    behalten = konf > conf
    cx, cy, bw, bh, konf = cx[behalten], cy[behalten], bw[behalten], bh[behalten], konf[behalten]
    boxen = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    if len(boxen):
        keep = torchvision.ops.nms(torch.from_numpy(boxen), torch.from_numpy(konf), nms_iou).numpy()
        boxen, konf = boxen[keep], konf[keep]
    # Zurück ins Originalbild
    boxen = (boxen - [links, oben, links, oben]) / r
    boxen[:, [0, 2]] = boxen[:, [0, 2]].clip(0, img.shape[1])
    boxen[:, [1, 3]] = boxen[:, [1, 3]].clip(0, img.shape[0])
    return boxen, konf


def crop_box(img, box, rand):
    """Genau wie crop_box in yolo_bb_detection.py (dort nicht importierbar, weil es beim Import data/ liest)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - rand * bw))
    y1 = max(0, int(y1 - rand * bh))
    x2 = min(img.shape[1], int(x2 + rand * bw))
    y2 = min(img.shape[0], int(y2 + rand * bh))
    crop = img[y1:y2, x1:x2]
    verkleinern = min(crop.shape[:2]) > CNN_GROESSE
    return cv2.resize(crop, (CNN_GROESSE, CNN_GROESSE),
                      interpolation=cv2.INTER_AREA if verkleinern else cv2.INTER_LINEAR)


def classify(classifier, img, box, rand):
    crop = crop_box(img, box, rand)
    # Core ML bekommt ein normales RGB-Bild und ordnet es wegen color_layout=BGR selbst um
    probs = np.asarray(classifier.predict({'bild': Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))})
                       ['wahrscheinlichkeiten'], dtype=np.float32).reshape(-1)
    return int(probs.argmax()), float(probs.max())


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# === Kontrolle ===

def check_detector_spec():
    spec = ct.models.MLModel(detector_path, skip_model_load=True).get_spec()
    for e in spec.description.input:
        print(f'Detector Eingabe:  {e.name} {e.type.WhichOneof("Type")} '
              f'{e.type.imageType.width}x{e.type.imageType.height} '
              f'{ct.proto.FeatureTypes_pb2.ImageFeatureType.ColorSpace.Name(e.type.imageType.colorSpace)}')
    for a in spec.description.output:
        print(f'Detector Ausgabe:  {a.name} {list(a.type.multiArrayType.shape)}')


def compare():
    with open(os.path.join(testdaten_dir, 'expected.json'), encoding='utf-8') as f:
        erwartet = json.load(f)
    fehlend = [b['datei'] for b in erwartet['bilder'] if not os.path.exists(os.path.join(testdaten_dir, b['datei']))]
    if fehlend:
        sys.exit(f'Testbilder fehlen in ios/TestData/: {", ".join(fehlend)}')

    einheiten = ct.ComputeUnit.CPU_AND_NE   # wie später in der App
    detector = ct.models.MLModel(detector_path, compute_units=einheiten)
    classifier = ct.models.MLModel(classifier_path, compute_units=einheiten)

    n_erwartet = n_coreml = gefunden = klasse_gleich = klasse_wahr = 0
    ious, konf_diff, probleme, hinweise = [], [], [], []
    for bild in erwartet['bilder']:
        img = cv2.imread(os.path.join(testdaten_dir, bild['datei']))
        boxen, konf = detect(detector, img, erwartet['konfidenz_min'], erwartet['nms_iou'])
        erkannt = [dict(box=b, konfidenz=float(c), klasse=classify(classifier, img, b, erwartet['rand'])[0])
                   for b, c in zip(boxen, konf)]
        n_erwartet += len(bild['erkannt'])
        n_coreml += len(erkannt)
        if len(erkannt) != len(bild['erkannt']):
            probleme.append(f"{bild['datei']}: Core ML {len(erkannt)} Boxen, Python {len(bild['erkannt'])}")

        # Jede Python-Box der besten Core-ML-Box zuordnen
        frei = list(range(len(erkannt)))
        for e in bild['erkannt']:
            werte = [iou(e['box'], erkannt[j]['box']) for j in frei]
            if not werte or max(werte) < 0.5:
                probleme.append(f"{bild['datei']}: Python-Box {e['box']} fehlt in Core ML")
                continue
            j = frei.pop(int(np.argmax(werte)))
            gefunden += 1
            ious.append(max(werte))
            konf_diff.append(abs(e['konfidenz'] - erkannt[j]['konfidenz']))
            if erkannt[j]['klasse'] == e['klasse']:
                klasse_gleich += 1
            elif e['klassen_konfidenz'] < UNSICHER:
                # Schon Python war hier unentschieden; dann kippt die Klasse bei kleinsten Unterschieden
                # (auch Keras selbst liefert auf dem Mac mit OpenCV 5 hier eine andere Klasse als unter Windows)
                hinweise.append(f"{bild['datei']}: Klasse Core ML {erkannt[j]['klasse']}, Python {e['klasse']} "
                                f"(Python nur {e['klassen_konfidenz']:.0%} sicher, toleriert)")
            else:
                probleme.append(f"{bild['datei']}: Klasse Core ML {erkannt[j]['klasse']}, Python {e['klasse']}")

        # Richtige Klasse gegenüber Ground Truth (wie die "59 von 60" aus Python)
        for e in erkannt:
            if any(iou(e['box'], w['box']) >= 0.5 and e['klasse'] == w['klasse'] for w in bild['wahr']):
                klasse_wahr += 1

    print(f'\n=== Core ML gegen expected.json ({len(erwartet["bilder"])} Bilder) ===')
    print(f'Erkannte Zeichen:        Core ML {n_coreml}, Python {n_erwartet}, zugeordnet {gefunden}')
    if ious:
        print(f'IoU zu Python:           min {min(ious):.3f}, Mittel {np.mean(ious):.3f}')
        print(f'Konfidenz-Abweichung:    max {max(konf_diff):.4f}')
    print(f'Gleiche Klasse wie Python: {klasse_gleich}/{gefunden}')
    print(f'Richtige Klasse (Ground Truth): {klasse_wahr}/{n_coreml}')
    for p in probleme:
        print('  Fehler: ' + p)
    for h in hinweise:
        print('  Hinweis: ' + h)
    ok = not probleme and ious and min(ious) > 0.9
    print('\nErgebnis:', 'OK' if ok else 'ABWEICHUNGEN, bitte prüfen')
    return ok


if __name__ == '__main__':
    os.makedirs(models_dir, exist_ok=True)
    export_detector()
    export_classifier()
    check_detector_spec()
    sys.exit(0 if compare() else 1)
