"""Zweistufige Verkehrszeichen-Erkennung:

1. YOLO (trainiert auf GTSDB) findet Verkehrszeichen im Gesamtbild, nur eine Klasse "Verkehrszeichen".
2. Das CNN aus CNN_training.py (traffic_sign_model.keras) bestimmt für jede gefundene Box, welches Zeichen es ist.

Voraussetzungen:
    pip install ultralytics
    (für die GPU: torch mit CUDA, z.B. pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130)
    CNN_training.py muss einmal gelaufen sein, damit traffic_sign_model.keras existiert.

GTSDB (German Traffic Sign Detection Benchmark):
    900 Bilder (1360x800, .ppm), gt.txt mit Zeilen "00000.ppm;links;oben;rechts;unten;KlassenID".
    Die Klassen-IDs 0-42 sind dieselben wie bei GTSRB, passen also zu den IDs des CNN.
    Offizieller Split: 00000-00599 Training, 00600-00899 Test.
"""
import os
import random
import shutil
import zipfile

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dataset_root = os.path.join(parent_dir, 'data', 'dataset')

gtsdb_dir = os.path.join(dataset_root, 'GTSDB')
gtsdb_raw_dir = os.path.join(gtsdb_dir, 'FullIJCNN2013')   # so heißt der Ordner im Zip
yolo_dataset_dir = os.path.join(gtsdb_dir, 'gtsdb_yolo')   # Kopie im YOLO-Format
yolo_yaml = os.path.join(yolo_dataset_dir, 'gtsdb.yaml')
gtsdb_url = 'https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip'

cnn_model_path = os.path.join(current_dir, 'traffic_sign_model.keras')
yolo_model_path = os.path.join(current_dir, 'traffic_sign_yolo.pt')

# Klassennamen genauso wie in CNN_training.py (CNN_training.py nicht importieren, sonst startet dort das Training)
synset_folder = os.path.join(dataset_root, 'SynsetSignsetGermany', 'SynsetSignsetGermany', 'Cycles')
class_labels = sorted(
    (d for d in os.listdir(synset_folder)
     if os.path.isdir(os.path.join(synset_folder, d)) and int(d.split('_')[0]) < 43),
    key=lambda d: int(d.split('_')[0])
)
# Zusätzliche Klasse für alles, was YOLO findet, aber keines der 43 Zeichen ist (z.B. Halteverbote).
# Solche Treffer werden verworfen. Nicht mit der Synset-Klasse 43 (Geschwindigkeit5) verwechseln.
SONSTIGES = len(class_labels)
class_labels.append(f'{SONSTIGES}_Sonstiges')

CNN_GROESSE = 64
IMGSZ = 1280        # Zeichen sind in GTSDB nur 16-128 px groß, daher nicht auf 640 verkleinern
EPOCHEN = 100
BATCH = 8
CONF = 0.5          # Mindest-Konfidenz einer YOLO-Box; 0.5 halbiert auf dem Val-Split die Fehlalarme gegenüber 0.25
RAND = 0.25         # Rand um die Box beim Ausschneiden; auf den Bildern 0-599 am besten (97,3 % statt 93,5 % bei 0.1)


# === Daten ===

def download_gtsdb():
    """Lädt GTSDB (ca. 1,6 GB) herunter und entpackt es, falls noch nicht vorhanden."""
    if os.path.exists(os.path.join(gtsdb_raw_dir, 'gt.txt')):
        return
    os.makedirs(gtsdb_dir, exist_ok=True)
    zip_path = os.path.join(gtsdb_dir, 'FullIJCNN2013.zip')
    if not os.path.exists(zip_path):
        print('Lade GTSDB herunter ...')
        with requests.get(gtsdb_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(zip_path + '.part', 'wb') as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        os.replace(zip_path + '.part', zip_path)
    print('Entpacke GTSDB ...')
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(gtsdb_dir)


def read_ground_truth():
    """Liefert {Dateiname: [(x1, y1, x2, y2, klasse), ...]} aus gt.txt.
    Bilder ohne Zeichen kommen in gt.txt nicht vor und haben daher eine leere Liste."""
    gt = {f'{i:05d}.ppm': [] for i in range(900)}
    with open(os.path.join(gtsdb_raw_dir, 'gt.txt')) as f:
        for line in f:
            if not line.strip():
                continue
            name, x1, y1, x2, y2, cls = line.strip().split(';')
            gt[name].append((int(x1), int(y1), int(x2), int(y2), int(cls)))
    return gt


def split_of(name):
    # Offizieller Split: 0-599 Training, 600-899 Test. Die letzten 60 Trainingsbilder dienen als Validierung
    # während des Trainings, damit der Test-Split unberührt bleibt (wie in CNN_training.py).
    index = int(name[:5])
    if index < 540:
        return 'train'
    if index < 600:
        return 'val'
    return 'test'


def prepare_yolo_dataset(gt):
    """Schreibt GTSDB im YOLO-Format: images/<split>/*.png und labels/<split>/*.txt.
    Jede Label-Zeile: '0 x_mitte y_mitte breite hoehe' (normiert auf 0-1). Klasse 0 = Verkehrszeichen.
    Bilder ohne Zeichen bekommen eine leere Label-Datei und dienen als Negativbeispiele."""
    if os.path.exists(yolo_yaml):
        return
    print('Erzeuge YOLO-Datensatz ...')
    for split in ('train', 'val', 'test'):
        os.makedirs(os.path.join(yolo_dataset_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(yolo_dataset_dir, 'labels', split), exist_ok=True)

    for name, boxes in gt.items():
        split = split_of(name)
        stem = name[:5]
        # YOLO liest kein .ppm, daher als .png speichern
        img = cv2.imread(os.path.join(gtsdb_raw_dir, name))
        cv2.imwrite(os.path.join(yolo_dataset_dir, 'images', split, stem + '.png'), img)
        h, w = img.shape[:2]
        with open(os.path.join(yolo_dataset_dir, 'labels', split, stem + '.txt'), 'w') as f:
            for x1, y1, x2, y2, _ in boxes:
                f.write(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} '
                        f'{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')

    # Die yaml zuletzt schreiben: existiert sie, ist der Datensatz vollständig
    with open(yolo_yaml, 'w') as f:
        f.write(f'path: {yolo_dataset_dir.replace(os.sep, "/")}\n'
                'train: images/train\n'
                'val: images/val\n'
                'test: images/test\n'
                'names:\n'
                '  0: Verkehrszeichen\n')


# === YOLO-Training ===

def train_yolo():
    from ultralytics import YOLO

    model = YOLO('yolo26n.pt')   # auf COCO vortrainiert, wird nur feinjustiert
    model.train(data=yolo_yaml,
                imgsz=IMGSZ,
                epochs=EPOCHEN,
                batch=BATCH,
                patience=20,     # Early Stopping
                project=os.path.join(current_dir, 'runs'),
                name='gtsdb_detection',
                exist_ok=True)
    best = os.path.join(current_dir, 'runs', 'gtsdb_detection', 'weights', 'best.pt')
    shutil.copy(best, yolo_model_path)
    return YOLO(yolo_model_path)


def evaluate_yolo(model):
    """Detektionsgüte auf dem Test-Split (nur "Zeichen ja/nein", ohne Klassifikation)."""
    metrics = model.val(data=yolo_yaml, split='test', imgsz=IMGSZ,
                        project=os.path.join(current_dir, 'runs'), name='gtsdb_test', exist_ok=True)
    print(f'YOLO Test  Precision: {metrics.box.mp:.3f}  Recall: {metrics.box.mr:.3f}  '
          f'mAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}')


# === Pipeline YOLO -> CNN ===

def cut_box(img, box, rand=RAND):
    """Schneidet die Box mit etwas Rand aus, in Originalgröße."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 = max(0, int(x1 - rand * bw))
    y1 = max(0, int(y1 - rand * bh))
    x2 = min(img.shape[1], int(x2 + rand * bw))
    y2 = min(img.shape[0], int(y2 + rand * bh))
    return img[y1:y2, x1:x2]


def crop_box(img, box, rand=RAND):
    """Schneidet die Box mit etwas Rand aus und skaliert auf die Eingangsgröße des CNN."""
    crop = cut_box(img, box, rand)
    # Wie resize_img in CNN_training.py: INTER_AREA zum Verkleinern, INTER_LINEAR zum Vergrößern
    verkleinern = min(crop.shape[:2]) > CNN_GROESSE
    return cv2.resize(crop, (CNN_GROESSE, CNN_GROESSE),
                      interpolation=cv2.INTER_AREA if verkleinern else cv2.INTER_LINEAR)


def classify_crops(cnn, img, boxes):
    """Klassifiziert alle Boxen eines Bildes in einem Batch. Liefert (Klassen-IDs, Wahrscheinlichkeiten)."""
    if len(boxes) == 0:
        return np.array([], dtype=int), np.array([])
    crops = np.array([crop_box(img, b) for b in boxes])   # BGR, wie beim Training des CNN (cv2.imread)
    probs = cnn.predict(crops, verbose=0)
    return probs.argmax(axis=1), probs.max(axis=1)


def detect_and_classify(yolo, cnn, img, conf=CONF):
    """img: BGR-Bild. Liefert eine Liste von Dicts mit box, det_conf, klasse, klassen_prob.
    Enthält auch Treffer der Klasse SONSTIGES; wer nur die 43 Zeichen will, muss sie verwerfen."""
    result = yolo.predict(img, imgsz=IMGSZ, conf=conf, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()
    det_conf = result.boxes.conf.cpu().numpy()
    klassen, klassen_prob = classify_crops(cnn, img, boxes)
    return [dict(box=b, det_conf=float(c), klasse=int(k), klassen_prob=float(p))
            for b, c, k, p in zip(boxes, det_conf, klassen, klassen_prob)]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_pipeline(yolo, cnn, gt, iou_schwelle=0.5):
    """Bewertet die gesamte Pipeline auf dem Test-Split.
    - CNN allein: Genauigkeit auf den echten (Ground-Truth-)Boxen, zeigt die Lücke Synset -> echte Fotos.
    - Pipeline: Eine Detektion zählt als Treffer, wenn IoU >= 0.5 mit einem echten Zeichen;
      für Treffer wird zusätzlich geprüft, ob das CNN die richtige Klasse nennt.
    - Gesamt: ohne Treffer, die das CNN als Sonstiges verwirft, also das, was am Ende angezeigt wird."""
    test_names = [n for n in gt if split_of(n) == 'test']
    cnn_richtig = cnn_gesamt = 0
    tp = fp = fn = tp_klasse_richtig = verworfen_tp = verworfen_fp = 0
    bilder_richtig = 0   # Bildebene: "Zeichen vorhanden ja/nein" korrekt

    for name in test_names:
        img = cv2.imread(os.path.join(gtsdb_raw_dir, name))
        gt_boxes = gt[name]

        # CNN auf Ground-Truth-Boxen
        if gt_boxes:
            klassen, _ = classify_crops(cnn, img, [g[:4] for g in gt_boxes])
            cnn_richtig += int(np.sum(klassen == np.array([g[4] for g in gt_boxes])))
            cnn_gesamt += len(gt_boxes)

        # Gesamte Pipeline, gierige Zuordnung nach absteigender Detektions-Konfidenz
        detections = sorted(detect_and_classify(yolo, cnn, img), key=lambda d: -d['det_conf'])
        angezeigt = [d for d in detections if d['klasse'] != SONSTIGES]
        bilder_richtig += int(bool(angezeigt) == bool(gt_boxes))
        frei = list(range(len(gt_boxes)))
        for d in detections:
            ious = [iou(d['box'], gt_boxes[j][:4]) for j in frei]
            if ious and max(ious) >= iou_schwelle:
                j = frei.pop(int(np.argmax(ious)))
                tp += 1
                tp_klasse_richtig += int(d['klasse'] == gt_boxes[j][4])
                verworfen_tp += int(d['klasse'] == SONSTIGES)
            else:
                fp += 1
                verworfen_fp += int(d['klasse'] == SONSTIGES)
        fn += len(frei)

    print(f'\n=== Auswertung Test-Split ({len(test_names)} Bilder) ===')
    print(f'Bildebene "Zeichen ja/nein" korrekt: {bilder_richtig / len(test_names):.1%}')
    print(f'CNN auf echten Boxen:   Accuracy {cnn_richtig / max(cnn_gesamt, 1):.1%} ({cnn_richtig}/{cnn_gesamt})')
    print(f'YOLO-Detektion:         Precision {tp / max(tp + fp, 1):.1%}  Recall {tp / max(tp + fn, 1):.1%}')
    print(f'CNN auf YOLO-Treffern:  Accuracy {tp_klasse_richtig / max(tp, 1):.1%}')
    print(f'Als Sonstiges verworfen: {verworfen_fp} von {fp} Fehltreffern, {verworfen_tp} von {tp} echten Zeichen')
    print(f'Gesamt (Box + Klasse):  Precision '
          f'{tp_klasse_richtig / max(tp + fp - verworfen_tp - verworfen_fp, 1):.1%}  '
          f'Recall {tp_klasse_richtig / max(tp + fn, 1):.1%}')


def show_example(yolo, cnn, gt):
    """Zeigt ein zufälliges Testbild mit Zeichen: grün = Vorhersage, rot = Ground Truth."""
    name = random.choice([n for n in gt if split_of(n) == 'test' and gt[n]])
    img = cv2.imread(os.path.join(gtsdb_raw_dir, name))
    detections = [d for d in detect_and_classify(yolo, cnn, img) if d['klasse'] != SONSTIGES]

    vis = img.copy()
    for x1, y1, x2, y2, _ in gt[name]:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
    for d in detections:
        x1, y1, x2, y2 = d['box'].astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{class_labels[d['klasse']]} {d['klassen_prob']:.0%}"
        cv2.putText(vis, text, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    plt.figure(figsize=(14, 8))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f'{name}: {len(detections)} Zeichen erkannt (grün = Vorhersage, rot = Ground Truth)')
    plt.axis('off')
    plt.show()

    if not detections:
        print(f'{name}: kein Verkehrszeichen erkannt')
    for d in detections:
        print(f"{name}: Box {d['box'].astype(int).tolist()}  Detektion {d['det_conf']:.0%}  "
              f"-> {class_labels[d['klasse']]} ({d['klassen_prob']:.0%})")
    print('Wahr:', [class_labels[g[4]] for g in gt[name]])


# Main-Guard ist unter Windows nötig: die Dataloader von YOLO starten Unterprozesse, die diese Datei neu importieren.
if __name__ == '__main__':
    from tensorflow import keras
    from ultralytics import YOLO

    download_gtsdb()
    gt = read_ground_truth()
    prepare_yolo_dataset(gt)

    # Bereits trainiertes YOLO wiederverwenden; zum Neutrainieren traffic_sign_yolo.pt löschen
    if os.path.exists(yolo_model_path):
        yolo = YOLO(yolo_model_path)
    else:
        yolo = train_yolo()
    evaluate_yolo(yolo)

    if not os.path.exists(cnn_model_path):
        raise FileNotFoundError(f'{cnn_model_path} fehlt, bitte zuerst CNN_training.py ausführen.')
    cnn = keras.models.load_model(cnn_model_path)

    evaluate_pipeline(yolo, cnn, gt)
    show_example(yolo, cnn, gt)
