"""Echte Schild-Ausschnitte aus eigenen Fahrvideos: Ordner, Aufteilung in Training/Test und Laden.

    data/fahrvideos/            hier die Fahrvideos ablegen (fahrt1.mp4, fahrt2.mov, ...)
    data/vorsortiert/<Klasse>/  vom CNN automatisch einsortiert, noch ungeprüft (ausschnitte_sammeln.py)
    data/daten_echt/<Klasse>/   von Hand geprüft; nur diese Bilder benutzt CNN_training.py

Die Ordner anlegen: python model/echte_daten.py
"""
import os
import re

import cv2
import numpy as np

from yolo_bb_detection import class_labels, parent_dir

fahrvideos_dir = os.path.join(parent_dir, 'data', 'fahrvideos')
vorsortiert_dir = os.path.join(parent_dir, 'data', 'vorsortiert')
daten_echt_dir = os.path.join(parent_dir, 'data', 'daten_echt')

# Fahrten (Dateiname des Videos ohne Endung), die nur zum Testen dienen und nie ins Training kommen.
# Nach Fahrten trennen, nicht nach Bildern: Sonst landet dasselbe Schild aus zwei benachbarten Bildern
# in beiden Teilen, und die Testgenauigkeit sieht besser aus, als sie ist.
TEST_FAHRTEN = {'IMG_2082'}

BILD_ENDUNGEN = ('.png', '.jpg', '.jpeg')


def ordner_anlegen():
    for ordner in (fahrvideos_dir, vorsortiert_dir, *(os.path.join(daten_echt_dir, k) for k in class_labels)):
        os.makedirs(ordner, exist_ok=True)


def fahrt_von(datei):
    """'fahrt1_f000120_0.png' -> 'fahrt1'. Von Hand abgelegte Bilder ohne dieses Muster: ganzer Name ohne Endung."""
    stamm = os.path.splitext(datei)[0]
    treffer = re.fullmatch(r'(.+)_f\d+_\d+', stamm)
    return treffer.group(1) if treffer else stamm


def bilder_in(ordner):
    """Liefert (Klassen-ID, Klassenordner, Dateiname) für alle Bilder in <ordner>/<ID>_<Name>/."""
    for klasse, label in enumerate(class_labels):
        klassen_ordner = os.path.join(ordner, label)
        if os.path.isdir(klassen_ordner):
            for datei in sorted(os.listdir(klassen_ordner)):
                if datei.lower().endswith(BILD_ENDUNGEN):
                    yield klasse, klassen_ordner, datei


def lade_daten_echt(resize):
    """Lädt data/daten_echt/. Liefert (x_train, y_train), (x_test, y_test), aufgeteilt nach TEST_FAHRTEN.
    resize: Funktion, die einen Ausschnitt auf die Eingangsgröße des CNN bringt."""
    teile = {False: ([], []), True: ([], [])}
    for klasse, ordner, datei in bilder_in(daten_echt_dir):
        img = cv2.imread(os.path.join(ordner, datei))
        if img is None:
            raise FileNotFoundError(f'Bild nicht lesbar: {os.path.join(ordner, datei)}')
        x, y = teile[fahrt_von(datei) in TEST_FAHRTEN]
        x.append(resize(img))
        y.append(klasse)
    return [(np.array(x, dtype=np.uint8).reshape(-1, *resize(np.zeros((8, 8, 3), np.uint8)).shape),
             np.array(y, dtype=int)) for x, y in (teile[False], teile[True])]


if __name__ == '__main__':
    ordner_anlegen()
    print('Ordner angelegt:', daten_echt_dir)
