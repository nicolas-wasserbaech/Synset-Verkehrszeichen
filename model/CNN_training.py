import os

# TensorFlow kann ab 2.11 unter nativem Windows nicht auf der GPU rechnen. Keras 3 rechnet darum hier
# über PyTorch (CUDA). Muss vor dem ersten Keras-Import gesetzt werden.
os.environ["KERAS_BACKEND"] = "torch"

import collections

import torch
import cv2
import numpy as np
import keras
from keras import layers
import matplotlib.pyplot as plt
import random
import seaborn as sns
from sklearn.metrics import confusion_matrix

from echte_daten import lade_daten_echt
from yolo_bb_detection import (SONSTIGES, class_labels, crop_box, download_gtsdb, gtsdb_raw_dir, read_ground_truth,
                               split_of)

# Abbrechen statt still auf der CPU zu trainieren.
if not torch.cuda.is_available():
    raise RuntimeError("Keine CUDA-GPU gefunden. PyTorch mit CUDA installieren: "
                       "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
print("Training auf GPU:", torch.cuda.get_device_name(0))

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dataset_dir = os.path.join(parent_dir, 'data', 'dataset', 'SynsetSignsetGermany', 'SynsetSignsetGermany')
csv_dir = os.path.join(dataset_dir, 'CsvFiles')

# Klassen des CNN: 0-42 sind die 43 GTSRB-Zeichen (gleiche IDs wie im Synset-Datensatz), 43 ist "Sonstiges".
# Ohne Sonstiges müsste das CNN jedes unbekannte Schild einem der 43 Zeichen zuordnen. Als Beispiele dienen
# die übrigen Synset-Klassen 43-210, vor allem die Halteverbote, und die eigenen Bilder in data/daten_echt/.
HALTEVERBOTE = (193, 194, 195, 196)
# Weder bekannt noch Sonstiges: fast gleich wie eines der 43 Zeichen und mit praktisch gleicher Bedeutung
# (gespiegelte Warnschilder, Verengungen, Pfeile "hier rechts/links", Beginn Tempo-30-/Tempo-20-Zone).
# Als Sonstiges würden sie dem CNN auch die echten Zeichen abtrainieren.
NICHT_VERWENDEN = (49, 50, 51, 52, 53, 54, 55, 79, 80, 123, 124)
# Bilder je übriger Synset-Klasse (Halteverbote: alle 400). Mehr macht Sonstiges zu stark: Mit 60 statt 20 gingen
# auf den GTSDB-Testbildern mehr bekannte Zeichen verloren.
JE_SONSTIGES_KLASSE = 20
GTSDB_WIEDERHOLUNGEN = 3   # echte GTSDB-Zeichen mehrfach verwenden, sonst gehen sie unter den Synset-Bildern unter

def resize_img(img, groesse=64):
    # INTER_AREA mittelt beim Verkleinern über alle Pixel, so bleiben Details wie Ziffern erhalten.
    # Zum Vergrößern ist INTER_LINEAR besser. yolo_bb_detection.py muss genauso skalieren.
    verkleinern = min(img.shape[:2]) > groesse
    return cv2.resize(img, (groesse, groesse), interpolation=cv2.INTER_AREA if verkleinern else cv2.INTER_LINEAR)

def load_split(csv_name, je_sonstiges_klasse):
    """Lädt die Bilder, die in einer Split-CSV des Datensatzes stehen.
    Jede Zeile ist ein relativer Pfad wie 'Cycles\\0_Geschwindigkeit20\\0_cycles.png'.
    Liefert Bilder, Klassen-IDs des CNN und die ursprünglichen Synset-IDs."""
    x, y, synset_ids = [], [], []
    geladen = collections.Counter()
    with open(os.path.join(csv_dir, csv_name)) as f:
        for line in f:
            rel_path = line.strip()
            if not rel_path:
                continue
            # In den CSVs ist je eine Zeile abgeschnitten ('300_cycles.pn'), daher die Endung immer neu setzen.
            rel_path = os.path.splitext(rel_path)[0] + '.png'
            parts = rel_path.split('\\')
            synset_id = int(parts[1].split('_')[0])  # Klassen-ID aus dem Ordnernamen
            if synset_id in NICHT_VERWENDEN:
                continue
            if synset_id >= SONSTIGES and synset_id not in HALTEVERBOTE and geladen[synset_id] >= je_sonstiges_klasse:
                continue
            geladen[synset_id] += 1
            img_path = os.path.join(dataset_dir, *parts)
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f'Bild aus {csv_name} nicht lesbar: {img_path}')
            x.append(resize_img(img))  # auf 64x64 skalieren
            y.append(min(synset_id, SONSTIGES))
            synset_ids.append(synset_id)
    return np.array(x), np.array(y), np.array(synset_ids)

# Vorgegebener Split des Datensatzes (400 Train / 100 Val pro Klasse, keine Überschneidung).
# Einen separaten Test-Split gibt es im Datensatz nicht, daher dient der Val-Split als Testmenge.
x_train, y_train, _ = load_split('cyclesAll_train.csv', JE_SONSTIGES_KLASSE)
x_test, y_test, synset_test = load_split('cyclesAll_val.csv', JE_SONSTIGES_KLASSE // 4)

def lade_gtsdb_zeichen():
    """Echte Zeichen aus den GTSDB-Trainingsbildern (0-539). Ohne sie verwirft das CNN gut lesbare echte Zeichen
    als Sonstiges, weil es nur künstliche Bilder kennt. Die Testbilder 600-899 bleiben unberührt."""
    download_gtsdb()
    x, y = [], []
    for name, boxen in read_ground_truth().items():
        if boxen and split_of(name) == 'train':
            img = cv2.imread(os.path.join(gtsdb_raw_dir, name))
            for *box, klasse in boxen:
                x.append(crop_box(img, box))
                y.append(klasse)
    return np.array(x), np.array(y)

x_gtsdb, y_gtsdb = lade_gtsdb_zeichen()

# Eigene Ausschnitte aus Fahrvideos (ausschnitte_sammeln.py), aufgeteilt nach Fahrten
(x_echt, y_echt), (x_echt_test, y_echt_test) = lade_daten_echt(resize_img)
print(f'Echte Bilder: {len(x_gtsdb)} aus GTSDB, {len(x_echt)} eigene (Training), {len(x_echt_test)} eigene (Test)')

# === Training ===

def conv_block(x, filter):
    for _ in range(2):
        x = layers.Conv2D(filter, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return layers.MaxPooling2D(2)(x)

anzahl_klassen = len(class_labels)   # 43 Zeichen + Sonstiges

def augmentieren(x):
    """Verändert jedes Bild eines Batches (N, H, W, 3; Werte 0-255) zufällig, direkt auf der GPU.
    Kein Spiegeln, sonst würde z.B. aus "Fahrtrichtung rechts" "Fahrtrichtung links"."""
    n = len(x)
    def zufall(grenze, *form):   # gleichverteilt in [-grenze, grenze]
        return (torch.rand(n, *form, device=x.device) * 2 - 1) * grenze

    winkel = torch.deg2rad(zufall(11))     # bis 11 Grad drehen
    zoom = 1 + zufall(0.15)                # bis 15 % größer/kleiner
    cos, sin = torch.cos(winkel) * zoom, torch.sin(winkel) * zoom
    tx, ty = zufall(0.2), zufall(0.2)      # bis 10 % verschieben (Koordinaten gehen von -1 bis 1)
    theta = torch.stack([torch.stack([cos, -sin, tx], dim=1), torch.stack([sin, cos, ty], dim=1)], dim=1)
    x = x.permute(0, 3, 1, 2)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)

    mittel = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mittel) * (1 + zufall(0.3, 1, 1, 1)) + mittel   # Kontrast bis 30 %
    x = x + zufall(0.2 * 255, 1, 1, 1)                       # Helligkeit bis 20 %
    return x.clamp(0, 255).permute(0, 2, 3, 1)

class TrainingsDaten(keras.utils.PyDataset):
    """Liefert die Trainingsbatches, in jeder Epoche neu gemischt und neu augmentiert."""
    def __init__(self, x, y, batch_size):
        super().__init__()
        self.x, self.y, self.batch_size = x, y, batch_size
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.x) / self.batch_size))

    def on_epoch_end(self):
        self.reihenfolge = np.random.permutation(len(self.x))

    def __getitem__(self, i):
        idx = self.reihenfolge[i * self.batch_size:(i + 1) * self.batch_size]
        return augmentieren(torch.from_numpy(self.x[idx]).cuda().float()), self.y[idx]

eingang = keras.Input(shape=(64, 64, 3))
x = layers.Rescaling(1/255)(eingang)
x = conv_block(x, 32)    # 64 -> 32
x = conv_block(x, 64)    # 32 -> 16
x = conv_block(x, 128)   # 16 -> 8
x = conv_block(x, 256)   # 8 -> 4
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
ausgang = layers.Dense(anzahl_klassen, activation="softmax")(x)

model = keras.Model(eingang, ausgang)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",   # gehört zu softmax
              metrics=["accuracy"])
model.summary()

# Validierung während des Trainings: 10 % aus dem Train-Split, damit der Test-Split unberührt bleibt.
# Die Bilder sind nach Klassen sortiert, daher zufällig auswählen. Die Validierung wird nicht augmentiert.
perm = np.random.default_rng(42).permutation(len(x_train))
anzahl_val = len(x_train) // 10
x_val, y_val = x_train[perm[:anzahl_val]], y_train[perm[:anzahl_val]]
# Echte Bilder nur ins Training: Vom selben Schild gibt es viele ähnliche Bilder, sie wären sonst in beiden Teilen.
trainings_daten = TrainingsDaten(np.concatenate([x_train[perm[anzahl_val:]], x_echt] + [x_gtsdb] * GTSDB_WIEDERHOLUNGEN),
                                 np.concatenate([y_train[perm[anzahl_val:]], y_echt] + [y_gtsdb] * GTSDB_WIEDERHOLUNGEN), batch_size=64)

# Lernrate verkleinern, wenn der Validierungs-Loss 3 Epochen stagniert. Early Stopping wartet länger (10 Epochen),
# damit die kleinere Lernrate noch wirken kann.
reduce_lr = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-5, verbose=1)
early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

# Die Accuracy pro Epoche wird auf augmentierten Bildern gemessen und kann daher unter val_accuracy liegen.
history = model.fit(trainings_daten,
                    epochs=60,
                    validation_data=(x_val, y_val),
                    callbacks=[reduce_lr, early_stopping])

train_loss, train_acc = model.evaluate(x_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

print("Train Accuracy score:", train_acc)
print("Test Accuracy score:", test_acc)

# Visualisierung
history_dict = history.history

# Loss Werte für Training und Validierung extrahieren
loss_values = history_dict['loss']
val_loss_values = history_dict['val_loss']

# Accuracy Werte für Training und Validierung extrahieren
acc_values = history_dict['accuracy']
val_acc_values = history_dict['val_accuracy']

epochs = range(1, len(loss_values) + 1)

plt.plot(epochs, loss_values, 'bo', label='Training loss')
plt.plot(epochs, val_loss_values, 'b', label='Validation loss')
plt.title('Training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()

# Darstellung der Training und Validation Accuracy
plt.plot(epochs, acc_values, 'bo', label='Training acc')
plt.plot(epochs, val_acc_values, 'b', label='Validation acc')
plt.title('Training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.show()

# zufälliges Bild klassifizieren

img_num = random.randint(0, len(x_test)-1)

img_test = x_test[img_num]
img_test_label = y_test[img_num]
pred_prob = model.predict(np.expand_dims(img_test, axis=0), verbose=0)[0]
pred_label = int(np.argmax(pred_prob))

plt.imshow(cv2.cvtColor(img_test, cv2.COLOR_BGR2RGB))  # cv2 lädt BGR, matplotlib erwartet RGB
plt.title(f"Vorhersage: {class_labels[pred_label]}\nWahr: {class_labels[img_test_label]}")
plt.axis('off')
plt.show()
print(f"Vorhergesagt: {class_labels[pred_label]} ({pred_prob[pred_label]:.1%})")
print("Wahres Label:", class_labels[img_test_label])

# Evaluation mit Confusion Matrix

y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)

# Halteverbote und Sonstiges gezielt prüfen: In der Gesamtgenauigkeit fallen sie kaum auf.
def auswertung_sonstiges(titel, wahr, vorhersage):
    bekannt, sonst = wahr != SONSTIGES, wahr == SONSTIGES
    print(f'\n=== {titel} ===')
    if bekannt.any():
        print(f'Bekannte Zeichen richtig: {np.mean(vorhersage[bekannt] == wahr[bekannt]):.1%}, '
              f'fälschlich als Sonstiges verworfen: {np.mean(vorhersage[bekannt] == SONSTIGES):.1%}')
    if sonst.any():
        print(f'Sonstiges verworfen:      {np.mean(vorhersage[sonst] == SONSTIGES):.1%} von {sonst.sum()}')
        for k, n in collections.Counter(vorhersage[sonst & (vorhersage != SONSTIGES)]).most_common(5):
            print(f'  {n:4d}x stattdessen {class_labels[k]}')

auswertung_sonstiges('Synset-Test, alle Klassen', y_test, y_pred)
halteverbot = np.isin(synset_test, HALTEVERBOTE)
auswertung_sonstiges('Synset-Test, nur Halteverbote', y_test[halteverbot], y_pred[halteverbot])
if len(x_echt_test):
    auswertung_sonstiges('Echte Ausschnitte (TEST_FAHRTEN)', y_echt_test,
                         np.argmax(model.predict(x_echt_test, verbose=0), axis=1))

mat_nn1 = confusion_matrix(y_test, y_pred, labels=range(anzahl_klassen))

plt.figure(figsize=(14, 12))
# Bei 44 Klassen wären Zahlen in jeder Zelle unlesbar, daher nur Farbe; Achsen zeigen die Klassen-IDs.
sns.heatmap(mat_nn1, square=True, annot=False, cbar=True,
            xticklabels=range(anzahl_klassen), yticklabels=range(anzahl_klassen))
plt.title('Confusion matrix of the classifier')
plt.xlabel('Predicted Value')
plt.ylabel('Actual Value')
plt.show()

# Model speichern

model.save(os.path.join(current_dir, 'traffic_sign_model.keras'))