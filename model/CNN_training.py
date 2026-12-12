import os

# TensorFlow kann ab 2.11 unter nativem Windows nicht auf der GPU rechnen. Keras 3 rechnet darum hier
# über PyTorch (CUDA). Muss vor dem ersten Keras-Import gesetzt werden.
os.environ["KERAS_BACKEND"] = "torch"

import torch
import cv2
import numpy as np
import keras
from keras import layers
import matplotlib.pyplot as plt
import random
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Abbrechen statt still auf der CPU zu trainieren.
if not torch.cuda.is_available():
    raise RuntimeError("Keine CUDA-GPU gefunden. PyTorch mit CUDA installieren: "
                       "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
print("Training auf GPU:", torch.cuda.get_device_name(0))

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
dataset_dir = os.path.join(parent_dir, 'data', 'dataset', 'SynsetSignsetGermany', 'SynsetSignsetGermany')
folder_path = os.path.join(dataset_dir, 'Cycles')
csv_dir = os.path.join(dataset_dir, 'CsvFiles')

# Ordner heißen "<id>_<Name>", z.B. "0_Geschwindigkeit20". Die IDs 0-42 entsprechen den 43 GTSRB-Klassen.
# class_labels[id] liefert den Namen zur Klassen-ID.
class_labels = sorted(
    (d for d in os.listdir(folder_path)
     if os.path.isdir(os.path.join(folder_path, d)) and int(d.split('_')[0]) < 43),
    key=lambda d: int(d.split('_')[0])
)

def load_split(csv_name):
    """Lädt die Bilder, die in einer Split-CSV des Datensatzes stehen.
    Jede Zeile ist ein relativer Pfad wie 'Cycles\\0_Geschwindigkeit20\\0_cycles.png'."""
    x, y = [], []
    with open(os.path.join(csv_dir, csv_name)) as f:
        for line in f:
            rel_path = line.strip()
            if not rel_path:
                continue
            # In den CSVs ist je eine Zeile abgeschnitten ('300_cycles.pn'), daher die Endung immer neu setzen.
            rel_path = os.path.splitext(rel_path)[0] + '.png'
            parts = rel_path.split('\\')
            img_path = os.path.join(dataset_dir, *parts)
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f'Bild aus {csv_name} nicht lesbar: {img_path}')
            img = cv2.resize(img, (64, 64))  # auf 64x64 skalieren
            x.append(img)
            y.append(int(parts[1].split('_')[0]))  # Klassen-ID aus dem Ordnernamen
    return np.array(x), np.array(y)

# Vorgegebener Split des Datensatzes (400 Train / 100 Val pro Klasse, keine Überschneidung).
# Einen separaten Test-Split gibt es im Datensatz nicht, daher dient der Val-Split als Testmenge.
x_train, y_train = load_split('cyclesGTSRB_train.csv')
x_test, y_test = load_split('cyclesGTSRB_val.csv')

# === Training ===

def conv_block(x, filter):
    for _ in range(2):
        x = layers.Conv2D(filter, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    return layers.MaxPooling2D(2)(x)

anzahl_klassen = 43

eingang = keras.Input(shape=(64, 64, 3))
x = layers.Rescaling(1/255)(eingang)
x = conv_block(x, 32)    # 64 -> 32
x = conv_block(x, 64)    # 32 -> 16
x = conv_block(x, 128)   # 16 -> 8
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
ausgang = layers.Dense(anzahl_klassen, activation="softmax")(x)

model = keras.Model(eingang, ausgang)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",   # gehört zu softmax
              metrics=["accuracy"])
model.summary()

# Validierung während des Trainings: 10 % aus dem Train-Split, damit der Test-Split unberührt bleibt.
# shuffle=True mischt nur die Batches, nicht die Auswahl für validation_split (das sind immer die letzten 10 %).
# Darum vorher einmal mischen, sonst bestünde die Validierung nur aus den letzten Klassen.
rng = np.random.default_rng(42)
perm = rng.permutation(len(x_train))
x_train, y_train = x_train[perm], y_train[perm]

early_stopping = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

history = model.fit(x_train, y_train,
                    epochs=30,
                    batch_size=64,
                    validation_split=0.1,
                    callbacks=[early_stopping])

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
mat_nn1 = confusion_matrix(y_test, y_pred, labels=range(anzahl_klassen))

plt.figure(figsize=(14, 12))
# Bei 43 Klassen wären Zahlen in jeder Zelle unlesbar, daher nur Farbe; Achsen zeigen die Klassen-IDs.
sns.heatmap(mat_nn1, square=True, annot=False, cbar=True,
            xticklabels=range(anzahl_klassen), yticklabels=range(anzahl_klassen))
plt.title('Confusion matrix of the classifier')
plt.xlabel('Predicted Value')
plt.ylabel('Actual Value')
plt.show()

# Model speichern

model.save(os.path.join(current_dir, 'traffic_sign_model.keras'))