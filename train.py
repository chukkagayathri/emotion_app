"""Train a CNN on FER-2013 (6 classes; 'disgust' is excluded) and write evaluation metrics.

Expected folder layout (Kaggle "FER-2013" image version):
    data/fer2013/train/{angry,disgust,fear,happy,neutral,sad,surprise}/*.png
    data/fer2013/test/{...same...}/*.png
Usage: python train.py --data data/fer2013 --epochs 60
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

FOLDERS = ["angry", "fear", "happy", "neutral", "sad", "surprise"]        # alphabetical = Keras order
LABELS = ["angry", "fearful", "happy", "neutral", "sad", "surprised"]     # display names, same order


def build_model():
    inp = layers.Input((48, 48, 1))
    x = layers.Rescaling(1 / 255.0)(inp)
    x = layers.RandomFlip("horizontal")(x)       # augmentation layers only act during training
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.1)(x)
    for f in (32, 64, 128, 256):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPool2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    return models.Model(inp, layers.Dense(len(LABELS), activation="softmax")(x))


def load(path, **kw):
    return tf.keras.utils.image_dataset_from_directory(
        path, class_names=FOLDERS, color_mode="grayscale", image_size=(48, 48), batch_size=64, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/fer2013")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    root, out = Path(a.data), Path("models")
    out.mkdir(exist_ok=True)

    train = load(root / "train", validation_split=0.1, subset="training", seed=42)
    val = load(root / "train", validation_split=0.1, subset="validation", seed=42)
    test = load(root / "test", shuffle=False)
    y_train = np.concatenate([y.numpy() for _, y in train])
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=y_train)))

    model = build_model()
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", ["accuracy"])
    cbs = [tf.keras.callbacks.ModelCheckpoint(str(out / "emotion_cnn.keras"), monitor="val_accuracy", save_best_only=True),
           tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
           tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5)]
    model.fit(train.prefetch(2), validation_data=val.prefetch(2), epochs=a.epochs, class_weight=cw, callbacks=cbs)
    model.save(out / "emotion_cnn.keras")                       # best weights (restored by EarlyStopping)
    (out / "labels.json").write_text(json.dumps(LABELS))

    y_true = np.concatenate([y.numpy() for _, y in test])
    y_pred = np.argmax(model.predict(test, verbose=0), axis=1)
    rep = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_avg": rep["macro avg"],
               "weighted_avg": rep["weighted avg"], "per_class": {l: rep[l] for l in LABELS},
               "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(), "labels": LABELS,
               "test_samples": int(len(y_true))}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(classification_report(y_true, y_pred, target_names=LABELS, zero_division=0))
    print("Confusion matrix (rows=true):\n", np.array(metrics["confusion_matrix"]))


if __name__ == "__main__":
    main()
