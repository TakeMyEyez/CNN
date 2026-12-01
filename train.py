import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"

CLASS_FILE_NAMES = [
    "tshirt",
    "trousers",
    "pullover",
    "dress",
    "coat",
    "sandal",
    "shirt",
    "sneaker",
    "bag",
    "ankle_boot",
]

EPOCHS = 12
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42


def build_cnn():
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2), strides=2),
            tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2), strides=2),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )


def save_samples(x_test, y_test):
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for label, name in enumerate(CLASS_FILE_NAMES):
        index = int(np.flatnonzero(y_test == label)[0])
        Image.fromarray(x_test[index], mode="L").save(
            SAMPLES_DIR / f"{label}_{name}.png"
        )


def main():
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("TensorFlow:", tf.__version__)
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    print("Обучающая выборка:", x_train.shape, "| тестовая:", x_test.shape)

    save_samples(x_test, y_test)

    x_train = np.expand_dims(x_train.astype(np.float32) / 255, axis=-1)
    x_test = np.expand_dims(x_test.astype(np.float32) / 255, axis=-1)

    model = build_cnn()
    model.summary()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    started = time.time()
    history = model.fit(
        x_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VALIDATION_SPLIT,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )
    training_seconds = time.time() - started

    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Тестовая accuracy на Fashion-MNIST: {test_accuracy:.4%}")
    print(f"Тестовая loss на Fashion-MNIST: {test_loss:.4f}")

    model_path = MODELS_DIR / "fashion_mnist_cnn.keras"
    model.save(model_path)

    metrics = {
        "dataset": "Fashion-MNIST",
        "test_loss": round(float(test_loss), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "epochs_run": len(history.history["loss"]),
        "epochs_limit": EPOCHS,
        "batch_size": BATCH_SIZE,
        "validation_split": VALIDATION_SPLIT,
        "trainable_parameters": int(model.count_params()),
        "training_seconds": round(training_seconds, 1),
        "tensorflow_version": tf.__version__,
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    print("Сохранено:", model_path, "|", MODELS_DIR / "metrics.json")


if __name__ == "__main__":
    main()
