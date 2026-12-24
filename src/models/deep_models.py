import keras
import numpy as np
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix

from src.audio_utils import load_audio_fixed_length
from src.config import settings
from src.data import list_files, splitter
from src.features import extract_log_mel_spectrogram


def build_cnn(shape):
    return keras.Sequential([
        keras.Input(shape=shape),
        layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"), layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])


def build_mlp(size):
    return keras.Sequential([
        keras.Input(shape=(size,)),
        layers.Dense(256, activation="relu"), layers.Dropout(0.4),
        layers.Dense(64, activation="relu"), layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])


def train_deep_models(epochs: int = 15, batch_size: int = 32, max_per_class=None) -> dict:
    keras.utils.set_random_seed(42)
    paths, y, groups = list_files(max_per_class)
    specs = np.array([
        extract_log_mel_spectrogram(
            load_audio_fixed_length(p, settings.sample_rate, settings.clip_duration),
            settings.sample_rate, settings.n_fft, settings.hop_length, settings.n_mels)
        for p in paths])

    train_idx, test_idx = next(splitter(5).split(specs, y, groups))
    weights = {c: len(train_idx) / (2 * np.sum(y[train_idx] == c)) for c in (0, 1)}
    inputs = {"cnn": specs[..., np.newaxis], "mlp": specs.reshape(len(specs), -1)}
    builders = {"cnn": lambda x: build_cnn(x.shape[1:]), "mlp": lambda x: build_mlp(x.shape[1])}

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, X in inputs.items():
        model = builders[name](X)
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        model.fit(X[train_idx], y[train_idx], epochs=epochs, batch_size=batch_size,
                  class_weight=weights, verbose=2)
        pred = (model.predict(X[test_idx], verbose=0).ravel() >= 0.5).astype(int)
        report = classification_report(y[test_idx], pred, labels=[0, 1],
                                       target_names=["no_drone", "drone"], output_dict=True, zero_division=0)
        results[name] = {"test_accuracy": float(np.mean(pred == y[test_idx])), "drone": report["drone"],
                         "confusion_matrix": confusion_matrix(y[test_idx], pred, labels=[0, 1]).tolist()}
        model.save(settings.artifacts_dir / f"{name}_spectrogram.keras")
    return results
