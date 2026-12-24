from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Dict

import joblib
import keras
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from src.audio_utils import load_audio_fixed_length
from src.config import settings
from src.features import extract_log_mel_spectrogram, extract_mfcc
from src.models.deep_models import train_deep_models
from src.models.svm_pipeline import train_svm_for_feature

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(settings.base_dir / "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"wav"}
EXPECTED_MODEL_KEYS = {"svm_mfcc", "svm_lpcc", "cnn", "mlp"}
DB_PATH = settings.artifacts_dir / "predictions.db"
LIVE_INFERENCE_MODELS = {"svm_mfcc", "mlp", "cnn"}
AUTHORITATIVE_MODEL_WEIGHTS = {"svm_mfcc": 0.45, "mlp": 0.35, "cnn": 0.20}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _init_db() -> None:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                model_probabilities TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def _log_prediction(filename: str, result: Dict) -> None:
    if "error" in result:
        return
    _init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO prediction_logs (filename, label, confidence, model_probabilities) VALUES (?, ?, ?, ?)",
            (filename, result["final_label"], float(result["confidence_percent"]),
             json.dumps(result["model_details"])),
        )


def _load_models():
    loaders = {
        "svm_mfcc": (joblib.load, "svm_mfcc.joblib"),
        "svm_lpcc": (joblib.load, "svm_lpcc.joblib"),
        "cnn": (keras.models.load_model, "cnn_spectrogram.keras"),
        "mlp": (keras.models.load_model, "mlp_spectrogram.keras"),
    }
    loaded = {}
    for key, (load, name) in loaders.items():
        path = settings.artifacts_dir / name
        if path.exists():
            try:
                loaded[key] = load(path)
            except Exception as exc:
                app.logger.warning("Could not load %s: %s", name, exc)
    return loaded


MODELS = _load_models()


def predict_file(file_path: Path, realtime_mode: bool = False) -> dict:
    global MODELS
    if set(MODELS) != EXPECTED_MODEL_KEYS:
        MODELS = _load_models()
    if not set(MODELS) & LIVE_INFERENCE_MODELS:
        return {"error": "No trained models found. Run training first using: python train.py"}

    signal = load_audio_fixed_length(file_path, settings.sample_rate, settings.clip_duration)
    probs = {}
    if "svm_mfcc" in MODELS:
        mfcc = extract_mfcc(signal, settings.sample_rate, settings.n_mfcc,
                            settings.n_fft, settings.hop_length).reshape(1, -1)
        probs["svm_mfcc"] = float(MODELS["svm_mfcc"].predict_proba(mfcc)[0][1])

    if "mlp" in MODELS or "cnn" in MODELS:
        spec = extract_log_mel_spectrogram(signal, settings.sample_rate, settings.n_fft,
                                           settings.hop_length, settings.n_mels)
        if "cnn" in MODELS:
            probs["cnn"] = float(MODELS["cnn"].predict(spec[np.newaxis, ..., np.newaxis], verbose=0).ravel()[0])
        if "mlp" in MODELS:
            probs["mlp"] = float(MODELS["mlp"].predict(spec.reshape(1, -1), verbose=0).ravel()[0])

    weight_sum = sum(AUTHORITATIVE_MODEL_WEIGHTS[k] for k in probs)
    weights = {k: AUTHORITATIVE_MODEL_WEIGHTS[k] / weight_sum for k in probs}
    final_prob = float(sum(probs[k] * weights[k] for k in probs))

    # Lower threshold for realtime: room and phone-speaker audio is degraded.
    threshold = 0.38 if realtime_mode else 0.5
    label = "drone" if final_prob >= threshold else "no_drone"

    agreeing = sum((p >= threshold) == (label == "drone") for p in probs.values())
    confidence_percent = round(final_prob * 100, 2)
    certainty = confidence_percent if label == "drone" else 100 - confidence_percent
    confidence_level = "High" if certainty >= 85 else "Medium" if certainty >= 65 else "Low"

    model_details = {
        ("svm" if k == "svm_mfcc" else k): {
            "drone_probability_percent": round(p * 100, 2),
            "no_drone_probability_percent": round((1 - p) * 100, 2),
            "label": "drone" if p >= threshold else "no_drone",
            "weight": round(weights[k], 3),
        }
        for k, p in probs.items()
    }
    return {
        "final_label": label,
        "confidence_percent": confidence_percent,
        "no_drone_confidence_percent": round(100 - confidence_percent, 2),
        "confidence_level": confidence_level,
        "agreement_percent": round(100 * agreeing / len(probs), 1),
        "agreeing_models": agreeing,
        "total_models": len(probs),
        "explanation": f"Final decision is {label.replace('_', ' ')} with {confidence_level.lower()} confidence. "
                       f"{agreeing} of {len(probs)} models agree.",
        "model_details": model_details,
    }


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "audio" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400
    if not _allowed(file.filename):
        return jsonify({"error": "Only .wav files are supported"}), 400

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    filename = secure_filename(file.filename) or "audio.wav"
    file_path = Path(app.config["UPLOAD_FOLDER"]) / filename
    file.save(file_path)

    try:
        result = predict_file(file_path, realtime_mode=request.args.get("realtime", "0") == "1")
    except Exception as exc:
        return jsonify({"error": f"Could not process audio: {exc}"}), 400
    if "error" in result:
        return jsonify(result), 503
    _log_prediction(filename, result)
    return jsonify(result)


@app.route("/train-model", methods=["POST"])
def train_model():
    global MODELS
    selected = (request.get_json(silent=True) or {}).get("model", "svm")
    try:
        if selected == "svm":
            result = train_svm_for_feature("mfcc", k_folds=3)
        elif selected in {"mlp", "cnn"}:
            result = train_deep_models(epochs=3, batch_size=32)
        else:
            return jsonify({"error": "Unsupported model selection"}), 400
        MODELS = _load_models()
        return jsonify({"message": f"Training completed for {selected.upper()}.", "result": result})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    _init_db()
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1", port=int(os.getenv("FLASK_PORT", "5000")))
