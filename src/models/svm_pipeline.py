import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.audio_utils import load_audio_fixed_length
from src.config import settings
from src.data import list_files, splitter
from src.features import extract_lpcc, extract_mfcc


def train_svm_for_feature(feature: str, k_folds: int = 5, max_per_class=None) -> dict:
    paths, y, groups = list_files(max_per_class)
    rows = []
    for p in paths:
        s = load_audio_fixed_length(p, settings.sample_rate, settings.clip_duration)
        if feature == "mfcc":
            rows.append(extract_mfcc(s, settings.sample_rate, settings.n_mfcc, settings.n_fft, settings.hop_length))
        else:
            rows.append(extract_lpcc(s, settings.sample_rate, settings.lpc_order, settings.n_fft, settings.hop_length))
    X = np.array(rows)

    # cubic kernel, as in the documentation
    model = make_pipeline(StandardScaler(), SVC(kernel="poly", degree=3, coef0=1, probability=True,
                                                class_weight="balanced", random_state=42))
    pred = cross_val_predict(model, X, y, groups=groups, cv=splitter(k_folds))
    report = classification_report(y, pred, target_names=["no_drone", "drone"], output_dict=True, zero_division=0)
    matrix = confusion_matrix(y, pred).tolist()

    model.fit(X, y)
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, settings.artifacts_dir / f"svm_{feature}.joblib")
    return {"accuracy": report["accuracy"], "drone": report["drone"], "confusion_matrix": matrix}
