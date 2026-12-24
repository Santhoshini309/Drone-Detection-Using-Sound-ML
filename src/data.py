import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.config import settings


def list_files(max_per_class=None):
    """Returns file paths, labels (1 = drone) and the source-recording id of each clip."""
    paths, labels, groups = [], [], []
    rng = np.random.default_rng(42)
    for label, folder in ((0, "no_drone"), (1, "drone")):
        files = sorted((settings.dataset_dir / folder).rglob("*.wav"))
        if not files:
            raise FileNotFoundError(f"No .wav files in dataset/{folder}")
        if max_per_class and len(files) > max_per_class:
            files = [files[i] for i in rng.choice(len(files), max_per_class, replace=False)]
        paths += files
        labels += [label] * len(files)
        # clips cut from one recording must stay on the same side of a split
        groups += [f"{folder}:{f.stem.split('-')[0]}" for f in files]
    return paths, np.array(labels), np.array(groups)


def splitter(k):
    return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
