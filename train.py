import argparse
import json

from src.config import settings
from src.models.deep_models import train_deep_models
from src.models.svm_pipeline import train_svm_for_feature

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--max-per-class", type=int, default=None)
    args = parser.parse_args()

    results = {f"svm_{f}": train_svm_for_feature(f, args.folds, args.max_per_class) for f in ("mfcc", "lpcc")}
    results.update(train_deep_models(args.epochs, 32, args.max_per_class))

    (settings.artifacts_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
