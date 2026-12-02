"""Five-fold internal diagnostic on the official MIT-BIH training file."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from data import dl_input, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import tensorflow as tf
    from models import BUILD
    from training import run_job
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.keras.utils.set_random_seed(42)
    x, y = load(args.training_csv)
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    reports = []
    args.output.mkdir(parents=True, exist_ok=False)
    for fold, (fit, val) in enumerate(folds.split(x, y), 1):
        tf.keras.backend.clear_session()
        model = BUILD["HiMTAN"]((187, 2), 5)
        tag = f"fold_{fold}"
        xv = dl_input(x[val])
        run_job(tag, model, dl_input(x[fit]), y[fit], xv, y[val], xv, y[val], 5,
                "focal", 42, args.output, dict(Fold=fold), epochs=18)
        pred = np.load(args.output / "pred" / f"{tag}_proba.npy").argmax(1)
        report = classification_report(y[val], pred, output_dict=True, zero_division=0)
        np.save(args.output / f"{tag}_indices.npy", val)
        reports.extend(dict(Fold=fold, Class=c, **report[str(c)]) for c in range(5))
    pd.DataFrame(reports).to_csv(args.output / "classification_reports.csv", index=False)


if __name__ == "__main__":
    main()
