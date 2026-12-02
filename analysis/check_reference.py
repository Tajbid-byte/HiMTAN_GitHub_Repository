"""Recalculate two manuscript results from the bundled reference files."""
from pathlib import Path

import numpy as np
import pandas as pd

reference = Path(__file__).resolve().parents[1] / "reference"
cm = pd.read_csv(reference / "official_confusion_seed42.csv", index_col=0).to_numpy()
accuracy = 100 * cm.trace() / cm.sum()
macro_f1 = 100 * np.mean(2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
reports = pd.read_csv(reference / "S1_cv_per_fold_per_class.csv")
himtan = reports.loc[reports.Model == "HiMTAN"]
folds = himtan.groupby("Fold").F1.mean()
assert cm.sum() == 21892 and himtan.Support.sum() == 87554
assert len(folds) == 5 and len(himtan) == 25
np.testing.assert_allclose([accuracy, macro_f1, folds.mean(), folds.std()],
                           [98.81, 93.07, 90.22, 0.75], atol=0.005, rtol=0)
print(f"Official test: accuracy {accuracy:.2f}%, macro-F1 {macro_f1:.2f}%")
print(f"Internal five-fold macro-F1: {folds.mean():.2f} +/- {folds.std():.2f}%")
