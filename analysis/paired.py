"""Paired accuracy and macro-F1 comparisons of predictions on identical beats."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("comparators", type=Path, nargs="+")
    p.add_argument("--resamples", type=int, default=2000)
    args = p.parse_args()
    y = np.load(args.labels)
    def classes(path):
        a = np.load(path)
        a = a.argmax(1) if a.ndim == 2 else a
        if a.shape != y.shape or not np.isin(a, np.arange(5)).all():
            raise ValueError(f"Incompatible predictions: {path}")
        return a
    def mf1(a, ix):
        cm = np.bincount(5*y[ix]+a[ix], minlength=25).reshape(5,5)
        return np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1))
    ref = classes(args.reference)
    rows = []
    for path in args.comparators:
        b = classes(path)
        wins = int(((ref == y) & (b != y)).sum())
        losses = int(((ref != y) & (b == y)).sum())
        rng = np.random.default_rng(42)
        draws = []
        for _ in range(args.resamples):
            ix = rng.integers(len(y), size=len(y))
            draws.append(100*(mf1(ref, ix)-mf1(b, ix)))
        lo, hi = np.percentile(draws, [2.5,97.5])
        rows.append(dict(comparator=path.name, reference_only=wins, comparator_only=losses,
                         p=binomtest(wins, wins+losses).pvalue if wins+losses else 1.,
                         bootstrap_mean_points=np.mean(draws), lo=lo, hi=hi))
    df = pd.DataFrame(rows).sort_values("p")
    df["holm_p"] = np.minimum(1,np.maximum.accumulate(df.p.to_numpy()*np.arange(len(df),0,-1)))
    print(df.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
