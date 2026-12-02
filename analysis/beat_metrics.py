"""Official beat-level metrics and percentile bootstrap intervals."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, roc_auc_score, average_precision_score)
from sklearn.preprocessing import label_binarize

def safe_auc(y_true, y_proba, num_classes):
    try:
        yb = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes==2: return roc_auc_score(y_true, y_proba[:,1])
        return roc_auc_score(yb, y_proba, average="macro", multi_class="ovr")
    except Exception: return np.nan

def safe_auprc(y_true, y_proba, num_classes):
    try:
        yb = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes==2: return average_precision_score(y_true, y_proba[:,1])
        return average_precision_score(yb, y_proba, average="macro")
    except Exception: return np.nan

def evaluate_predictions(y_true, y_pred, y_proba=None, num_classes=5):
    out = {
        "Accuracy":         accuracy_score(y_true, y_pred),
        "Macro_Precision":  precision_score(y_true,y_pred,average="macro",zero_division=0),
        "Macro_Recall":     recall_score(y_true,y_pred,average="macro",zero_division=0),
        "Macro_F1":         f1_score(y_true,y_pred,average="macro",zero_division=0),
        "Weighted_F1":      f1_score(y_true,y_pred,average="weighted",zero_division=0),
        "MCC":              matthews_corrcoef(y_true,y_pred),
        "Cohen_Kappa":      cohen_kappa_score(y_true,y_pred),
        "AUROC_Macro_OVR":  safe_auc(y_true,y_proba,num_classes)  if y_proba is not None else np.nan,
        "AUPRC_Macro":      safe_auprc(y_true,y_proba,num_classes) if y_proba is not None else np.nan,
    }
    return out

def bootstrap_ci(y_true, y_pred, y_proba, num_classes, n_iter=1000, seed=42):
    rng  = np.random.default_rng(seed)
    rows = []
    n    = len(y_true)
    for _ in range(n_iter):
        idx = rng.integers(0,n,n)
        rows.append(evaluate_predictions(
            y_true[idx],y_pred[idx],
            y_proba[idx] if y_proba is not None else None,
            num_classes=num_classes))
    df = pd.DataFrame(rows)
    return pd.DataFrame([{
        "Metric":c,"Mean":df[c].mean(),
        "Lower_95CI":df[c].quantile(0.025),
        "Upper_95CI":df[c].quantile(0.975)
    } for c in df.columns])


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels")
    p.add_argument("probabilities")
    p.add_argument("--resamples",type=int,default=1000)
    a=p.parse_args()
    y=np.load(a.labels)
    probs=np.load(a.probabilities)
    if probs.shape!=(len(y),5) or not np.isfinite(probs).all():
        raise ValueError("Expected one five-class probability vector per test beat.")
    pred=probs.argmax(1)
    estimates=evaluate_predictions(y,pred,probs)
    table=bootstrap_ci(y,pred,probs,5,n_iter=a.resamples)
    table["Point"]=table.Metric.map(estimates)
    print(table.to_csv(index=False),end="")
