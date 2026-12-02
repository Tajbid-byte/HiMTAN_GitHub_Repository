import os, gc, json, time, random, shutil, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from scipy import stats
from scipy.stats import wilcoxon, friedmanchisquare, binomtest

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score, auc
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

HAS_XGB = False
HAS_LGBM = False
try:
    from xgboost import XGBClassifier;  HAS_XGB = True
except Exception: pass
try:
    from lightgbm import LGBMClassifier; HAS_LGBM = True
except Exception: pass


from data import load, zs as per_sample_zscore
SEED=42
NUM_CLASSES=5
RUN_ML_BASELINES=True
np.random.seed(SEED)
DATA=Path(os.environ.get("HEARTBEAT_DIR","data/heartbeat"))
TABLE_DIR=Path(os.environ.get("HIMTAN_OUTPUT","outputs/classical"))
TABLE_DIR.mkdir(exist_ok=True, parents=True)
X_train_raw,y_train=load(DATA/"mitbih_train.csv")
X_test_raw,y_test=load(DATA/"mitbih_test.csv")
def safe_auc(y_true, y_proba, num_classes):
    try:
        yb = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes == 2:
            return roc_auc_score(y_true, y_proba[:, 1])
        return roc_auc_score(yb, y_proba, average='macro', multi_class='ovr')
    except Exception:
        return np.nan

def safe_auprc(y_true, y_proba, num_classes):
    try:
        yb = label_binarize(y_true, classes=list(range(num_classes)))
        if num_classes == 2:
            return average_precision_score(y_true, y_proba[:, 1])
        return average_precision_score(yb, y_proba, average='macro')
    except Exception:
        return np.nan

def evaluate_predictions(y_true, y_pred, y_proba=None, num_classes=5):
    out = {'Accuracy': accuracy_score(y_true, y_pred), 'Macro_Precision': precision_score(y_true, y_pred, average='macro', zero_division=0), 'Macro_Recall': recall_score(y_true, y_pred, average='macro', zero_division=0), 'Macro_F1': f1_score(y_true, y_pred, average='macro', zero_division=0), 'Weighted_F1': f1_score(y_true, y_pred, average='weighted', zero_division=0), 'MCC': matthews_corrcoef(y_true, y_pred), 'Cohen_Kappa': cohen_kappa_score(y_true, y_pred), 'AUROC_Macro_OVR': safe_auc(y_true, y_proba, num_classes) if y_proba is not None else np.nan, 'AUPRC_Macro': safe_auprc(y_true, y_proba, num_classes) if y_proba is not None else np.nan}
    return out

def prediction_time_ms(model_or_clf, X, is_keras=True, n_samples=4096):
    Xs = X[:min(n_samples, len(X))]
    if not len(Xs):
        return np.nan
    try:
        _ = model_or_clf.predict(Xs[:32], verbose=0) if is_keras else model_or_clf.predict(Xs[:32])
    except Exception:
        pass
    t0 = time.perf_counter()
    _ = model_or_clf.predict(Xs, verbose=0) if is_keras else model_or_clf.predict(Xs)
    return float((time.perf_counter() - t0) * 1000 / len(Xs))
def make_statistical_features(X):
    Xn   = per_sample_zscore(X)
    dx   = np.diff(Xn, axis=1)
    fft  = np.abs(np.fft.rfft(Xn, axis=1))
    bands= np.array_split(fft, 6, axis=1)
    feats= np.vstack([
        Xn.mean(1),Xn.std(1),Xn.min(1),Xn.max(1),
        np.median(Xn,1),np.quantile(Xn,.25,1),np.quantile(Xn,.75,1),
        np.sqrt(np.mean(Xn**2,1)),np.sum(Xn**2,1),
        stats.skew(Xn,1),stats.kurtosis(Xn,1),
        dx.mean(1),dx.std(1),np.sum(dx**2,1),
        *[np.sum(b**2,1) for b in bands]
    ]).T
    feats = np.nan_to_num(feats,nan=0.,posinf=0.,neginf=0.)
    return np.concatenate([Xn,feats.astype("float32")],axis=1)

ml_results, all_test_predictions, all_test_probabilities = [], {}, {}

if RUN_ML_BASELINES:
    print("\n===== ML BASELINES =====")
    X_tr_ml = make_statistical_features(X_train_raw)
    X_te_ml = make_statistical_features(X_test_raw)
    ml_models = {
        "Logistic Regression": Pipeline([("s",StandardScaler()),
            ("c",LogisticRegression(max_iter=1000,class_weight="balanced",n_jobs=-1,solver="saga"))]),
        "Linear SVM": Pipeline([("s",StandardScaler()),
            ("c",LinearSVC(class_weight="balanced",max_iter=6000,random_state=SEED))]),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,class_weight="balanced_subsample",random_state=SEED,n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,class_weight="balanced",random_state=SEED,n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.08,max_iter=250,l2_regularization=0.05,random_state=SEED),
    }
    if HAS_XGB:
        ml_models["XGBoost"] = XGBClassifier(
            objective="multi:softprob",num_class=NUM_CLASSES,n_estimators=350,
            learning_rate=0.045,max_depth=6,subsample=0.9,colsample_bytree=0.9,
            tree_method="hist",random_state=SEED,n_jobs=-1)
    if HAS_LGBM:
        ml_models["LightGBM"] = LGBMClassifier(
            objective="multiclass",num_class=NUM_CLASSES,n_estimators=500,
            learning_rate=0.035,num_leaves=48,subsample=0.9,
            class_weight="balanced",random_state=SEED,n_jobs=-1,verbose=-1)

    for name,clf in ml_models.items():
        print(f"\nTraining: {name}")
        t0 = time.perf_counter()
        clf.fit(X_tr_ml, y_train)
        tt = time.perf_counter()-t0
        yp = clf.predict(X_te_ml)
        ypr= clf.predict_proba(X_te_ml) if hasattr(clf,"predict_proba") else None
        m  = evaluate_predictions(y_test,yp,ypr,NUM_CLASSES)
        m.update({"Model":name,"Family":"ML","Parameters":np.nan,
                  "Training_Time_Sec":tt,
                  "Inference_ms_per_sample":prediction_time_ms(clf,X_te_ml,False)})
        ml_results.append(m)
        np.save(TABLE_DIR/(name+"_pred.npy"),yp)
        all_test_predictions[name]=yp
        if ypr is not None: np.save(TABLE_DIR/(name+"_proba.npy"),ypr)

    ml_df = pd.DataFrame(ml_results)
    ml_df.to_csv(TABLE_DIR/"table_05_ml_baseline_results.csv", index=False)
else:
    ml_df = pd.DataFrame()
