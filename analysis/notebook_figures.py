import os, glob, shutil, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

import argparse
p=argparse.ArgumentParser(description="Plot from the original notebook export hierarchy.")
p.add_argument("figure",choices=["9","12","13","14","15","17","18","19"])
p.add_argument("revision",type=Path)
p.add_argument("original",type=Path)
p.add_argument("heartbeat",type=Path)
p.add_argument("output",type=Path)
args=p.parse_args()
W,MAIN,DATA,OUT=args.revision,args.original,args.heartbeat,args.output
OUT.mkdir(parents=True,exist_ok=True)
def gfirst(pattern):
    return next((str(p) for base in [W,MAIN] for p in base.rglob(pattern)),None)
_t = pd.read_csv(DATA / "mitbih_test.csv", header=None)
y_test = _t.iloc[:, -1].values.astype(int); Xte_raw = _t.iloc[:, :-1].values.astype("float32"); del _t
H42 = np.load(MAIN / "predictions" / "himtan_proposed_test_proba.npy")
def proba(tag):
    if tag == "HiMTAN_focal_s42": return H42
    f = W / "matched" / "pred" / f"{tag}_proba.npy"; return np.load(f) if f.exists() else None

# ---- journal style (same as original figures: DejaVu Sans, panel captions below) ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.8, "pdf.fonttype": 42})
def clean(ax): ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
def lab(ax, t, off=-0.25): ax.text(0.5, off, t, transform=ax.transAxes, ha="center", va="top", fontsize=9)
def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print("saved", name)
def safe(n, fn):
    try: fn()
    except Exception as exc:
        raise RuntimeError(f"Failed to generate {n}") from exc
CL5 = ["Normal", "Supraventricular", "Ventricular", "Fusion", "Unknown"]
def cmx(y, p, k): return np.bincount(y * k + p, minlength=k * k).reshape(k, k)
def f1s(cm):
    tp = np.diag(cm).astype(float); t = cm.sum(1); pr = cm.sum(0); return np.where(t + pr > 0, 2 * tp / np.maximum(t + pr, 1), 0)
yb5 = label_binarize(y_test, classes=range(5))

# =============== Fig 9: (a) macro-F1 comparison, (b) macro ROC ===============
def fig9():
    t8 = pd.read_csv(MAIN / "tables" / "table_08_all_model_comparison.csv"); t8 = t8[t8.Family == "ML"]
    rows = [dict(lab=m, v=100 * f, sd=0, grp="ML") for m, f in zip(t8.Model, t8.Macro_F1)]
    t9 = pd.read_csv(W / "tables" / "Table9_matched_training.csv"); t9 = t9[t9.Loss == "focal"]
    for _, r in t9.iterrows():
        rows.append(dict(lab=f"{r.Model.replace('_','-')} (n={int(r.n_seeds)})", v=r.MacroF1, sd=0 if pd.isna(r.MacroF1_sd) else r.MacroF1_sd,
                         grp="HiMTAN" if r.Model == "HiMTAN" else "DL"))
    d = pd.DataFrame(rows).sort_values("v").reset_index(drop=True)
    col = {"ML": "#9ecae1", "DL": "#fdae6b", "HiMTAN": "#31a354"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].barh(d.lab, d.v, xerr=d.sd, color=[col[g] for g in d.grp], edgecolor="black", lw=.5, capsize=2)
    for i, v in enumerate(d.v): ax[0].text(v + 1.2, i, f"{v:.2f}", va="center", fontsize=7)
    ax[0].set_xlim(0, 105); ax[0].set_xlabel("Macro-F1 (%)"); clean(ax[0])
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(fc=col["ML"], ec="k", label="ML (original protocol)"), Patch(fc=col["DL"], ec="k", label="DL (matched: focal, <=70 ep, mean±sd)"),
                          Patch(fc=col["HiMTAN"], ec="k", label="HiMTAN")], frameon=False, loc="lower right")
    lab(ax[0], "(a) Macro-F1 comparison on the official MIT-BIH test split", -0.12)
    fg = np.linspace(0, 1, 1000); ins = ax[1].inset_axes([0.42, 0.12, 0.5, 0.5]); n = 0
    for m, l in [("HiMTAN", "HiMTAN"), ("TCN", "TCN"), ("ResNet1D", "ResNet1D"), ("CNN_BiLSTM", "CNN-BiLSTM"), ("CNN1D", "CNN1D"), ("BiLSTM", "BiLSTM"), ("Transformer1D", "Transformer1D")]:
        p = proba(f"{m}_focal_s42")
        if p is None: continue
        tp = np.mean([np.interp(fg, *roc_curve(yb5[:, i], p[:, i])[:2]) for i in range(5)], 0); tp[-1] = 1
        for a in (ax[1], ins): a.plot(fg, tp, lw=2.2 if m == "HiMTAN" else 1.2, label=f"{l} (AUC={auc(fg, tp):.3f})")
    ax[1].plot([0, 1], [0, 1], "--", c="gray", lw=.8); ax[1].set_xlabel("False positive rate"); ax[1].set_ylabel("True positive rate")
    ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.0), fontsize=6.5); clean(ax[1])
    ins.set_xlim(0, .05); ins.set_ylim(.9, 1.005); ins.tick_params(labelsize=6)
    ax[1].legend(frameon=False, loc="lower right", fontsize=6.5, bbox_to_anchor=(1.0, 0.0), bbox_transform=ax[1].transAxes) if False else None
    lab(ax[1], "(b) Macro-average ROC (focal-loss runs, seed 42)", -0.12)
    save(fig, "Fig09_macroF1_comparison_and_macro_ROC")
if args.figure == "9": fig9()

# =============== Fig 12: DS1/DS2 confusion + class-wise ===============
def ds_fig(y, p, name, names=("Normal", "Supraventricular", "Ventricular", "Fusion")):
    cm = cmx(y, p, 4); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    im = ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1); fig.colorbar(im, ax=ax[0], fraction=.046, pad=.04).set_label("Normalised value")
    ax[0].set_xticks(range(4)); ax[0].set_yticks(range(4)); ax[0].set_xticklabels(names, rotation=30, ha="right"); ax[0].set_yticklabels(names)
    for i in range(4):
        for j in range(4): ax[0].text(j, i, f"{cmn[i,j]:.2f}\n({cm[i,j]})", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .55 else "black")
    ax[0].set_xlabel("Predicted class"); ax[0].set_ylabel("True class"); lab(ax[0], "(a) DS2 confusion matrix", -0.38)
    tp = np.diag(cm); pr = tp / np.maximum(cm.sum(0), 1); rc = tp / np.maximum(cm.sum(1), 1); f = f1s(cm); x = np.arange(4)
    for k, (v, l) in enumerate([(pr, "Precision"), (rc, "Recall"), (f, "F1-score")]):
        b = ax[1].bar(x + (k - 1) * .27, v, .27, label=l, edgecolor="black", lw=.5); ax[1].bar_label(b, fmt="%.2f", fontsize=6, padding=1)
    ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=20, ha="right"); ax[1].set_ylim(0, 1.12); ax[1].set_ylabel("Score")
    ax[1].legend(frameon=False, ncol=3, loc="upper center"); clean(ax[1]); lab(ax[1], "(b) DS2 class-wise metrics", -0.38)
    save(fig, name)
def fig12():
    z = np.load(W / "ds" / "ds_data.npz"); p = np.load(W / "ds" / "pred" / "ds_HiMTAN_proba.npy").argmax(1)
    ds_fig(z["y2"].astype(int), p, "Fig12_DS2_v2_full_architecture")
    f = gfirst("predictions_HiMTAN_DS1DS2.csv")
    if f:
        d = pd.read_csv(f); ds_fig(d.y_true.values.astype(int), d.y_pred.values.astype(int), "Fig12_alt_DS2_v1_compact_variant")
if args.figure == "12": fig12()

# =============== Fig 13: ablation ===============
def fig13():
    t = pd.read_csv(W / "tables" / "Table15_ablation_matched.csv"); ref = t.iloc[0]; a = t.iloc[1:].copy()
    NM = {"fusion_add": "Gate → addition", "fusion_concat": "Gate → concat + 1×1", "sag_uniform": "SAG → uniform 1/3", "sag_concat": "SAG → concat + 1×1",
          "tcn_only": "TCN path only", "tr_only": "Transformer path only", "no_se": "No SE block", "no_deriv": "No derivative channel"}
    a["name"] = a.Variant.map(NM).fillna(a.Variant); a = a.sort_values("Macro_F1").reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2)); y = np.arange(len(a))
    ax[0].barh(a.name, a.Macro_F1, edgecolor="black", lw=.5, color="#9ecae1")
    ax[0].axvline(ref.Macro_F1, ls="--", c="k", lw=.9); ax[0].axvspan(ref.Macro_F1 - ref.SeedSD, ref.Macro_F1 + ref.SeedSD, color="gray", alpha=.2)
    for i, v in enumerate(a.Macro_F1): ax[0].text(v + .1, i, f"{v:.2f}", va="center", fontsize=7)
    ax[0].set_xlim(85, 96); ax[0].set_xlabel("Macro-F1 (%) (axis starts at 85)"); clean(ax[0])
    lab(ax[0], "(a) Single-component ablation (dashed: full HiMTAN 3-seed mean; band: ±1 seed SD)", -0.2)
    d = a.Paired_d_vs_s42.values; ax[1].errorbar(d, y, xerr=[d - a.CI_lo.values, a.CI_hi.values - d], fmt="o", c="k", capsize=3, ms=4)
    ax[1].axvline(0, ls="--", c="gray"); ax[1].set_yticks(y); ax[1].set_yticklabels(a.name); ax[1].set_xlabel("Δ macro-F1 vs full HiMTAN, seed 42 (pts, 95% paired bootstrap CI)"); clean(ax[1])
    lab(ax[1], "(b) Paired difference to the full model", -0.2)
    save(fig, "Fig13_ablation_matched")
if args.figure == "13": fig13()

# =============== Fig 14: loss effect (70-epoch, both losses) ===============
def fig14():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); x = np.arange(5)
    for a_, (m, l) in zip(ax, [("HiMTAN", "(a) HiMTAN"), ("TCN", "(b) TCN")]):
        pw = proba(f"{m}_weighted_ce_s42"); pf = proba(f"{m}_focal_s42")
        if pw is None or pf is None: continue
        rc = lambda p: np.diag(cmx(y_test, p.argmax(1), 5)) / np.bincount(y_test)
        b1 = a_.bar(x - .18, rc(pw), .36, label="Weighted CE", edgecolor="black", lw=.5); b2 = a_.bar(x + .18, rc(pf), .36, label="Class-balanced focal", edgecolor="black", lw=.5)
        a_.bar_label(b1, fmt="%.2f", fontsize=7, padding=1); a_.bar_label(b2, fmt="%.2f", fontsize=7, padding=1)
        a_.set_xticks(x); a_.set_xticklabels(CL5, rotation=20, ha="right"); a_.set_ylim(0, 1.15); a_.set_ylabel("Recall"); a_.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0)); clean(a_)
        lab(a_, l + " (both losses trained for up to 70 epochs)", -0.3)
    save(fig, "Fig14_loss_recall_matched")
if args.figure == "14": fig14()

# =============== Fig 15: real CV (HiMTAN only) ===============
def fig15():
    cv = pd.read_csv(W / "posthoc2" / "cv_real_per_fold.csv"); h = cv[cv.Model == "HiMTAN"].sort_values("Fold")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].boxplot([h.Macro_F1 * 100, h.Weighted_F1 * 100, h.Accuracy * 100], labels=["Macro-F1", "Weighted-F1", "Accuracy"], showmeans=True); ax[0].set_ylabel("Score (%)"); clean(ax[0])
    lab(ax[0], "(a) Five-fold distribution (HiMTAN)", -0.15)
    ax[1].plot(h.Fold, h.Macro_F1 * 100, marker="o", label="Macro-F1"); ax[1].plot(h.Fold, h.Weighted_F1 * 100, marker="s", label="Weighted-F1")
    ax[1].set_xticks(h.Fold); ax[1].set_xlabel("Fold"); ax[1].set_ylabel("Score (%)"); ax[1].legend(frameon=False); clean(ax[1])
    lab(ax[1], "(b) Fold-wise scores", -0.25)
    save(fig, "Fig15_CV_HiMTAN_real")
if args.figure == "15": fig15()

# =============== New Fig 17/18: SAG weights, gate, misclassified examples ===============
def load_interp():
    f = W / "interp.npz"
    if not f.exists(): f = Path(gfirst("interp.npz"))
    return np.load(f)
def fig17():
    z = load_interp(); al = z["alpha"]; gm = z["gate_t"].astype("float32").mean(1); x = np.arange(5)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for j, l in enumerate(["k = 3", "k = 5", "k = 7"]):
        ax[0].bar(x + (j - 1) * .26, [al[y_test == c, j].mean() for c in range(5)], .26, yerr=[al[y_test == c, j].std() for c in range(5)], capsize=2, label=l, edgecolor="black", lw=.4)
    ax[0].set_xticks(x); ax[0].set_xticklabels(CL5, rotation=20, ha="right"); ax[0].set_ylabel("SAG weight α (mean ± SD)"); ax[0].legend(frameon=False); clean(ax[0]); lab(ax[0], "(a) Scale Attention Gate weights by true class", -0.32)
    ax[1].bar(x, [gm[y_test == c].mean() for c in range(5)], yerr=[gm[y_test == c].std() for c in range(5)], capsize=3, edgecolor="black", lw=.4, color="#fdae6b"); ax[1].axhline(.5, ls="--", c="gray")
    ax[1].set_ylim(0, 1); ax[1].set_xticks(x); ax[1].set_xticklabels(CL5, rotation=20, ha="right"); ax[1].set_ylabel("Gate G (TCN weight; 1−G = Transformer)"); clean(ax[1]); lab(ax[1], "(b) Dual-Path Gate by true class", -0.32)
    save(fig, "Fig17_SAG_weights_and_dual_path_gate")
if args.figure == "17": fig17()
def fig18():
    z = load_interp(); al = z["alpha"]; gt = z["gate_t"].astype("float32"); pp = z["proba"].argmax(1)
    Xn = (Xte_raw - Xte_raw.mean(1, keepdims=True)) / (Xte_raw.std(1, keepdims=True) + 1e-8)
    mis = [(c, i) for c in (1, 3) for i in np.where((y_test == c) & (pp != c))[0][:4]]
    fig, axs = plt.subplots(2, 4, figsize=(14, 5.6)); L = "abcdefgh"
    for k, (a_, (c, i)) in enumerate(zip(axs.ravel(), mis)):
        a_.plot(Xn[i], lw=1); b = a_.twinx(); b.plot(gt[i], c="tab:red", lw=.9, alpha=.7); b.set_ylim(0, 1); clean(a_)
        if k % 4 == 0: a_.set_ylabel("Normalised amplitude")
        if k % 4 == 3: b.set_ylabel("Gate G", color="tab:red")
        lab(a_, f"({L[k]}) true {CL5[c][:5]}., pred. {CL5[pp[i]][:5]}.\nα=({al[i,0]:.2f}, {al[i,1]:.2f}, {al[i,2]:.2f})", -0.2)
    save(fig, "Fig18_misclassified_minority_examples")
if args.figure == "18": fig18()

# =============== New Fig 19: DS2 per-record concentration ===============
def fig19():
    z = np.load(W / "ds" / "ds_data.npz"); y = z["y2"].astype(int); rec = z["r2"].astype(str); p = np.load(W / "ds" / "pred" / "ds_HiMTAN_proba.npy").argmax(1)
    recs = np.unique(rec); fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9)); x = np.arange(len(recs))
    for a_, (c, nm, l) in zip(ax, [(1, "Supraventricular", "(a)"), (3, "Fusion", "(b)")]):
        n = [((rec == r) & (y == c)).sum() for r in recs]; h = [((rec == r) & (y == c) & (p == c)).sum() for r in recs]
        a_.bar(x - .2, n, .4, label="beats in record", edgecolor="black", lw=.4); a_.bar(x + .2, h, .4, label="correctly classified", edgecolor="black", lw=.4)
        a_.set_xticks(x); a_.set_xticklabels(recs, rotation=90, fontsize=7); a_.set_ylabel("Number of beats"); a_.legend(frameon=False); clean(a_)
        lab(a_, f"{l} {nm} beats per DS2 record", -0.2)
    save(fig, "Fig19_DS2_per_record_minority_concentration")
if args.figure == "19": fig19()

