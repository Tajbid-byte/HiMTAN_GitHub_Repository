"""Standard and strict compact-model scores with paired record resampling."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('run', type=Path)
args = p.parse_args()
DS = OUT = args.run
meta = pd.read_csv(DS / 'beat_metadata_with_record_ids.csv')
m2 = meta[meta.split == 'DS2_test_records'].reset_index(drop=True)
ph = pd.read_csv(DS / 'predictions_HiMTAN_DS1DS2.csv')
pres = pd.read_csv(DS / 'predictions_ResNet1D_DS1DS2.csv')
assert len(m2) == len(ph) == len(pres), (len(m2), len(ph), len(pres))
assert (m2.label_id.values == ph.y_true.values).all(), 'order mismatch!'
assert np.array_equal(pres.y_true, ph.y_true)
rec = m2.record.astype(str).values
yt2 = ph.y_true.values
pH = ph.y_pred.values
pR = pres.y_pred.values
K = 4

def cm_of(y, p):
    return confusion_matrix(y, p, labels=range(K))

def metrics_from_cm(cm):
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = np.where(cm.sum(1) > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
    return dict(acc=tp.sum() / cm.sum(), macroF1=np.nanmean(f1), F1_S=f1[1], F1_F=f1[3], F1_V=f1[2])
records = np.unique(rec)
cmH = {r: cm_of(yt2[rec == r], pH[rec == r]) for r in records}
cmR = {r: cm_of(yt2[rec == r], pR[rec == r]) for r in records}
rows = []
for r in records:
    c = cmH[r]
    rows.append(dict(record=r, n=c.sum(), S=c[1].sum(), S_hit=c[1, 1], F=c[3].sum(), F_hit=c[3, 3], V=c[2].sum()))
pr_df = pd.DataFrame(rows)
print('\nPer-record (HiMTAN):\n', pr_df.to_string(index=False))
pr_df.to_csv(OUT / 'posthoc_ds2_per_record.csv', index=False)

def total(cms, excl=()):
    return sum((c for r, c in cms.items() if r not in excl))
for name, ex in [('DS2 standard', ()), ('DS2 strict (no 202)', ('202',))]:
    for mn, cms in [('HiMTAN', cmH), ('ResNet1D', cmR)]:
        print(name, mn, {k: round(v, 4) for k, v in metrics_from_cm(total(cms, ex)).items()})
rng = np.random.default_rng(42)
B = 5000
res = []
for _ in range(B):
    s = rng.choice(records, len(records), replace=True)
    h = metrics_from_cm(sum((cmH[r] for r in s)))
    q = metrics_from_cm(sum((cmR[r] for r in s)))
    res.append({**{f'H_{k}': v for k, v in h.items()}, **{f'R_{k}': v for k, v in q.items()}, **{f'D_{k}': h[k] - q[k] for k in h}})
res = pd.DataFrame(res)
tab = res.quantile([0.025, 0.5, 0.975]).T
print('\nCluster bootstrap (22 records, B=5000):\n', tab.round(4).to_string())
tab.to_csv(OUT / 'posthoc_ds2_cluster_bootstrap.csv')
print('\nP(HiMTAN macroF1 > ResNet1D):', (res.D_macroF1 > 0).mean())
