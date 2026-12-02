import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def cmx(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)

def f1s(cm):
    tp = np.diag(cm).astype(float)
    t = cm.sum(1)
    pr = cm.sum(0)
    return np.where(t + pr > 0, 2 * tp / np.maximum(t + pr, 1), 0)

def ds_m(cm):
    f = f1s(cm)
    tp = np.diag(cm).astype(float)
    return dict(Accuracy=tp.sum() / cm.sum(), Macro_F1=f.mean(), F1_N=f[0], F1_S=f[1], F1_V=f[2], F1_F=f[3])

def analyse(dataset, runs, TB):
    z = np.load(dataset)
    y = z['y2']
    rec = z['r2'].astype(str)
    recs = np.unique(rec)
    P = {}
    for a in ['HiMTAN', 'ResNet1D', 'TCN']:
        P[a] = {}
        for s in (42, 1, 2):
            tag = f'records_{a}_focal_s{s}'
            f = runs / tag / 'pred' / f'{tag}_proba.npy'
            P[a][s] = np.load(f).argmax(1)
    print({a: list(v) for a, v in P.items()})
    cms = {a: {s: {r: cmx(y[rec == r], p[rec == r], 4) for r in recs} for s, p in d.items()} for a, d in P.items()}
    rows = []
    for a in P:
        for s in P[a]:
            for prot, ex in [('standard', ()), ('strict_no202', ('202',))]:
                rows.append(dict(model=a, seed=s, protocol=prot, **ds_m(sum((c for r, c in cms[a][s].items() if r not in ex)))))
    ps = pd.DataFrame(rows)
    ps.round(4).to_csv(TB / 'DS_v2_per_seed.csv', index=False)
    agg = ps.groupby(['protocol', 'model'])[['Accuracy', 'Macro_F1', 'F1_N', 'F1_S', 'F1_V', 'F1_F']].agg(['mean', 'std', 'count']).round(4)
    agg.to_csv(TB / 'DS_v2_seed_mean_sd.csv')
    print(agg.to_string())
    rng = np.random.default_rng(42)
    B = 2000
    res = {a: [] for a in P}
    for _ in range(B):
        s_ = rng.choice(recs, len(recs))
        for a in P:
            res[a].append(pd.DataFrame([ds_m(np.sum([cms[a][s][r] for r in s_], axis=0)) for s in P[a]]).mean())
    res = {a: pd.DataFrame(v) for a, v in res.items()}
    ci = []
    for a, d in res.items():
        for c in d.columns:
            ci.append(dict(model=a, metric=c, median=d[c].median(), lo=d[c].quantile(0.025), hi=d[c].quantile(0.975)))
    for a in P:
        if a == 'HiMTAN':
            continue
        for c in ['Macro_F1', 'F1_S', 'F1_V', 'Accuracy']:
            dd = res['HiMTAN'][c] - res[a][c]
            ci.append(dict(model=f'HiMTAN - {a}', metric=c, median=dd.median(), lo=dd.quantile(0.025), hi=dd.quantile(0.975), P_gt0=(dd > 0).mean()))
    C = pd.DataFrame(ci).round(4)
    C.to_csv(TB / 'DS_v2_record_cluster_bootstrap_seed_averaged.csv', index=False)
    print(C.to_string(index=False))
    rows = []
    for a in P:
        if 42 in P[a]:
            cm = cmx(y, P[a][42], 4)
            tp = np.diag(cm)
            for k, n in enumerate('NSVF'):
                rows.append(dict(model=a, cls=n, precision=tp[k] / max(cm[:, k].sum(), 1), recall=tp[k] / max(cm[k].sum(), 1), f1=f1s(cm)[k], support=int(cm[k].sum())))
    pd.DataFrame(rows).round(4).to_csv(TB / 'DS_v2_class_report_seed42.csv', index=False)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['dataset', 'runs', 'output']:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    analyse(a.dataset, a.runs, a.output)
