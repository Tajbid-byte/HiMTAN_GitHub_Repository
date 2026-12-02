import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly
DS1 = ['101', '106', '108', '109', '112', '114', '115', '116', '118', '119', '122', '124', '201', '203', '205', '207', '208', '209', '215', '220', '223', '230']
DS2 = ['100', '103', '105', '111', '113', '117', '121', '123', '200', '202', '210', '212', '213', '214', '219', '221', '222', '228', '231', '232', '233', '234']

def prepare(mit, output):
    output.mkdir(parents=True, exist_ok=True)
    f = output / 'ds_data.npz'
    PRE = 5
    A = {'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N', 'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S', 'V': 'V', 'E': 'V', 'F': 'F'}
    BEATS = set(A) | {'/', 'f', 'Q'}
    CID = {'N': 0, 'S': 1, 'V': 2, 'F': 3}
    logs = []
    D = {}
    for split, recs in (('DS1', DS1), ('DS2', DS2)):
        X = []
        y = []
        rr = []
        for r in recs:
            rec = wfdb.rdrecord(str(mit / r))
            ann = wfdb.rdann(str(mit / r), 'atr')
            names = list(rec.sig_name)
            li = names.index('MLII') if 'MLII' in names else 0
            sig = resample_poly(rec.p_signal[:, li].astype('float64'), 25, 72).astype('float32')
            s125 = np.round(np.asarray(ann.sample) * 125 / 360).astype(int)
            sym = np.asarray(ann.symbol)
            isb = np.array([s in BEATS for s in sym])
            bs = s125[isb]
            med = float(np.median(np.diff(bs)))
            L = int(min(187, max(30, round(1.2 * med))))
            kept = se = ss = 0
            for s_, sy in zip(bs, sym[isb]):
                if sy not in A:
                    ss += 1
                    continue
                st = max(0, s_ - PRE)
                en = st + L
                if en > len(sig):
                    se += 1
                    continue
                seg = sig[st:en]
                seg = (seg - seg.min()) / (seg.max() - seg.min() + 1e-08)
                v = np.zeros(187, 'float32')
                v[:L] = seg
                X.append(v)
                y.append(CID[A[sy]])
                rr.append(r)
                kept += 1
            logs.append(dict(split=split, record=r, lead=names[li], median_RR_125Hz=med, window_len=L, kept=kept, skipped_edge=se, skipped_nonN_S_V_F_or_Q_paced=ss))
        D[split] = (np.stack(X), np.array(y), np.array(rr))
    (X1, y1, r1), (X2, y2, r2) = (D['DS1'], D['DS2'])
    cm = pd.crosstab(pd.Series(r1, name='r'), pd.Series(y1, name='y')).reindex(DS1).reindex(columns=range(4), fill_value=0).fillna(0)
    rng = np.random.default_rng(0)
    best = None
    for s_min, f_min, frac in [(50, 30, 0.25), (30, 15, 0.3), (10, 5, 0.35)]:
        for _ in range(3000):
            sub = list(rng.choice(DS1, 4, replace=False))
            c = cm.loc[sub].sum()
            if c.loc[1] >= s_min and c.loc[3] >= f_min and (c.sum() <= frac * len(y1)):
                best = sub
                break
        if best:
            break
    if best is None:
        best = list(rng.choice(DS1, 4, replace=False))
    np.savez_compressed(f, X1=X1, y1=y1, r1=r1, X2=X2, y2=y2, r2=r2, val_records=np.array(best))
    pd.DataFrame(logs).to_csv(output / 'ds2_v2_reconstruction_log.csv', index=False)
    cnt = pd.concat([pd.crosstab(r1, y1).assign(split='DS1'), pd.crosstab(r2, y2).assign(split='DS2')])
    cnt.columns = [{0: 'N', 1: 'S', 2: 'V', 3: 'F'}.get(c, c) for c in cnt.columns]
    cnt.to_csv(output / 'ds_v2_counts_per_record_class.csv')
    print('DS v2 prepared. val records:', best, '| DS1', len(y1), 'DS2', len(y2))
    return True
if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Reconstruct full-model DS1/DS2 beats from MIT-BIH WFDB files.")
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    prepare(args.records,args.output)
