import os, time, gc, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, mixed_precision
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
BS=256

def mets(y, p, pr, nc):
    d = dict(Accuracy=accuracy_score(y, p), Macro_F1=f1_score(y, p, average='macro'), Weighted_F1=f1_score(y, p, average='weighted'), MCC=matthews_corrcoef(y, p))
    try:
        d['AUROC'] = roc_auc_score(label_binarize(y, classes=list(range(nc))), pr, average='macro')
    except Exception:
        d['AUROC'] = np.nan
    return d

def eff_w(y, nc, beta=0.999):
    c = np.bincount(y.astype(int), minlength=nc).astype('float32')
    w = (1 - beta) / np.maximum(1 - np.power(beta, c), 1e-08)
    return (w / w.sum() * nc).astype('float32')

class BalFocal(tf.keras.losses.Loss):

    def __init__(self, alpha, gamma=2.0, **kw):
        super().__init__(**kw)
        self.alpha = tf.constant(alpha, tf.float32)
        self.gamma = gamma

    def call(self, yt, yp):
        yt = tf.cast(tf.reshape(yt, [-1]), tf.int32)
        yp = tf.cast(tf.clip_by_value(yp, 1e-07, 1 - 1e-07), tf.float32)
        pt = tf.reduce_sum(tf.one_hot(yt, tf.shape(yp)[-1]) * yp, -1)
        return tf.reduce_mean(-tf.gather(self.alpha, yt) * tf.pow(1 - pt, self.gamma) * tf.math.log(pt))

def run_job(tag, model, Xtr, ytr, Xva, yva, Xte, yte, nc, loss_type, seed, outdir, meta, epochs=70, patience=10):
    outdir = Path(outdir)
    (outdir / 'pred').mkdir(parents=True, exist_ok=True)
    if loss_type == 'focal':
        loss, cw = (BalFocal(eff_w(ytr, nc)), None)
    elif loss_type == 'ce':
        loss, cw = (keras.losses.SparseCategoricalCrossentropy(), None)
    else:
        loss = keras.losses.SparseCategoricalCrossentropy()
        cw = {i: float(w) for i, w in enumerate(compute_class_weight('balanced', classes=np.arange(nc), y=ytr))}
    try:
        opt = keras.optimizers.AdamW(0.001, weight_decay=0.0001)
    except Exception:
        opt = keras.optimizers.Adam(0.001)
    model.compile(optimizer=opt, loss=loss, metrics=['accuracy'])
    cbs = [keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True), keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-05)]
    t0 = time.perf_counter()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=BS, class_weight=cw, callbacks=cbs, verbose=2)
    tt = time.perf_counter() - t0
    model.save_weights(outdir / f'{tag}.weights.h5')
    pd.DataFrame(h.history).to_csv(outdir / f'{tag}_history.csv', index=False)
    pr = model.predict(Xte, batch_size=BS, verbose=0)
    pv = model.predict(Xva, batch_size=BS, verbose=0)
    np.save(outdir / 'pred' / f'{tag}_proba.npy', pr)
    r = dict(Tag=tag, Epochs_run=len(h.history['loss']), Train_sec=round(tt, 1), Params=int(model.count_params()), Val_MacroF1=float(f1_score(yva, pv.argmax(1), average='macro')), **meta, **mets(yte, pr.argmax(1), pr, nc))
    pd.DataFrame([r]).to_csv(outdir / f'res_{tag}.csv', index=False)
    print('RESULT', tag, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
