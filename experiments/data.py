import numpy as np
import pandas as pd

def zs(X):
    X = X.astype('float32')
    return ((X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-08)).astype('float32')

def dl_input(X):
    Xn = zs(X)
    d = np.diff(Xn, axis=1, prepend=Xn[:, :1])
    return np.stack([Xn, d], -1).astype('float32')

def load(p):
    df = pd.read_csv(p, header=None)
    return (df.iloc[:, :-1].values.astype('float32'), df.iloc[:, -1].values.astype('int32'))

def augment(X, rng):
    n = len(X)
    out = X * rng.uniform(0.9, 1.1, (n, 1)).astype('float32') + rng.normal(0, 0.02, X.shape).astype('float32')
    sh = rng.integers(-5, 6, n)
    for i in range(n):
        s = int(sh[i])
        if s > 0:
            out[i] = np.concatenate([np.full(s, out[i, 0]), out[i, :-s]])
        elif s < 0:
            out[i] = np.concatenate([out[i, -s:], np.full(-s, out[i, -1])])
    return out.astype('float32')
