"""Original 360 Hz compact-model experiment."""
import os
import random
import warnings
from pathlib import Path
from collections import Counter, defaultdict
try:
    from IPython.display import display
except Exception:
    display = print

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import wfdb

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, cohen_kappa_score, classification_report,
    confusion_matrix, roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)
from sklearn.preprocessing import label_binarize

try:
    from scipy.stats import binomtest
except Exception:
    binomtest = None

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices("GPU"))

# -----------------------------
# 2. Configuration
# -----------------------------
WORK_ROOT = Path(os.environ.get("HIMTAN_OUTPUT", "outputs/compact"))
OUT_DIR = WORK_ROOT / "himtan_ds1ds2_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Auto-download location for raw MIT-BIH records.
DATA_DIR = Path(os.environ.get("MITDB_DIR", "data/mitdb"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_mitdb_if_needed():
    required_records = ["100", "101", "103", "105"]
    ok = all((DATA_DIR / f"{r}.hea").exists() and (DATA_DIR / f"{r}.dat").exists() and (DATA_DIR / f"{r}.atr").exists() for r in required_records)
    if ok:
        print(f"MIT-BIH appears already downloaded at: {DATA_DIR}")
        return
    print("Downloading raw MIT-BIH Arrhythmia Database from PhysioNet via WFDB...")
    wfdb.dl_database("mitdb", dl_dir=str(DATA_DIR))  # compatible with current WFDB versions
    print(f"Download complete: {DATA_DIR}")

download_mitdb_if_needed()

# Classic inter-patient record split used in many MIT-BIH DS1/DS2 studies.
DS1_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116",
    "118", "119", "122", "124", "201", "203", "205", "207",
    "208", "209", "215", "220", "223", "230"
]
DS2_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123",
    "200", "202", "210", "212", "213", "214", "219", "221",
    "222", "228", "231", "232", "233", "234"
]
assert set(DS1_RECORDS).isdisjoint(set(DS2_RECORDS)), "DS1 and DS2 overlap!"

# Recommended for inter-patient AAMI-style reporting:
# "NSVF" = four diagnostic classes after excluding paced/unclassifiable beats.
# "NSVFQ" = five AAMI classes, including Q. Use only if Q has enough samples.
AAMI_CLASS_MODE = "NSVF"

SEG_LEN = 187
LEFT_CONTEXT = 90
RIGHT_CONTEXT = SEG_LEN - LEFT_CONTEXT  # 97, using end-exclusive Python slicing.
PREFERRED_LEADS = ["MLII", "II"]          # Lead-II-like channels. Fallback: channel 0.

BATCH_SIZE = 256
EPOCHS = 80
INITIAL_LR = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 10

# These two runs strengthen the paper, but you can set either to False for a main-model-only run.
RUN_RESNET_BASELINE = True
RUN_DERIVATIVE_ABLATION = True

# Bootstrap settings for confidence intervals.
N_BOOTSTRAP = 1000

# -----------------------------
# 3. AAMI beat mapping
# -----------------------------
# MIT-BIH annotation symbols grouped into AAMI superclasses.
# N: normal and bundle branch block beats
# S: supraventricular ectopic beats
# V: ventricular ectopic beats
# F: fusion beats
# Q: paced/fusion paced/unclassifiable
AAMI_GROUPS = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
    "Q": ["/", "f", "Q"]
}

if AAMI_CLASS_MODE == "NSVF":
    LABEL_SYMBOLS = ["N", "S", "V", "F"]
    LABEL_NAMES = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)", "Fusion (F)"]
elif AAMI_CLASS_MODE == "NSVFQ":
    LABEL_SYMBOLS = ["N", "S", "V", "F", "Q"]
    LABEL_NAMES = ["Normal (N)", "Supraventricular (S)", "Ventricular (V)", "Fusion (F)", "Unknown/Q"]
else:
    raise ValueError("AAMI_CLASS_MODE must be either 'NSVF' or 'NSVFQ'.")

SYMBOL_TO_CLASS = {}
for cls, symbols in AAMI_GROUPS.items():
    if cls in LABEL_SYMBOLS:
        for sym in symbols:
            SYMBOL_TO_CLASS[sym] = cls

CLASS_TO_ID = {c: i for i, c in enumerate(LABEL_SYMBOLS)}
ID_TO_CLASS = {i: c for c, i in CLASS_TO_ID.items()}
NUM_CLASSES = len(LABEL_SYMBOLS)

print("Class mode:", AAMI_CLASS_MODE)
print("Labels:", LABEL_NAMES)

# -----------------------------
# 4. Read PhysioNet records and segment beats
# -----------------------------
def choose_lead_index(record):
    """Choose an MLII/Lead-II-like channel if available; otherwise use channel 0."""
    names = list(record.sig_name)
    for preferred in PREFERRED_LEADS:
        if preferred in names:
            return names.index(preferred), preferred
    return 0, names[0] if names else "channel_0"

def segment_record(record_id):
    """
    Download/read one MIT-BIH record and return beat segments, labels, and metadata.
    Uses original expert annotations; no Kaggle pre-segmented data is used.
    """
    record_path = str(DATA_DIR / record_id)
    record = wfdb.rdrecord(record_path)
    ann = wfdb.rdann(record_path, "atr")

    lead_idx, lead_name = choose_lead_index(record)
    signal = record.p_signal[:, lead_idx].astype(np.float32)

    X, y, rows = [], [], []
    skipped_edge = 0
    skipped_symbol = Counter()

    for sample, symbol in zip(ann.sample, ann.symbol):
        if symbol not in SYMBOL_TO_CLASS:
            skipped_symbol[symbol] += 1
            continue

        start = int(sample) - LEFT_CONTEXT
        end = int(sample) + RIGHT_CONTEXT
        if start < 0 or end > len(signal):
            skipped_edge += 1
            continue

        segment = signal[start:end]
        if len(segment) != SEG_LEN or not np.isfinite(segment).all():
            skipped_edge += 1
            continue

        cls_symbol = SYMBOL_TO_CLASS[symbol]
        cls_id = CLASS_TO_ID[cls_symbol]
        X.append(segment)
        y.append(cls_id)
        rows.append({
            "record": record_id,
            "lead": lead_name,
            "sample": int(sample),
            "symbol": symbol,
            "aami_class": cls_symbol,
            "label_id": cls_id
        })

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int64),
        pd.DataFrame(rows),
        {"record": record_id, "lead": lead_name, "skipped_edge": skipped_edge, "skipped_symbol": dict(skipped_symbol)}
    )

def build_split(record_ids, split_name):
    X_all, y_all, meta_all, logs = [], [], [], []
    for rec in record_ids:
        print(f"Reading {split_name} record {rec} ...")
        X, y, meta, log = segment_record(rec)
        X_all.append(X)
        y_all.append(y)
        meta["split"] = split_name
        meta_all.append(meta)
        logs.append(log)

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    meta_all = pd.concat(meta_all, ignore_index=True)

    print(f"{split_name}: X={X_all.shape}, y={y_all.shape}")
    print(meta_all["aami_class"].value_counts().reindex(LABEL_SYMBOLS).fillna(0).astype(int))
    return X_all, y_all, meta_all, pd.DataFrame(logs)

X_ds1_raw, y_ds1, meta_ds1, log_ds1 = build_split(DS1_RECORDS, "DS1_train_records")
X_ds2_raw, y_ds2, meta_ds2, log_ds2 = build_split(DS2_RECORDS, "DS2_test_records")

log_all = pd.concat([log_ds1, log_ds2], ignore_index=True)
log_all.to_csv(OUT_DIR / "record_loading_log.csv", index=False)

metadata_all = pd.concat([meta_ds1, meta_ds2], ignore_index=True)
metadata_all.to_csv(OUT_DIR / "beat_metadata_with_record_ids.csv", index=False)

# Sanity check: no patient/record leakage.
train_records_found = set(meta_ds1["record"].unique())
test_records_found = set(meta_ds2["record"].unique())
assert train_records_found.isdisjoint(test_records_found), "Record leakage detected!"
print("No DS1/DS2 record overlap detected.")

# -----------------------------
# 5. Class distribution tables
# -----------------------------
def class_distribution_table(y, split_name):
    counts = Counter(y)
    rows = []
    total = len(y)
    for i, name in enumerate(LABEL_NAMES):
        n = int(counts.get(i, 0))
        rows.append({
            "Split": split_name,
            "Class": name,
            "Count": n,
            "Percentage": 100 * n / total if total else 0
        })
    return pd.DataFrame(rows)

dist_df = pd.concat([
    class_distribution_table(y_ds1, "DS1 train records"),
    class_distribution_table(y_ds2, "DS2 test records")
], ignore_index=True)
dist_df.to_csv(OUT_DIR / "table_ds1ds2_class_distribution.csv", index=False)
print(dist_df)

# -----------------------------
# 6. Stratified validation from DS1 only
# -----------------------------
X_train_raw, X_val_raw, y_train, y_val, meta_train, meta_val = train_test_split(
    X_ds1_raw, y_ds1, meta_ds1,
    test_size=0.15,
    random_state=SEED,
    stratify=y_ds1
)

print("Train:", X_train_raw.shape, Counter(y_train))
print("Val:", X_val_raw.shape, Counter(y_val))
print("Test:", X_ds2_raw.shape, Counter(y_ds2))

# -----------------------------
# 7. Preprocessing: z-score + derivative channel
# -----------------------------
EPS = 1e-8

def zscore_per_beat(X):
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    return ((X - mean) / (std + EPS)).astype(np.float32)

def add_derivative_channel(X_norm):
    deriv = np.diff(X_norm, axis=1, prepend=X_norm[:, :1])
    return np.stack([X_norm, deriv], axis=-1).astype(np.float32)

def make_model_inputs(X_raw, use_derivative=True):
    X_norm = zscore_per_beat(X_raw)
    if use_derivative:
        return add_derivative_channel(X_norm)
    return X_norm[..., None].astype(np.float32)

X_train = make_model_inputs(X_train_raw, use_derivative=True)
X_val = make_model_inputs(X_val_raw, use_derivative=True)
X_test = make_model_inputs(X_ds2_raw, use_derivative=True)

X_train_no_deriv = make_model_inputs(X_train_raw, use_derivative=False)
X_val_no_deriv = make_model_inputs(X_val_raw, use_derivative=False)
X_test_no_deriv = make_model_inputs(X_ds2_raw, use_derivative=False)

print("HiMTAN input:", X_train.shape)
print("No-derivative input:", X_train_no_deriv.shape)

# -----------------------------
# 8. Class-balanced focal loss
# -----------------------------
def effective_number_class_weights(y, num_classes, beta=0.999):
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective_num, EPS)
    weights = weights / np.sum(weights) * num_classes
    return weights.astype(np.float32)

class_weights_np = effective_number_class_weights(y_train, NUM_CLASSES, beta=0.999)
print("Effective-number class weights:", dict(zip(LABEL_NAMES, class_weights_np.round(4))))

class BalancedSparseFocalLoss(keras.losses.Loss):
    def __init__(self, class_weights, gamma=2.0, epsilon=1e-8, name="balanced_sparse_focal_loss"):
        super().__init__(name=name)
        self.class_weights = tf.constant(class_weights, dtype=tf.float32)
        self.gamma = gamma
        self.epsilon = epsilon

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, self.epsilon, 1.0 - self.epsilon)
        indices = tf.stack([tf.range(tf.shape(y_true)[0]), y_true], axis=1)
        p_t = tf.gather_nd(y_pred, indices)
        alpha_t = tf.gather(self.class_weights, y_true)
        loss = -alpha_t * tf.pow(1.0 - p_t, self.gamma) * tf.math.log(p_t)
        return tf.reduce_mean(loss)

loss_fn = BalancedSparseFocalLoss(class_weights_np, gamma=2.0)

# -----------------------------
# 9. HiMTAN architecture
# -----------------------------
try:
    AdamW = keras.optimizers.AdamW
except AttributeError:
    AdamW = None

class ScaleAttentionGate(layers.Layer):
    def __init__(self, hidden_dim=32, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.gap = layers.GlobalAveragePooling1D()
        self.dense1 = layers.Dense(hidden_dim, activation="gelu")
        self.dense2 = layers.Dense(3, activation="softmax")

    def call(self, inputs):
        # inputs = [F3, F5, F7], each with shape [batch, time, channels]
        descriptors = [self.gap(x) for x in inputs]
        z = tf.concat(descriptors, axis=-1)
        alpha = self.dense2(self.dense1(z))  # [batch, 3]
        out = 0.0
        for i, x in enumerate(inputs):
            w = tf.reshape(alpha[:, i], [-1, 1, 1])
            out = out + w * x
        return out

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"hidden_dim": self.hidden_dim})
        return cfg

class DualPathGate(layers.Layer):
    def __init__(self, filters, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.gate_dense = layers.Dense(filters, activation="sigmoid")

    def call(self, inputs):
        h_tcn, h_tr = inputs
        gate = self.gate_dense(tf.concat([h_tcn, h_tr], axis=-1))
        return gate * h_tcn + (1.0 - gate) * h_tr

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"filters": self.filters})
        return cfg

def conv_branch(x, filters, kernel_size, dropout=0.10):
    y = layers.Conv1D(filters, kernel_size, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("gelu")(y)
    y = layers.SpatialDropout1D(dropout)(y)
    return y

def tcn_residual_block(x, filters, kernel_size=3, dilation=1, dropout=0.15):
    shortcut = x

    y = layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation, use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("gelu")(y)
    y = layers.SpatialDropout1D(dropout)(y)

    y = layers.Conv1D(filters, kernel_size, padding="same", dilation_rate=dilation, use_bias=False)(y)
    y = layers.BatchNormalization()(y)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    y = layers.Add()([shortcut, y])
    y = layers.Activation("gelu")(y)
    return y

def transformer_block(x, num_heads=4, key_dim=16, ff_dim=128, dropout=0.15):
    # Pre-norm transformer block.
    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)(h, h)
    h = layers.Dropout(dropout)(h)
    x = layers.Add()([x, h])

    h = layers.LayerNormalization(epsilon=1e-6)(x)
    h = layers.Dense(ff_dim, activation="gelu")(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(x.shape[-1])(h)
    h = layers.Dropout(dropout)(h)
    return layers.Add()([x, h])

def se_block(x, reduction=8):
    channels = int(x.shape[-1])
    s = layers.GlobalAveragePooling1D()(x)
    s = layers.Dense(max(channels // reduction, 4), activation="gelu")(s)
    s = layers.Dense(channels, activation="sigmoid")(s)
    s = layers.Reshape((1, channels))(s)
    return layers.Multiply()([x, s])

def build_himtan(input_shape, num_classes, name="HiMTAN"):
    inputs = keras.Input(shape=input_shape)

    x = layers.GaussianNoise(0.01)(inputs)

    b3 = conv_branch(x, filters=64, kernel_size=3)
    b5 = conv_branch(x, filters=64, kernel_size=5)
    b7 = conv_branch(x, filters=64, kernel_size=7)

    x = ScaleAttentionGate(hidden_dim=32, name="scale_attention_gate")([b3, b5, b7])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    # Local temporal path: dilated TCN.
    tcn = x
    for d in [1, 2, 4, 8, 16]:
        tcn = tcn_residual_block(tcn, filters=64, kernel_size=3, dilation=d, dropout=0.15)

    # Global temporal path: Transformer encoder.
    tr = x
    for _ in range(2):
        tr = transformer_block(tr, num_heads=4, key_dim=16, ff_dim=128, dropout=0.15)

    # Learned local/global fusion.
    fused = DualPathGate(filters=64, name="dual_path_gate")([tcn, tr])
    fused = se_block(fused, reduction=8)

    avg_pool = layers.GlobalAveragePooling1D()(fused)
    max_pool = layers.GlobalMaxPooling1D()(fused)
    pooled = layers.Concatenate()([avg_pool, max_pool])

    h = layers.Dense(128, activation="gelu")(pooled)
    h = layers.Dropout(0.40)(h)
    h = layers.Dense(64, activation="gelu")(h)
    h = layers.Dropout(0.25)(h)
    outputs = layers.Dense(num_classes, activation="softmax")(h)

    return keras.Model(inputs, outputs, name=name)

# -----------------------------
# 10. Baseline ResNet1D architecture
# -----------------------------
def resnet_block_1d(x, filters, kernel_size=7, stride=1, dropout=0.10):
    shortcut = x

    y = layers.Conv1D(filters, kernel_size, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation("gelu")(y)
    y = layers.Dropout(dropout)(y)

    y = layers.Conv1D(filters, kernel_size, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)

    if shortcut.shape[-1] != filters or stride != 1:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    y = layers.Add()([shortcut, y])
    y = layers.Activation("gelu")(y)
    return y

def build_resnet1d(input_shape, num_classes, name="ResNet1D"):
    inputs = keras.Input(shape=input_shape)
    x = layers.GaussianNoise(0.01)(inputs)
    x = layers.Conv1D(64, 7, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("gelu")(x)

    x = resnet_block_1d(x, 64, 7)
    x = resnet_block_1d(x, 64, 7)
    x = layers.MaxPooling1D(2)(x)

    x = resnet_block_1d(x, 128, 5)
    x = resnet_block_1d(x, 128, 5)
    x = layers.MaxPooling1D(2)(x)

    x = resnet_block_1d(x, 128, 3)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)

# -----------------------------
# 11. Metrics callback and compile/train utilities
# -----------------------------
class ValidationMacroF1(keras.callbacks.Callback):
    def __init__(self, validation_data, batch_size=256):
        super().__init__()
        self.x_val, self.y_val = validation_data
        self.batch_size = batch_size

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_prob = self.model.predict(self.x_val, batch_size=self.batch_size, verbose=0)
        y_pred = np.argmax(y_prob, axis=1)
        val_macro_f1 = f1_score(self.y_val, y_pred, average="macro", labels=list(range(NUM_CLASSES)), zero_division=0)
        logs["val_macro_f1"] = val_macro_f1
        print(f" — val_macro_f1: {val_macro_f1:.4f}")

def compile_model(model, loss):
    if AdamW is not None:
        opt = AdamW(learning_rate=INITIAL_LR, weight_decay=WEIGHT_DECAY)
    else:
        opt = keras.optimizers.Adam(learning_rate=INITIAL_LR)
    model.compile(
        optimizer=opt,
        loss=loss,
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")]
    )
    return model

def train_model(model, Xtr, ytr, Xva, yva, run_name):
    model = compile_model(model, loss_fn)
    ckpt_path = OUT_DIR / f"{run_name}.weights.h5"

    callbacks = [
        ValidationMacroF1((Xva, yva), batch_size=BATCH_SIZE),
        keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1
        )
    ]

    print(model.summary())
    history = model.fit(
        Xtr, ytr,
        validation_data=(Xva, yva),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )

    hist_df = pd.DataFrame(history.history)
    hist_df.to_csv(OUT_DIR / f"training_history_{run_name}.csv", index=False)
    return model, hist_df

# -----------------------------
# 12. Evaluation utilities
# -----------------------------
def evaluate_model(model, Xte, yte, run_name):
    y_prob = model.predict(Xte, batch_size=BATCH_SIZE, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    labels = list(range(NUM_CLASSES))
    result = {
        "Model": run_name,
        "Accuracy": accuracy_score(yte, y_pred),
        "Macro Precision": precision_score(yte, y_pred, average="macro", labels=labels, zero_division=0),
        "Macro Recall": recall_score(yte, y_pred, average="macro", labels=labels, zero_division=0),
        "Macro-F1": f1_score(yte, y_pred, average="macro", labels=labels, zero_division=0),
        "Weighted-F1": f1_score(yte, y_pred, average="weighted", labels=labels, zero_division=0),
        "MCC": matthews_corrcoef(yte, y_pred),
        "Cohen Kappa": cohen_kappa_score(yte, y_pred),
        "Parameters": int(model.count_params())
    }

    # OVR AUROC/AUPRC; gracefully handle classes that are absent in test.
    try:
        y_bin = label_binarize(yte, classes=labels)
        result["Macro AUROC"] = roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
        result["Macro AUPRC"] = average_precision_score(y_bin, y_prob, average="macro")
    except Exception as e:
        print("AUROC/AUPRC warning:", e)
        result["Macro AUROC"] = np.nan
        result["Macro AUPRC"] = np.nan

    report_dict = classification_report(
        yte, y_pred,
        labels=labels,
        target_names=LABEL_NAMES,
        zero_division=0,
        output_dict=True
    )
    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Class"})
    report_df.to_csv(OUT_DIR / f"classification_report_{run_name}.csv", index=False)

    cm = confusion_matrix(yte, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES)
    cm_df.to_csv(OUT_DIR / f"confusion_matrix_{run_name}.csv")

    pred_df = pd.DataFrame({
        "y_true": yte,
        "y_pred": y_pred
    })
    for i, cls_name in enumerate(LABEL_NAMES):
        pred_df[f"prob_{LABEL_SYMBOLS[i]}"] = y_prob[:, i]
    pred_df.to_csv(OUT_DIR / f"predictions_{run_name}.csv", index=False)

    return result, report_df, cm, y_pred, y_prob

def save_confusion_matrix(cm, run_name):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm)
    ax.set_xticks(np.arange(NUM_CLASSES))
    ax.set_yticks(np.arange(NUM_CLASSES))
    ax.set_xticklabels(LABEL_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{run_name}: DS2 confusion matrix")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_confusion_matrix_{run_name}.png", dpi=300, bbox_inches="tight")
    plt.show()

def save_training_curve(hist_df, run_name):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if "loss" in hist_df:
        ax.plot(hist_df["loss"], label="Training loss")
    if "val_loss" in hist_df:
        ax.plot(hist_df["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"{run_name}: training curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_training_curve_{run_name}.png", dpi=300, bbox_inches="tight")
    plt.show()

    if "val_macro_f1" in hist_df:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(hist_df["val_macro_f1"], label="Validation macro-F1")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"{run_name}: validation macro-F1")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"figure_val_macro_f1_{run_name}.png", dpi=300, bbox_inches="tight")
        plt.show()

def save_per_class_bar(report_df, run_name):
    per_class = report_df[report_df["Class"].isin(LABEL_NAMES)].copy()

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(per_class))
    width = 0.25
    ax.bar(x - width, per_class["precision"], width, label="Precision")
    ax.bar(x, per_class["recall"], width, label="Recall")
    ax.bar(x + width, per_class["f1-score"], width, label="F1-score")
    ax.set_xticks(x)
    ax.set_xticklabels(per_class["Class"], rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{run_name}: per-class DS2 performance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_per_class_metrics_{run_name}.png", dpi=300, bbox_inches="tight")
    plt.show()

def save_roc_pr_curves(y_true, y_prob, run_name):
    labels = list(range(NUM_CLASSES))
    y_bin = label_binarize(y_true, classes=labels)

    # ROC curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, name in enumerate(LABEL_NAMES):
        if y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{run_name}: one-vs-rest ROC curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_roc_curves_{run_name}.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Precision-recall curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, name in enumerate(LABEL_NAMES):
        if y_bin[:, i].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ax.plot(recall, precision, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{run_name}: one-vs-rest precision-recall curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"figure_pr_curves_{run_name}.png", dpi=300, bbox_inches="tight")
    plt.show()

# -----------------------------
# 14. Train HiMTAN on DS1, evaluate on DS2
# -----------------------------
himtan = build_himtan(input_shape=X_train.shape[1:], num_classes=NUM_CLASSES, name="HiMTAN_DS1DS2")
himtan, hist_himtan = train_model(himtan, X_train, y_train, X_val, y_val, "HiMTAN_DS1DS2")

himtan_result, himtan_report, himtan_cm, himtan_pred, himtan_prob = evaluate_model(
    himtan, X_test, y_ds2, "HiMTAN_DS1DS2"
)

pd.DataFrame([himtan_result]).to_csv(OUT_DIR / "table_ds1ds2_himtan_summary.csv", index=False)

save_confusion_matrix(himtan_cm, "HiMTAN_DS1DS2")
save_training_curve(hist_himtan, "HiMTAN_DS1DS2")
save_per_class_bar(himtan_report, "HiMTAN_DS1DS2")
save_roc_pr_curves(y_ds2, himtan_prob, "HiMTAN_DS1DS2")

print("HiMTAN DS1/DS2 summary:")
print(pd.DataFrame([himtan_result]))
print(himtan_report)

# -----------------------------
# 15. Optional: train ResNet1D baseline on same DS1/DS2 split
# -----------------------------
all_results = [himtan_result]

if RUN_RESNET_BASELINE:
    resnet = build_resnet1d(input_shape=X_train.shape[1:], num_classes=NUM_CLASSES, name="ResNet1D_DS1DS2")
    resnet, hist_resnet = train_model(resnet, X_train, y_train, X_val, y_val, "ResNet1D_DS1DS2")

    resnet_result, resnet_report, resnet_cm, resnet_pred, resnet_prob = evaluate_model(
        resnet, X_test, y_ds2, "ResNet1D_DS1DS2"
    )
    all_results.append(resnet_result)

    save_confusion_matrix(resnet_cm, "ResNet1D_DS1DS2")
    save_training_curve(hist_resnet, "ResNet1D_DS1DS2")
    save_per_class_bar(resnet_report, "ResNet1D_DS1DS2")


# -----------------------------
# 16. Optional: derivative-channel ablation using same split
# -----------------------------
if RUN_DERIVATIVE_ABLATION:
    himtan_no_deriv = build_himtan(
        input_shape=X_train_no_deriv.shape[1:],
        num_classes=NUM_CLASSES,
        name="HiMTAN_NoDerivative_DS1DS2"
    )
    himtan_no_deriv, hist_no_deriv = train_model(
        himtan_no_deriv,
        X_train_no_deriv, y_train,
        X_val_no_deriv, y_val,
        "HiMTAN_NoDerivative_DS1DS2"
    )

    no_deriv_result, no_deriv_report, no_deriv_cm, no_deriv_pred, no_deriv_prob = evaluate_model(
        himtan_no_deriv, X_test_no_deriv, y_ds2, "HiMTAN_NoDerivative_DS1DS2"
    )
    all_results.append(no_deriv_result)

    save_confusion_matrix(no_deriv_cm, "HiMTAN_NoDerivative_DS1DS2")
    save_training_curve(hist_no_deriv, "HiMTAN_NoDerivative_DS1DS2")
    save_per_class_bar(no_deriv_report, "HiMTAN_NoDerivative_DS1DS2")

    deriv_ablation_df = pd.DataFrame([
        {
            "Variant": "HiMTAN with derivative channel",
            "Accuracy": himtan_result["Accuracy"],
            "Macro-F1": himtan_result["Macro-F1"],
            "Macro Recall": himtan_result["Macro Recall"],
            "MCC": himtan_result["MCC"],
            "Parameters": himtan_result["Parameters"]
        },
        {
            "Variant": "HiMTAN without derivative channel",
            "Accuracy": no_deriv_result["Accuracy"],
            "Macro-F1": no_deriv_result["Macro-F1"],
            "Macro Recall": no_deriv_result["Macro Recall"],
            "MCC": no_deriv_result["MCC"],
            "Parameters": no_deriv_result["Parameters"]
        },
        {
            "Variant": "Absolute gain from derivative channel",
            "Accuracy": himtan_result["Accuracy"] - no_deriv_result["Accuracy"],
            "Macro-F1": himtan_result["Macro-F1"] - no_deriv_result["Macro-F1"],
            "Macro Recall": himtan_result["Macro Recall"] - no_deriv_result["Macro Recall"],
            "MCC": himtan_result["MCC"] - no_deriv_result["MCC"],
            "Parameters": himtan_result["Parameters"] - no_deriv_result["Parameters"]
        }
    ])
    deriv_ablation_df.to_csv(OUT_DIR / "table_ds1ds2_derivative_ablation.csv", index=False)
    print("Derivative ablation:")
    print(deriv_ablation_df)

# -----------------------------

pd.DataFrame(all_results).to_csv(OUT_DIR/"model_comparison.csv",index=False)
