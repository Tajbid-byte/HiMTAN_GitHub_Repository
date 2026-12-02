import os, gc, json, time, shutil, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report, roc_curve, auc,
    roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from scipy.stats import wilcoxon, friedmanchisquare

import tensorflow as tf
from tensorflow import keras

# ── Re-use paths / settings from the main cell ──────────────
OUTPUT_DIR = Path(os.environ.get("HIMTAN_OUTPUT","outputs/ptbdb"))
FIG_DIR    = OUTPUT_DIR / "figures"
TABLE_DIR  = OUTPUT_DIR / "tables"
MODEL_DIR  = OUTPUT_DIR / "models"
PRED_DIR   = OUTPUT_DIR / "predictions"
for d in [OUTPUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, PRED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED        = 42
BATCH_SIZE  = 256
PTBDB_EPOCHS= 35
PATIENCE    = 10
NUM_CLASSES = 5

MITBIH_CLASS_NAMES = {0:"Normal",1:"Supraventricular",2:"Ventricular",3:"Fusion",4:"Unknown"}
PTBDB_CLASS_NAMES  = {0:"Normal",1:"Abnormal"}

plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":9,
    "axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":8,
    "legend.fontsize":8,"figure.dpi":150,"savefig.dpi":600,
    "axes.linewidth":0.8,"pdf.fonttype":42,"ps.fonttype":42,
})

def save_figure(fig, filename):
    fig.savefig(FIG_DIR/f"{filename}.png", bbox_inches="tight", dpi=600)
    fig.savefig(FIG_DIR/f"{filename}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {filename}.png / .pdf")

def per_sample_zscore(X):
    X  = X.astype("float32")
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1,  keepdims=True) + 1e-8
    return ((X-mu)/sd).astype("float32")

def make_derivative_channel(X_norm):
    return np.diff(X_norm, axis=1, prepend=X_norm[:,:1]).astype("float32")

def make_dl_input(X, use_derivative=True):
    Xn = per_sample_zscore(X)
    if use_derivative:
        dX = make_derivative_channel(Xn)
        return np.stack([Xn, dX], axis=-1).astype("float32")
    return Xn[..., None].astype("float32")

def load_csv_last_col_label(path):
    df = pd.read_csv(path, header=None)
    return df.iloc[:,:-1].values.astype("float32"), df.iloc[:,-1].values.astype("int32")

from tensorflow.keras import layers, regularizers

def conv_bn_relu(x, f, k, d=1, name=None):
    x = layers.Conv1D(f,k,padding="same",dilation_rate=d,use_bias=False,
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)

def se_block(x, ratio=8, name="se"):
    c = int(x.shape[-1])
    s = layers.GlobalAveragePooling1D(name=name+"_gap")(x)
    s = layers.Dense(max(c//ratio,8),activation="relu",  name=name+"_fc1")(s)
    s = layers.Dense(c,             activation="sigmoid",name=name+"_fc2")(s)
    s = layers.Reshape((1,c),name=name+"_rs")(s)
    return layers.Multiply(name=name+"_mul")([x,s])

def tcn_block(x, f, k=3, d=1, drop=0.10, name="tcn"):
    sc=x
    y = conv_bn_relu(x,f,k,d)
    y = layers.SpatialDropout1D(drop)(y)
    y = layers.Conv1D(f,k,padding="same",dilation_rate=d,use_bias=False,
                      kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(1e-4))(y)
    y = layers.BatchNormalization()(y)
    if int(sc.shape[-1])!=f:
        sc= layers.Conv1D(f,1,padding="same",use_bias=False)(sc)
        sc= layers.BatchNormalization()(sc)
    y = layers.Add()([sc,y])
    return layers.Activation("relu")(y)

def cls_head(x, nc, d1=0.35, d2=0.20):
    gap = layers.GlobalAveragePooling1D()(x)
    gmp = layers.GlobalMaxPooling1D()(x)
    x   = layers.Concatenate()([gap,gmp])
    x   = layers.Dropout(d1)(x)
    x   = layers.Dense(128,activation="relu",
                       kernel_regularizer=regularizers.l2(1e-4),name="embedding")(x)
    x   = layers.Dropout(d2)(x)
    return layers.Dense(nc,activation="softmax",dtype="float32",name="prediction")(x)

def build_himtan(inp_shape, nc, use_sag=True, use_tcn=True,
                 use_transformer=True, use_se=True, use_deriv=True):
    actual_inp = inp_shape if use_deriv else (inp_shape[0],1)
    inp  = keras.Input(actual_inp, name="input")
    x0   = layers.GaussianNoise(0.01, name="noise")(inp)
    b3 = conv_bn_relu(x0,64,3,name="ms_k3")
    b5 = conv_bn_relu(x0,64,5,name="ms_k5")
    b7 = conv_bn_relu(x0,64,7,name="ms_k7")
    if use_sag:
        g3 = layers.GlobalAveragePooling1D(name="sag_g3")(b3)
        g5 = layers.GlobalAveragePooling1D(name="sag_g5")(b5)
        g7 = layers.GlobalAveragePooling1D(name="sag_g7")(b7)
        g  = layers.Concatenate(name="sag_cat")([g3,g5,g7])
        g  = layers.Dense(48,activation="relu",name="sag_fc1")(g)
        g  = layers.Dense(3,activation="softmax",name="sag_score")(g)
        w3 = layers.Lambda(lambda t: tf.expand_dims(tf.expand_dims(t[:,0],1),2),name="sag_w3")(g)
        w5 = layers.Lambda(lambda t: tf.expand_dims(tf.expand_dims(t[:,1],1),2),name="sag_w5")(g)
        w7 = layers.Lambda(lambda t: tf.expand_dims(tf.expand_dims(t[:,2],1),2),name="sag_w7")(g)
        b3w= layers.Multiply(name="sag_b3w")([b3,w3])
        b5w= layers.Multiply(name="sag_b5w")([b5,w5])
        b7w= layers.Multiply(name="sag_b7w")([b7,w7])
        x  = layers.Add(name="sag_add")([b3w,b5w,b7w])
    else:
        x  = layers.Concatenate(name="ms_concat")([b3,b5,b7])
        x  = conv_bn_relu(x,64,1,name="ms_proj")
    x = layers.SpatialDropout1D(0.15,name="ms_drop")(x)
    x = conv_bn_relu(x,128,1,name="proj_128")
    if use_tcn:
        xt = x
        for d in [1,2,4,8,16]: xt = tcn_block(xt,128,3,d,0.10,name=f"tcn_d{d}")
    else:
        xt = conv_bn_relu(x,128,3,name="no_tcn_conv")
    if use_transformer:
        xtr = x
        for i in range(2):
            a   = layers.MultiHeadAttention(num_heads=4,key_dim=32,dropout=0.10,name=f"mha{i}")(xtr,xtr)
            xtr = layers.LayerNormalization(name=f"mha_ln{i}")(layers.Add()([xtr,a]))
            ff  = layers.Dense(256,activation="relu",name=f"ff{i}_1")(xtr)
            ff  = layers.Dropout(0.10,name=f"ff{i}_d")(ff)
            ff  = layers.Dense(128,name=f"ff{i}_2")(ff)
            xtr = layers.LayerNormalization(name=f"ff_ln{i}")(layers.Add()([xtr,ff]))
        cat_g  = layers.Concatenate(name="gate_cat")([xt,xtr])
        g_vec  = layers.Dense(128,activation="sigmoid",name="gate_dense")(cat_g)
        x_fused= layers.Add(name="gate_fuse")([
            layers.Multiply(name="gate_tcn")([xt,g_vec]),
            layers.Multiply(name="gate_trn")([xtr,layers.Lambda(lambda t:1.0-t,name="gate_inv")(g_vec)])
        ])
    else:
        x_fused = xt
    if use_se: x_fused = se_block(x_fused,ratio=8,name="se_out")
    x_fused = layers.LayerNormalization(name="final_ln")(x_fused)
    return keras.Model(inp, cls_head(x_fused,nc), name="HiMTAN")

# ── Load proposed model ──────────────────────────────────────
def plot_confusion(y_true,y_pred,class_names,filename):
    labels = sorted(class_names)
    cm     = confusion_matrix(y_true,y_pred,labels=labels)
    cmn    = cm.astype("float")/np.maximum(cm.sum(1,keepdims=True),1)
    fig,ax = plt.subplots(figsize=(5.2,4.4))
    im     = ax.imshow(cmn,cmap="Blues",vmin=0,vmax=1)
    cb     = fig.colorbar(im,ax=ax,fraction=0.046,pad=0.04)
    cb.ax.set_ylabel("Normalised value",rotation=270,labelpad=12)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([class_names[i] for i in labels],rotation=35,ha="right")
    ax.set_yticklabels([class_names[i] for i in labels])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cmn[i,j]; col="white" if v>0.55 else "black"
            ax.text(j,i,f"{v:.2f}\n({cm[i,j]})",ha="center",va="center",fontsize=7,color=col)
    fig.tight_layout(); save_figure(fig,filename)

def plot_roc_curves(y_true,y_proba,class_names,filename):
    nc=len(class_names); fig,ax=plt.subplots(figsize=(5.8,4.4))
    if nc==2:
        fpr,tpr,_=roc_curve(y_true,y_proba[:,1])
        ax.plot(fpr,tpr,lw=1.5,label=f"Abnormal AUC={roc_auc_score(y_true,y_proba[:,1]):.3f}")
    else:
        yb=label_binarize(y_true,classes=list(range(nc)))
        for i in range(nc):
            fpr,tpr,_=roc_curve(yb[:,i],y_proba[:,i])
            try: av=roc_auc_score(yb[:,i],y_proba[:,i])
            except: av=np.nan
            ax.plot(fpr,tpr,lw=1.4,label=f"{class_names[i]} AUC={av:.3f}")
    ax.plot([0,1],[0,1],"--",lw=0.9,color="gray")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(frameon=False,loc="lower right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save_figure(fig,filename)

def plot_pr_curves(y_true,y_proba,class_names,filename):
    nc=len(class_names); fig,ax=plt.subplots(figsize=(5.8,4.4))
    if nc==2:
        p,r,_=precision_recall_curve(y_true,y_proba[:,1])
        ax.plot(r,p,lw=1.5,label=f"Abnormal AP={average_precision_score(y_true,y_proba[:,1]):.3f}")
    else:
        yb=label_binarize(y_true,classes=list(range(nc)))
        for i in range(nc):
            p,r,_=precision_recall_curve(yb[:,i],y_proba[:,i])
            try: ap=average_precision_score(yb[:,i],y_proba[:,i])
            except: ap=np.nan
            ax.plot(r,p,lw=1.4,label=f"{class_names[i]} AP={ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(frameon=False,loc="lower left")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); save_figure(fig,filename)

# ============================================================
# SECTION A: PTBDB SECONDARY TASK
# ============================================================
print("\n===== PTBDB SECONDARY TASK =====")

tf.keras.utils.set_random_seed(SEED)
ptbdb_normal_path=Path(os.environ.get("HEARTBEAT_DIR","data/heartbeat"))/"ptbdb_normal.csv"
ptbdb_abnormal_path=ptbdb_normal_path.with_name("ptbdb_abnormal.csv")
Xn,yn = load_csv_last_col_label(ptbdb_normal_path)
Xa,ya = load_csv_last_col_label(ptbdb_abnormal_path)
yn = np.zeros(len(Xn),"int32"); ya = np.ones(len(Xa),"int32")
X  = np.concatenate([Xn,Xa]); y = np.concatenate([yn,ya])

from sklearn.model_selection import train_test_split
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.20,random_state=SEED,stratify=y)
Xtr,Xva,ytr,yva = train_test_split(Xtr,ytr,test_size=0.15,random_state=SEED,stratify=ytr)
Xtr_dl=make_dl_input(Xtr,True); Xva_dl=make_dl_input(Xva,True); Xte_dl=make_dl_input(Xte,True)

pd.DataFrame([{"Dataset":"PTBDB","Task":"Binary","Train":len(ytr),
               "Val":len(yva),"Test":len(yte),"Classes":2}
]).to_csv(TABLE_DIR/"table_14_ptbdb_dataset_summary.csv",index=False)

# Train PTBDB model
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from sklearn.utils.class_weight import compute_class_weight

ptb_model = build_himtan(Xtr_dl.shape[1:], 2)
cw = compute_class_weight("balanced", classes=np.array([0,1]), y=ytr.astype(int))
class_weight = {0:float(cw[0]), 1:float(cw[1])}

try:    opt = keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4)
except: opt = keras.optimizers.Adam(learning_rate=1e-3)

ptb_model.compile(optimizer=opt, loss=SparseCategoricalCrossentropy(), metrics=["accuracy"])

ckpt = MODEL_DIR/"PTBDB_HiMTAN.weights.h5"
cbs  = [
    keras.callbacks.ModelCheckpoint(str(ckpt),monitor="val_loss",save_best_only=True,save_weights_only=True,verbose=0),
    keras.callbacks.EarlyStopping(monitor="val_loss",patience=PATIENCE,restore_best_weights=True,verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.5,patience=3,min_lr=1e-5,verbose=1),
]

print(f"Training PTBDB HiMTAN  params={ptb_model.count_params():,}")
hist_ptb = ptb_model.fit(Xtr_dl,ytr,validation_data=(Xva_dl,yva),
                          epochs=PTBDB_EPOCHS,batch_size=BATCH_SIZE,
                          class_weight=class_weight,callbacks=cbs,verbose=1)

if ckpt.exists(): ptb_model.load_weights(str(ckpt))
ypr_ptb = ptb_model.predict(Xte_dl,batch_size=BATCH_SIZE,verbose=0)
yp_ptb  = np.argmax(ypr_ptb,axis=1).astype("int32")

from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
m_ptb = {
    "Dataset":"PTBDB","Model":"HiMTAN",
    "Accuracy":accuracy_score(yte,yp_ptb),
    "Macro_F1":f1_score(yte,yp_ptb,average="macro",zero_division=0),
    "MCC":matthews_corrcoef(yte,yp_ptb),
}
pd.DataFrame([m_ptb]).to_csv(TABLE_DIR/"table_15_ptbdb_himtan_result.csv",index=False)
pd.DataFrame(hist_ptb.history).to_csv(TABLE_DIR/"training_history_ptbdb_himtan.csv",index=False)

from sklearn.metrics import classification_report as clsrep
rep = clsrep(yte,yp_ptb,target_names=["Normal","Abnormal"],output_dict=True,zero_division=0)
pd.DataFrame(rep).T.to_csv(TABLE_DIR/"classification_report_ptbdb_himtan.csv")

plot_confusion(yte,yp_ptb,PTBDB_CLASS_NAMES,"figure_15_ptbdb_confusion_matrix")
plot_roc_curves(yte,ypr_ptb,PTBDB_CLASS_NAMES,"figure_16_ptbdb_roc_curve")
plot_pr_curves(yte,ypr_ptb,PTBDB_CLASS_NAMES,"figure_17_ptbdb_pr_curve")
print("PTBDB task complete. Acc=", round(m_ptb["Accuracy"],4))

del ptb_model; keras.backend.clear_session(); gc.collect()

# ============================================================
