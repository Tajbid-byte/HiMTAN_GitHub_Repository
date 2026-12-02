"""Inspect a trained five-class HiMTAN checkpoint or measure inference cost."""
import argparse
import json
import time
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("mode",choices=["interp","attribution","time_cpu","time_gpu"])
p.add_argument("weights",type=Path)
p.add_argument("test_csv",type=Path)
p.add_argument("output",type=Path)
p.add_argument("--precision",choices=["float32","mixed_float16"],default="mixed_float16")
args=p.parse_args()
mode=args.mode
if mode=="time_cpu":
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import tensorflow as tf
from tensorflow import keras
from models import BUILD
from data import dl_input, load
if mode=="time_gpu" and not tf.config.list_physical_devices("GPU"):
    raise RuntimeError("No GPU visible for GPU timing.")
keras.mixed_precision.set_global_policy(args.precision)
W=args.output
W.mkdir(exist_ok=True,parents=True)
Xr,yte=load(args.test_csv)
Xte=dl_input(Xr)
m=BUILD["HiMTAN"]((187,2),5)
m.load_weights(args.weights)
SEED=42
BATCH_SIZE=256
def save_figure(fig,name):
    fig.savefig(W/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
def find_last_conv1d(model):
    names = [l.name for l in model.layers if isinstance(l,tf.keras.layers.Conv1D)]
    if not names: raise ValueError("No Conv1D found")
    print("Grad-CAM layer:",names[-1]); return names[-1]

def compute_1d_gradcam(model, x_sample, class_id, layer_name):
    gm  = tf.keras.Model(model.inputs,
                          [model.get_layer(layer_name).output, model.output])
    xt  = tf.convert_to_tensor(x_sample[None,...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        fmaps,preds = gm(xt, training=False)
        score = preds[:,class_id]
    grads = tape.gradient(score,fmaps)
    w     = tf.reduce_mean(grads,axis=1)
    cam   = tf.nn.relu(tf.reduce_sum(fmaps[0]*w[0],axis=-1)).numpy()
    cam   = (cam-cam.min())/(cam.max()-cam.min()+1e-8)
    return np.interp(np.linspace(0,len(cam)-1,x_sample.shape[0]),
                     np.arange(len(cam)),cam)

def select_samples_per_class(y_true,y_pred,class_names):
    ids,clss=[],[]
    for cls in sorted(class_names):
        ok = np.where((y_true==cls)&(y_pred==cls))[0]
        if len(ok)==0: ok=np.where(y_true==cls)[0]
        if len(ok):
            ids.append(int(ok[0])); clss.append(cls)
    return ids,clss

def plot_gradcam_ecg(model,X,y_true,y_pred,class_names,filename):
    try:
        layer_name = find_last_conv1d(model)
        ids,clss   = select_samples_per_class(y_true,y_pred,class_names)
        letters    = ["(a)","(b)","(c)","(d)","(e)","(f)"]
        n          = len(ids)
        fig,axes   = plt.subplots(1,n,figsize=(3.0*n,3.1),sharex=True)
        if n==1: axes=[axes]
        for i,(sid,cls) in enumerate(zip(ids,clss)):
            ax     = axes[i]
            signal = X[sid,:,0]
            cam    = compute_1d_gradcam(model,X[sid],cls,layer_name)
            hm     = cam.reshape(1,-1)
            ax.imshow(hm,aspect="auto",
                      extent=[0,len(signal),signal.min(),signal.max()],
                      origin="lower",alpha=0.40,cmap="jet")
            ax.plot(signal,lw=1.1)
            if i==0: ax.set_ylabel("Amplitude")
            ax.set_xlabel("Sample index")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.text(0.5,-0.33,f"{letters[i]} {class_names[cls]}",
                    transform=ax.transAxes,ha="center",va="top",fontsize=9)
        fig.tight_layout(w_pad=1.4)
        save_figure(fig,filename)
    except Exception as e:
        print("Grad-CAM skipped:",e)

# ── SHAP ─────────────────────────────────────────────────

def plot_shap_ecg(model,X,y_true,y_pred,class_names,filename,bg_per_cls=10):
    try:
        import shap
    except ImportError:
        print("SHAP not available; skipping figure."); return
    try:
        ids,clss = select_samples_per_class(y_true,y_pred,class_names)
        rng      = np.random.default_rng(42)
        bg_ids   = []
        for cls in sorted(class_names):
            ci = np.where(y_true==cls)[0]
            if len(ci): bg_ids.extend(rng.choice(ci,min(bg_per_cls,len(ci)),replace=False).tolist())
        bg   = X[bg_ids].astype("float32")
        samp = X[ids].astype("float32")
        exp  = shap.GradientExplainer(model,bg)
        sv   = exp.shap_values(samp)
        letters=["(a)","(b)","(c)","(d)","(e)","(f)"]
        n = len(ids)
        fig,axes=plt.subplots(1,n,figsize=(3.0*n,3.1),sharex=True)
        if n==1: axes=[axes]
        for i,cls in enumerate(clss):
            ax     = axes[i]
            signal = samp[i,:,0]
            svv    = sv[cls][i] if isinstance(sv,list) else sv[i,...,cls] if sv[i].ndim==3 else sv[i]
            sc     = np.abs(svv[:,0] if svv.ndim==2 else svv)
            sc     = (sc-sc.min())/(sc.max()-sc.min()+1e-8)
            ax.plot(signal,lw=1.1)
            ax.fill_between(np.arange(len(signal)),signal.min(),signal.max(),
                            where=sc>=np.quantile(sc,0.80),alpha=0.25)
            if i==0: ax.set_ylabel("Amplitude")
            ax.set_xlabel("Sample index")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            ax.text(0.5,-0.33,f"{letters[i]} {class_names[cls]}",
                    transform=ax.transAxes,ha="center",va="top",fontsize=9)
        fig.tight_layout(w_pad=1.4)
        save_figure(fig,filename)
    except Exception as e:
        print("SHAP skipped:",e)

def plot_tsne_embedding(model,X,y,class_names,filename,max_s=3500):
    try:
        feat_m = keras.Model(model.input,model.get_layer("embedding").output)
        rng    = np.random.default_rng(SEED)
        idx    = rng.choice(len(X),min(max_s,len(X)),replace=False)
        feats  = feat_m.predict(X[idx],batch_size=BATCH_SIZE,verbose=0)
        if feats.shape[1]>50:
            feats = PCA(50,random_state=SEED).fit_transform(feats)
        emb = TSNE(2,perplexity=30,init="pca",learning_rate="auto",
                   random_state=SEED).fit_transform(feats)
        fig,ax = plt.subplots(figsize=(5.8,4.8))
        for cls in sorted(class_names):
            mask = y[idx]==cls
            ax.scatter(emb[mask,0],emb[mask,1],s=7,alpha=0.75,label=class_names[cls])
        ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
        ax.legend(frameon=False,markerscale=2)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.tight_layout(); save_figure(fig,filename)
    except Exception as e:
        print("t-SNE skipped:",e)

if mode=="interp":
    ex=keras.Model(m.input,[m.get_layer("sag_score").output,m.get_layer("gate_dense").output,m.output])
    A=[];G=[];P=[]
    for i in range(0,len(Xte),1024):
        a,g,p=ex.predict(Xte[i:i+1024],batch_size=256,verbose=0)
        A.append(np.asarray(a,"float32")); G.append(np.asarray(g,"float32").mean(-1).astype("float16")); P.append(np.asarray(p,"float32"))
    np.savez_compressed(W/"interp.npz",alpha=np.concatenate(A),gate_t=np.concatenate(G),proba=np.concatenate(P))
elif mode.startswith("time_"):
    x1=tf.constant(Xte[:1]); f=tf.function(lambda x: m(x,training=False))
    for _ in range(50): f(x1).numpy()
    t=[]
    for _ in range(1000):
        t0=time.perf_counter(); f(x1).numpy(); t.append((time.perf_counter()-t0)*1000)
    xb=Xte[:1024 if mode=="time_cpu" else 4096]; m.predict(xb[:256],batch_size=256,verbose=0)
    t0=time.perf_counter(); m.predict(xb,batch_size=256,verbose=0); dt=time.perf_counter()-t0
    json.dump(dict(mode=mode,policy=args.precision,b1_median_ms=float(np.median(t)),b1_p95_ms=float(np.percentile(t,95)),
                   b256_ms_per_beat=dt*1000/len(xb),b256_beats_per_s=len(xb)/dt,tf=tf.__version__),open(W/f"timing_{mode}.json","w"))
else:
    labels=dict(enumerate(["Normal","Supraventricular","Ventricular","Fusion","Unknown"]))
    predicted=m.predict(Xte,batch_size=256,verbose=0).argmax(1)
    plot_gradcam_ecg(m,Xte,yte,predicted,labels,"gradcam")
    plot_shap_ecg(m,Xte,yte,predicted,labels,"shap")
    plot_tsne_embedding(m,Xte,yte,labels,"embedding")
