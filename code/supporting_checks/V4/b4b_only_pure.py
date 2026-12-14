# V4/B4: stopped BE family (Pyramid/Tiles) and stopped SEP generator in group protocol.
# VARIANT: stopped only pure family (without MN_ and SEP_noise_), as in scratch/B/p2_classifier.py
# Custom code; checkpoint b4b_only_pure.json after each run (resume skips completed).
import os, json, numpy as np, warnings, time
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_curve
TU=os.path.dirname(os.path.abspath(__file__)); OUT=os.path.join(TU,"b4b_only_pure.json")
W=json.load(open(OUT)) if os.path.exists(OUT) else {}
def save(): json.dump(W,open(OUT+".tmp","w"),indent=1); os.replace(OUT+".tmp",OUT)
Z=np.load(os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../classifier_dataset/dataset.npz")),allow_pickle=True)
U=Z["cert"]|(Z["y"]==0)
X,y,fam=Z["X"][U],Z["y"][U],Z["fam"].astype(str)[U]
assert len(y)==13428, len(y)
_,grp=np.unique(np.round(X,12),axis=0,return_inverse=True); grp=grp.ravel()
def strat(f):
    u,c=np.unique(f,return_counts=True); big=set(u[c>=10])
    return np.array([x if x in big else "_"+x[:3] for x in f])
def gen(f): return "szum" if f.startswith("SEP_szum_") else f[4:]
def run(wmask,seed):
    # remove from training pool states whose feature vector appears in the stopped set
    wg=set(grp[wmask]); pool=np.where(~wmask & ~np.isin(grp,list(wg)))[0]
    nleak=int((~wmask).sum()-len(pool))
    tr_i,te_i=next(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X[pool],strat(fam[pool]),grp[pool]))
    tr=pool[tr_i]; te=pool[te_i]
    assert not set(grp[tr])&set(grp[te]) and not set(grp[tr])&wg
    cvs=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(X[tr],y[tr],grp[tr]))
    m=RandomForestClassifier(n_estimators=500,random_state=seed,n_jobs=20)
    sc=cross_val_predict(m,X[tr],y[tr],cv=cvs,method="predict_proba")[:,1]
    fpr,tpr,th=roc_curve(y[tr],sc); j=next(i for i in range(len(fpr)) if fpr[i]>0)
    T0=float(th[j-1]); T1=float(th[np.where(fpr<=1e-3)[0][-1]])
    m.fit(X[tr],y[tr])
    pw=m.predict_proba(X[wmask])[:,1]; pt=m.predict_proba(X[te])[:,1]
    fw=fam[wmask]
    rod={f:[int((pw[fw==f]>=T0).sum()),int((pw[fw==f]>=T1).sum()),int((fw==f).sum())] for f in np.unique(fw)}
    return dict(T0=T0,T1=T1,rodziny=rod,n_usunietych_przeciekow=nleak,
                test_rec0=float((pt[y[te]==1]>=T0).mean()),test_fp0=int((pt[y[te]==0]>=T0).sum()))
SEEDS=(42,0,1,2,7)
GENS=["sep5","sepN","sepReal","sepSzum","prodMieszany","klasKorel","kulaGB","szum"]
jobs=[]
for rodz in ("Pyramid","Tiles"):
    for s in SEEDS: jobs.append((f"C_{rodz}_{s}",(fam==rodz),s))
for g in []:
    for s in SEEDS: jobs.append((f"B_{g}_{s}",np.array([f.startswith("SEP_") and gen(f)==g for f in fam]),s))
for k,wm,s in jobs:
    if k in W: continue
    t=time.time(); W[k]=run(wm,s); save()
    print(k,W[k]["rodziny"],"leak",W[k]["n_usunietych_przeciekow"],f"{time.time()-t:.0f}s",flush=True)
print("=== completed ===")
