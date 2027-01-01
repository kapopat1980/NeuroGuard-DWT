"""Deep steganalyser (1-D CNN on raw waveform) for every operating point. Needs PyTorch (GPU optional). Grouped 5-fold CV by clip."""
import numpy as np, pandas as pd, sys, time
from lib import *
try:
    import torch, torch.nn as nn
except Exception as e:
    print('PyTorch not available, skipping deep steganalysis:',e); sys.exit(0)
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
dev='cuda' if torch.cuda.is_available() else 'cpu'; print('device',dev)
torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
try: torch.use_deterministic_algorithms(True,warn_only=True)
except Exception: pass
SEEDS=(0,1,2)
EPOCHS=int(__import__('os').environ.get('NG_EPOCHS','25')); SEG=16000; HOP=8000
Z=np.load('stego_ops.npz'); labels=sorted({k.split('|')[0] for k in Z.files}); clips=make_clips('eval'); names=[c[0] for c in clips]
def segs(x): return [x[i:i+SEG] for i in range(0,len(x)-SEG+1,HOP)]
cov=[];grp=[]
for gi,(cn,x) in enumerate(clips):
    for s in segs(x): cov.append(s); grp.append(gi)
cov=np.array(cov,dtype=np.float32)/3000.0; grp=np.array(grp)
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        def blk(i,o,k): return nn.Sequential(nn.Conv1d(i,o,k,padding=k//2),nn.BatchNorm1d(o),nn.ReLU(),nn.MaxPool1d(4))
        s.f=nn.Sequential(blk(1,16,9),blk(16,32,9),blk(32,64,9),blk(64,64,5)); s.h=nn.Linear(128,2)
    def forward(s,x):
        x=x[:,1:]-x[:,:-1]; x=x.unsqueeze(1); z=s.f(x); z=torch.cat([z.mean(2),z.amax(2)],1); return s.h(z)
def fit_eval(Xtr,ytr,Xte,yte,seed=0):
    torch.manual_seed(seed); m=Net().to(dev); opt=torch.optim.Adam(m.parameters(),1e-3,weight_decay=1e-4)
    Xt=torch.tensor(Xtr).to(dev); yt=torch.tensor(ytr).long().to(dev); n=len(Xt)
    for ep in range(EPOCHS):
        m.train(); perm=torch.randperm(n,device=dev)
        for i in range(0,n,64):
            b=perm[i:i+64]; 
            if len(b)<2: continue
            opt.zero_grad(); loss=nn.functional.cross_entropy(m(Xt[b]),yt[b]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): p=torch.softmax(m(torch.tensor(Xte).to(dev)),1)[:,1].cpu().numpy()
    return np.mean((p>0.5)==yte),roc_auc_score(yte,p)
rows=[]
for l in labels:
    st=[]
    for gi,cn in enumerate(names):
        for s in segs(Z[f'{l}|{cn}']): st.append(s)
    st=np.array(st,dtype=np.float32)/3000.0; X=np.vstack([cov,st]); y=np.r_[np.zeros(len(cov)),np.ones(len(st))]; g=np.r_[grp,grp]
    acc=[];auc=[]
    for tr,te in GroupKFold(5).split(X,y,g):
        rs=[fit_eval(X[tr],y[tr],X[te],y[te],seed=sd) for sd in SEEDS]; acc.append(np.mean([r[0] for r in rs])); auc.append(np.mean([r[1] for r in rs]))
    rows.append(dict(method=l,cnn_acc_mean=np.mean(acc),cnn_acc_std=np.std(acc),cnn_auc_mean=np.mean(auc),cnn_auc_std=np.std(auc))); print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('results_deep_steganalysis.csv',index=False)
