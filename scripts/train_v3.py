"""Codec-trained guard (v3): robustness targets from codec channels (Opus, AAC, MP3, resampling; no global AWGN), perceptual floor, noise-aware features, augmentation with codec-attacked copies."""
import numpy as np, pickle, time
from lib import *
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
t0=time.time(); clips=make_clips('train'); CH=('opus_24','aac_64','mp3_64','rs8k','opus_12'); KAPPA=12.0; SNRMIN=24.0
X0=[];XA=[];TG=[]
for ci,(nm,x) in enumerate(clips):
    fr=frames_of(x); co=dwt(fr); C=emb_vec(co)
    err=[((emb_vec(dwt(frames_of(attack(x,a,seed=ci))))-C)**2).mean(1) for a in CH[:4]]
    sig=np.sqrt(np.mean(err,axis=0)); rob=np.clip(np.log2(KAPPA*sig+1e-9),1,KMAX); perc=np.clip(0.5*np.log2(12*(fr**2).sum(1)*10**(-SNRMIN/10)/M+1e-9),1,KMAX); t=np.minimum(rob,perc)
    X0.append(feats_nf(co)); TG.append(t)
    for a in CH: XA.append(feats_nf(dwt(frames_of(attack(x,a,seed=ci)))))
X0=np.vstack(X0); XA=np.vstack(XA); TG=np.concatenate(TG); F=nF(clips[0][1]); n=len(CH)
tA=np.concatenate([np.tile(TG[i*F:(i+1)*F],(n,)) for i in range(len(clips))])
X=np.vstack([X0,XA]); y=np.r_[TG,tA]
sc=StandardScaler().fit(X); net=MLPRegressor(hidden_layer_sizes=(32,16),max_iter=800,random_state=0,tol=1e-5).fit(sc.transform(X),y)
G3=Guard2(); G3.m['v3']=(sc,net,'nf',True); pickle.dump(G3,open('guard3.pkl','wb')); print('guard3 trained',round(time.time()-t0),'s; mean target',round(float(TG.mean()),2))
