import numpy as np, pickle, time
from lib import *
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
t0=time.time(); T=np.load('targets.npz'); tgt=T['t']; clips=make_clips('train'); F=nF(clips[0][1]); assert len(tgt)==len(clips)*F,(len(tgt),len(clips),F)
ATT=('mp3_64','rs8k','awgn25','awgn20','mp3_128'); Xc=[];Xa=[]
for ci,(nm,x) in enumerate(clips):
    Xc.append(feats_nf(dwt(frames_of(x))))
    for a in ATT: Xa.append(feats_nf(dwt(frames_of(attack(x,a,seed=ci)))))
Xc=np.vstack(Xc); Xa=np.vstack(Xa); ya=np.concatenate([np.tile(tgt.reshape(len(clips),F)[i],(len(ATT),)) for i in range(len(clips))])
X=np.vstack([Xc,Xa]); y=np.r_[tgt,ya]
sc=StandardScaler().fit(X); net=MLPRegressor(hidden_layer_sizes=(32,16),max_iter=800,random_state=0,tol=1e-5).fit(sc.transform(X),y)
G2=Guard2(); G2.m['v2']=(sc,net,'nf',True); pickle.dump(G2,open('guard2.pkl','wb'))
print('guard2 trained: frames',len(X),'time',round(time.time()-t0),'s')
