"""Codec-trained guard (v3) vs fixed STDM and the original guard under Opus, AAC, MP3 and AWGN. Parallel over clips; partial results saved."""
import numpy as np, pandas as pd, pickle
from joblib import Parallel, delayed
from methods import *
G,G2=load_models(); G3=pickle.load(open('guard3.pkl','rb')); KEY=2024; clips=make_clips('eval'); ATT=['none','awgn20','mp3_64','aac_64','opus_24','opus_12']
CFG=[('DWT-STDM',(2000,4000,8000,16000)),('NG-DWT',(0,1,2,3)),('NG-v3',(-2,-1,0,1,2,3))]
def one(name,par,cn,x):
    if name=='NG-v3': E=lambda x,b: ng2_e(x,b,KEY,G3,'v3',par); X=lambda y,nb: ng2_x(y,KEY,nb,G3,'v3',par)
    else:
        E0,X0=make(name,par,KEY,nF(x)*M,G,G2); E=lambda x,b: E0(x,b); X=lambda y,nb: X0(y)
    b=payload(cn,nF(x)*M); y=E(x,b); r=dict(method=name,param=par,clip=cn,type=cn[:2],snr=snr(x,y))
    for a in ATT: r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7),len(b))!=b))
    return r
rows=[]
for name,pars in CFG:
    for par in pars:
        rows+=Parallel(n_jobs=-1)(delayed(one)(name,par,cn,x) for cn,x in clips); pd.DataFrame(rows).to_csv('results_opus_guard.csv',index=False); print(name,par,flush=True)
print('opus guard done')
