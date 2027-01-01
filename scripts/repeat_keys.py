"""Repeats with several keys/payloads and bootstrap confidence intervals over clips; plus AAC."""
import numpy as np, pandas as pd, json
from methods import *
G,G2=load_models(); clips=make_clips('eval'); ops=json.load(open('operating_points.json')); KEYS=(11,12,13); ATT=['none','awgn20','rs8k','mp3_64','aac_64']
rows=[]
for lab,name in MAIN:
    par=ops[name]
    for key in KEYS:
        E,X=make(name,par,key,nF(clips[0][1])*M,G,G2)
        for cn,x in clips:
            b=payload(cn,nF(x)*M,key); y=E(x,b); r=dict(method=lab,key=key,clip=cn,type=cn[:2],snr=snr(x,y))
            for a in ATT: r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7+key))!=b))
            rows.append(r)
    print(lab,flush=True)
D=pd.DataFrame(rows); D.to_csv('results_keys.csv',index=False); rng=np.random.default_rng(0); out=[]
for lab,_ in MAIN:
    d=D[D.method==lab].groupby('clip').mean(numeric_only=True)
    r=dict(method=lab,snr=d.snr.mean())
    for a in ATT:
        v=d['ber_'+a].values; bs=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]; r[a+'_mean']=v.mean(); r[a+'_lo']=np.percentile(bs,2.5); r[a+'_hi']=np.percentile(bs,97.5)
    out.append(r)
pd.DataFrame(out).to_csv('results_keys_ci.csv',index=False); print('keys done')
