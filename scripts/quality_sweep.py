"""PESQ and STOI along the strength sweeps (speech clips), so quality can be compared at equal robustness."""
import numpy as np, pandas as pd, json
from methods import *
G,G2=load_models(); KEY=2024; clips=[c for c in make_clips('eval') if c[0].startswith('sp')]
CFG=[('DWT-STDM',(1000,2000,4000,8000,16000)),('NG-DWT',(-1,0,1,2,3)),('NG-v2P',(0,1,2,3)),('NG-DWT(-NN)',(0,1,2,3)),('NG-DWT(-chan)',(-1,0,1,2)),('DWT-QIM',(300,600,1200,2400))]
rows=[]
for name,pars in CFG:
    for par in pars:
        E,X=make(name,par,KEY,nF(clips[0][1])*M,G,G2)
        for cn,x in clips:
            b=payload(cn,nF(x)*M); y=E(x,b)
            r=dict(method=name,param=par,clip=cn,snr=snr(x,y),pesq=pesq_wb(x,y),stoi=stoi_(x,y))
            for a in ('none','awgn20','mp3_64'): r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7))!=b))
            rows.append(r)
        print(name,par,flush=True)
pd.DataFrame(rows).to_csv('results_quality_sweep.csv',index=False)
