"""GE-STDM: G-STDM with a sparse-parity erasure code and a peeling decoder. Parallel over clips; partial results are saved after every configuration."""
import numpy as np, pandas as pd, os
from joblib import Parallel, delayed
from methods import *
KEY=2024; clips=make_clips('eval'); ATT=['none','awgn20','rs8k','mp3_64','aac_64','opus_24','gain0.8']
def one(cn,x,D0,T):
    F=nF(x); b=payload(cn,F*4); y=gec_e(x,b,KEY,D0,T); f=fsnr(x,y); ef,cf=gst_cover(x,len(b),T)
    r=dict(D0=D0,T=T,clip=cn,type=cn[:2],snr=snr(x,y),pesq=pesq_wb(x,y),stoi=(stoi_(x,y) if cn.startswith('sp') else np.nan),p10=np.percentile(f,10),minf=f.min(),embedded_frac=ef,covered_frac=cf)
    for a in ATT:
        v,n0,n1=gec_x(attack(y,a,seed=7),KEY,len(b),D0,T,ret_info=True); r['ber_'+a]=float(np.mean(v!=b))
        if a=='none': r['known_before']=n0/len(b); r['known_after']=n1/len(b)
    return r
rows=[]
for D0 in (3000,4500):
    for T in (0,150,500,1000):
        rows+=Parallel(n_jobs=-1)(delayed(one)(cn,x,D0,T) for cn,x in clips); pd.DataFrame(rows).to_csv('results_gec.csv',index=False); print(D0,T,flush=True)
print('gec done')
