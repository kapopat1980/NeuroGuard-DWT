"""G-STDM (no erasure code): fixed step, silence gating, pilot-validated frames, partner copies. Parallel over clips."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from methods import *
KEY=2024; clips=make_clips('eval'); ATT=['none','awgn20','rs8k','mp3_64','aac_64','gain0.8']
def one(cn,x,D0,T):
    E,X=make('G-STDM',(D0,T),KEY,nF(x)*M); b=payload(cn,nF(x)*M); y=E(x,b); f=fsnr(x,y); ef,cf=gst_cover(x,len(b),T)
    r=dict(D0=D0,T=T,clip=cn,type=cn[:2],snr=snr(x,y),pesq=pesq_wb(x,y),stoi=(stoi_(x,y) if cn.startswith('sp') else np.nan),p10=np.percentile(f,10),minf=f.min(),embedded_frac=ef,covered_frac=cf)
    for a in ATT: r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7))!=b))
    return r
rows=[]
for D0 in (3000,4500):
    for T in (0,150,500):
        rows+=Parallel(n_jobs=-1)(delayed(one)(cn,x,D0,T) for cn,x in clips); pd.DataFrame(rows).to_csv('results_gstdm.csv',index=False); print(D0,T,flush=True)
print('gstdm done')
