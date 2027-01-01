"""AAC and Opus attacks at the operating points, and the payload (capacity) sweep of fixed-step STDM."""
import numpy as np, pandas as pd, json
from methods import *
G,G2=load_models(); KEY=2024; clips=make_clips('eval'); ops=json.load(open('operating_points.json')); ATT=['aac_64','aac_32','opus_24','opus_12']; rows=[]
for lab,name in MAIN:
    E,X=make(name,ops[name],KEY,nF(clips[0][1])*M,G,G2)
    for cn,x in clips:
        b=payload(cn,nF(x)*M); y=E(x,b); r=dict(method=lab,clip=cn,type=cn[:2],snr=snr(x,y))
        for a in ATT: r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7))!=b))
        rows.append(r)
    print(lab,flush=True)
pd.DataFrame(rows).to_csv('results_extra_codecs.csv',index=False)
cap=[]
for m in (1,2,4,8,12,16):
    for cn,x in clips:
        b=payload(cn,nF(x)*m,m); y=stdm_fixed_e(x,b,KEY,ops['DWT-STDM'],m=m); r=dict(m=m,bps=m*FS/N,clip=cn,snr=snr(x,y))
        for a in ('none','awgn20','rs8k','mp3_64'): r['ber_'+a]=float(np.mean(stdm_fixed_x(attack(y,a,seed=7),KEY,len(b),ops['DWT-STDM'],m=m)!=b))
        cap.append(r)
pd.DataFrame(cap).to_csv('results_capacity_fixed.csv',index=False); print('codecs done')
