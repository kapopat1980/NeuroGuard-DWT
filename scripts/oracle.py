"""Upper bounds: (a) guard with ORACLE step (the receiver is given the sender's steps); (b) fixed-step STDM with ORACLE silence gating."""
import numpy as np, pandas as pd, json
from methods import *
G,G2=load_models(); KEY=2024; clips=make_clips('eval'); ops=json.load(open('operating_points.json'))
ATT=['none','awgn30','awgn20','rs8k','lp2k','mp3_64','gain0.8']; rows=[]; rows2=[]
for cn,x in clips:
    F=nF(x); nb=F*M; b=payload(cn,nb); co=dwt(frames_of(x)); U,I=basis(KEY,F,M); C=emb_vec(co); bm=b.reshape(F,M)
    for lab,fn in (('oracle v1',lambda c:G.delta('full',co,c)),('oracle linear',lambda c:G.delta('linear',co,c)),('oracle v2',lambda c:G2.delta('v2',co,c))):
        for c in (-1,0,1,2,3):
            D=fn(c); y=rebuild(x,idwt(set_emb(co,stdm_embed(C,bm,U,D)))); s=snr(x,y)
            for a in ATT:
                cr=dwt(frames_of(attack(y,a,seed=7))); bh=stdm_extract(emb_vec(cr),U,D).reshape(-1)
                rows.append(dict(method=lab,param=c,clip=cn,type=cn[:2],snr=s,attack=a,ber=float(np.mean(bh!=b))))
    rms=np.sqrt((frames_of(x)**2).mean(1))
    for D0 in (2000,4000,8000):
        for T in (0,100,300,1000):
            gate=rms>=T; D=np.full(F,float(D0)); C2=stdm_embed(C,bm,U,D); C2[~gate]=C[~gate]
            y=rebuild(x,idwt(set_emb(co,C2))); f=fsnr(x,y); sel=np.repeat(gate,M)
            r=dict(D0=D0,T=T,clip=cn,type=cn[:2],snr=snr(x,y),pesq=pesq_wb(x,y),stoi=stoi_(x,y),p10=np.percentile(f,10),minf=f.min(),embedded_frac=gate.mean())
            for a in ('none','awgn20','mp3_64'):
                cr=dwt(frames_of(attack(y,a,seed=7))); bh=stdm_extract(emb_vec(cr),U,D).reshape(-1)
                r['ber_'+a]=float(np.mean((bh!=b)[sel])) if sel.any() else np.nan
            rows2.append(r)
pd.DataFrame(rows).to_csv('results_oracle.csv',index=False); pd.DataFrame(rows2).to_csv('results_oracle_gate.csv',index=False); print('oracle done')
