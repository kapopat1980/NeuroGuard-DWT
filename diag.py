import numpy as np, pandas as pd, pickle, zlib, json
from lib import *
G,st=pickle.load(open('guard.pkl','rb')); KEY=2024; clips=make_clips('eval'); ops=json.load(open('operating_points.json')); c=ops['NG-DWT']; Df=ops['DWT-STDM']
rows=[]
for cn,x in clips:
    nb=nF(x)*M; b=np.random.default_rng(zlib.crc32(cn.encode())).integers(0,2,nb); F=nF(x)
    yn=ng_e(x,b,KEY,G,'full',c); yf=stdm_fixed_e(x,b,KEY,Df)
    Dsend=G.delta('full',dwt(frames_of(x)),c); lvl=10*np.log10((frames_of(x)**2).mean(1)+1)
    for a in ('awgn20','mp3_64','rs8k','lp2k','gain0.8'):
        ya=attack(yn,a,seed=7); Drec=G.delta('full',dwt(frames_of(ya)),c); eN=(ng_x(ya,KEY,nb,G,'full',c)!=b).reshape(F,M).mean(1)
        eF=(stdm_fixed_x(attack(yf,a,seed=7),KEY,nb,Df)!=b).reshape(F,M).mean(1)
        for f in range(F): rows.append(dict(clip=cn,type=cn[:2],att=a,frame=f,level=lvl[f],mism=int(Dsend[f]!=Drec[f]),errN=eN[f],errF=eF[f],logD=np.log2(Dsend[f])))
D=pd.DataFrame(rows); D.to_csv('results_diag_frames.csv',index=False)
for a in ('awgn20','mp3_64'):
    d=D[D.att==a].copy(); d['terc']=pd.qcut(d.level,3,labels=['low','mid','high'])
    print(a); print(d.groupby('terc',observed=True).agg(level=('level','mean'),logD=('logD','mean'),mism=('mism','mean'),errN=('errN','mean'),errF=('errF','mean')).round(3))
print(D.groupby('att').agg(mism=('mism','mean')).round(3))
for a in ('awgn20','mp3_64','rs8k','lp2k','gain0.8'):
    d=D[D.att==a]; print(a,'BER matched',round(d[d.mism==0].errN.mean(),3),'n',(d.mism==0).sum(),'mismatched',round(d[d.mism==1].errN.mean(),3) if (d.mism==1).any() else None,'n',(d.mism==1).sum())
# per-clip distribution
R=pd.read_csv('results_operating_points.csv')
for m in ('DWT-STDM (fixed)','NG-DWT (proposed)'):
    d=R[R.method==m]; print(m,{a:(round(d['ber_'+a].median(),3),round(d['ber_'+a].quantile(.9),3),round(d['ber_'+a].max(),3)) for a in ('awgn20','mp3_64')})
