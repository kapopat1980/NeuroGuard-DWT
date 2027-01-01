import numpy as np, pickle, csv, time, sys
from lib import *
G,st=pickle.load(open('guard.pkl','rb')); G2=pickle.load(open('guard2.pkl','rb')); KEY=2024; clips=make_clips('eval'); nb=nF(clips[0][1])*M
bitsets={nm:np.random.default_rng(abs(hash(nm))%2**31).integers(0,2,nb) for nm,_ in clips}
import zlib
bitsets={nm:np.random.default_rng(zlib.crc32(nm.encode())).integers(0,2,nb) for nm,_ in clips}
cfg=[]
for p in (1,3,5,7): cfg.append(('LSB','LSB',p,lambda x,b,p=p:lsb_e(x,b,KEY,p),lambda y,p=p:lsb_x(y,KEY,nb,p)))
for D in (300,600,1200,2400): cfg.append(('DCT-QIM','DCT-QIM',D,lambda x,b,D=D:dct_e(x,b,KEY,D),lambda y,D=D:dct_x(y,KEY,nb,D)))
for D in (300,600,1200,2400): cfg.append(('DWT-QIM','DWT-QIM',D,lambda x,b,D=D:dwtq_e(x,b,KEY,D),lambda y,D=D:dwtq_x(y,KEY,nb,D)))
for A in (100,200,400,800): cfg.append(('DWT-SS','DWT-SS',A,lambda x,b,A=A:dwtss_e(x,b,KEY,A),lambda y,A=A:dwtss_x(y,KEY,nb,A)))
for D in (2000,4000,8000,16000): cfg.append(('DWT-STDM','DWT-STDM',D,lambda x,b,D=D:stdm_fixed_e(x,b,KEY,D),lambda y,D=D:stdm_fixed_x(y,KEY,nb,D)))
for v,nm in (('full','NG-DWT'),('noadv','NG-DWT(-adv)'),('nochan','NG-DWT(-chan)'),('linear','NG-DWT(-NN)')):
    for c in (-3,-2,-1,0,1,2,3): cfg.append((nm,nm,c,lambda x,b,v=v,c=c:ng_e(x,b,KEY,G,v,c),lambda y,v=v,c=c:ng_x(y,KEY,nb,G,v,c)))
for c in (-3,-2,-1,0,1,2,3):
    cfg.append(('NG-v2','NG-v2',c,lambda x,b,c=c:ng2_e(x,b,KEY,G2,'v2',c),lambda y,c=c:ng2_x(y,KEY,nb,G2,'v2',c)))
    cfg.append(('NG-v2P','NG-v2P',c,lambda x,b,c=c:ng2p_e(x,b,KEY,G2,'v2',c),lambda y,c=c:ng2p_x(y,KEY,nb,G2,'v2',c)))
only=sys.argv[1] if len(sys.argv)>1 else None
f=open('results_sweep.csv','w',newline=''); w=csv.writer(f); w.writerow(['method','param','clip','type','snr','psnr','attack','ber']); t0=time.time()
for name,fam,par,E,X in cfg:
    for cn,x in clips:
        b=bitsets[cn]; y=E(x,b); s=snr(x,y); p=psnr(x,y)
        for a in ATTACKS:
            ya=attack(y,a,seed=7); w.writerow([name,par,cn,cn[:2],round(s,3),round(p,3),a,float(np.mean(X(ya)!=b))])
    f.flush(); print(name,par,round(time.time()-t0),flush=True)
