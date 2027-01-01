import numpy as np, pickle, sys, time
from lib import *
KAPPA=12.0; DELTA_P=0.08; SNR_MIN=24.0; KEY=777
def fit_net(X,y,seed=0):
    sc=StandardScaler().fit(X); net=MLPRegressor(hidden_layer_sizes=(32,16),max_iter=800,random_state=seed,tol=1e-5).fit(sc.transform(X),y); return sc,net
def crossfit(DFc,DFs,cid,extra=None,wextra=1.0):
    K=DFs.shape[0]; P=np.zeros(DFs.shape[:2]); Pc=np.zeros(len(DFc)); Kw=K+(1 if extra is not None else 0)
    for f in (0,1):
        tr=cid%2!=f; te=~tr
        X=[DFc[tr]]+[DFs[k][tr] for k in range(K)]; y=[np.zeros(tr.sum())]+[np.ones(tr.sum())]*K
        w=[np.full(tr.sum(),float(Kw))]+[np.ones(tr.sum())]*K
        if extra is not None: X.append(extra[tr]); y.append(np.ones(tr.sum())); w.append(np.full(tr.sum(),wextra))
        clf=HistGradientBoostingClassifier(max_iter=80,max_depth=4,random_state=0).fit(np.vstack(X),np.concatenate(y),sample_weight=np.concatenate(w))
        for k in range(K): P[k,te]=clf.predict_proba(DFs[k][te])[:,1]
        Pc[te]=clf.predict_proba(DFc[te])[:,1]
    X=[DFc]+[DFs[k] for k in range(K)]; y=[np.zeros(len(DFc))]+[np.ones(len(DFc))]*K; w=[np.full(len(DFc),float(Kw))]+[np.ones(len(DFc))]*K
    if extra is not None: X.append(extra); y.append(np.ones(len(DFc))); w.append(np.full(len(DFc),wextra))
    D=HistGradientBoostingClassifier(max_iter=80,max_depth=4,random_state=0).fit(np.vstack(X),np.concatenate(y),sample_weight=np.concatenate(w))
    return P-Pc[None,:],D
def caps_from(P):
    K,T=P.shape; cap=np.ones(T)
    for t in range(T):
        bad=np.where(P[:,t]>DELTA_P)[0]; cap[t]=(bad[0] if len(bad) else K)   # largest safe k (index i <-> k=i+1)
    return np.clip(cap,1,KMAX)
def train_guard(verbose=True):
    t0=time.time(); G=Guard(); clips=make_clips('train')
    PF,DFc,SIG,cid,PERC=[],[],[],[],[]; DFs=[[] for _ in range(KMAX)]; rng=np.random.default_rng(1)
    for ci,(nm,x) in enumerate(clips):
        fr=frames_of(x); co=dwt(fr); F=fr.shape[0]; C=emb_vec(co); U,I=basis(KEY,F,M)
        PERC.append(0.5*np.log2(12*(fr**2).sum(1)*10**(-SNR_MIN/10)/M+1e-9)); PF.append(pred_feats(co)); DFc.append(det_feats(co)); cid+= [ci]*F
        err=[]
        for a in ('mp3_64','rs8k','awgn25'):
            ca=emb_vec(dwt(frames_of(attack(x,a,seed=ci)))); err.append(((ca-C)**2).mean(1))
        SIG.append(np.sqrt(np.mean(err,axis=0)))
        bits=rng.integers(0,2,(F,M))
        for k in range(1,KMAX+1):
            C2=stdm_embed(C,bits,U,np.full(F,2.0**k)); y=rebuild(x,idwt(set_emb(co,C2))); DFs[k-1].append(det_feats(dwt(frames_of(y))))
    PF=np.vstack(PF); DFc=np.vstack(DFc); SIG=np.concatenate(SIG); PERC=np.clip(np.concatenate(PERC),1,KMAX); cid=np.array(cid); DFs=np.stack([np.vstack(d) for d in DFs])
    rob=np.minimum(np.clip(np.log2(KAPPA*SIG+1e-9),1,KMAX),PERC)
    if verbose: print('train frames',len(PF),'time',round(time.time()-t0),flush=True)
    G.m['noadv']=fit_net(PF,rob)
    P1,D1=crossfit(DFc,DFs,cid); cap1=caps_from(P1); G.m['nochan']=fit_net(PF,np.minimum(cap1,PERC))
    t1=np.minimum(rob,cap1); G.m['round1']=fit_net(PF,t1)
    # round 2: hard negatives = frames embedded with round-1 guard's own steps
    hard=[]; ix=0
    for ci,(nm,x) in enumerate(clips):
        fr=frames_of(x); co=dwt(fr); F=fr.shape[0]; U,I=basis(KEY,F,M)
        sc,net=G.m['round1']; D=2.0**np.clip(np.round(net.predict(sc.transform(pred_feats(co)))),1,KMAX)
        C2=stdm_embed(emb_vec(co),rng.integers(0,2,(F,M)),U,D); hard.append(det_feats(dwt(frames_of(rebuild(x,idwt(set_emb(co,C2)))))))
    P2,D2=crossfit(DFc,DFs,cid,extra=np.vstack(hard)); cap2=caps_from(P2); t2=np.minimum(rob,cap2)
    G.m['full']=fit_net(PF,t2); lr=LinearRegression().fit(PF[:,[1]],t2); G.m['linear']=lr; G.D=D2
    np.savez('targets.npz',PF=PF,t=t2)
    st=dict(frames=len(PF),rob_mean=float(rob.mean()),cap1_mean=float(cap1.mean()),perc_mean=float(PERC.mean()),cap2_mean=float(cap2.mean()),t2_mean=float(t2.mean()),
            frac_cap_binding=float((cap2<rob).mean()),
            mlp_r2=float(1-np.var(t2-G.m['full'][1].predict(G.m['full'][0].transform(PF)))/np.var(t2)),lin_r2=float(lr.score(PF[:,[1]],t2)),time=round(time.time()-t0))
    if verbose: print(st,flush=True)
    return G,st
if __name__=='__main__':
    G,st=train_guard(); pickle.dump((G,st),open('guard.pkl','wb')); print('saved')
