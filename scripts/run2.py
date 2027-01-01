import numpy as np, pandas as pd, pickle, zlib, json, warnings
warnings.filterwarnings('ignore')
from lib import *
try:
    from pesq import pesq
except Exception:
    pesq=None
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
G,st=pickle.load(open('guard.pkl','rb')); G2=pickle.load(open('guard2.pkl','rb')); KEY=2024; clips=make_clips('eval'); nb=nF(clips[0][1])*M
bits={nm:np.random.default_rng(zlib.crc32(nm.encode())).integers(0,2,nb) for nm,_ in clips}
def cfg(name,par):
    if name=='LSB': par=int(par); return (lambda x,b:lsb_e(x,b,KEY,par)),(lambda y:lsb_x(y,KEY,nb,par))
    if name=='DCT-QIM': return (lambda x,b:dct_e(x,b,KEY,par)),(lambda y:dct_x(y,KEY,nb,par))
    if name=='DWT-QIM': return (lambda x,b:dwtq_e(x,b,KEY,par)),(lambda y:dwtq_x(y,KEY,nb,par))
    if name=='DWT-SS': return (lambda x,b:dwtss_e(x,b,KEY,par)),(lambda y:dwtss_x(y,KEY,nb,par))
    if name=='DWT-STDM': return (lambda x,b:stdm_fixed_e(x,b,KEY,par)),(lambda y:stdm_fixed_x(y,KEY,nb,par))
    if name=='NG-v2': return (lambda x,b:ng2_e(x,b,KEY,G2,'v2',par)),(lambda y:ng2_x(y,KEY,nb,G2,'v2',par))
    if name=='NG-v2P': return (lambda x,b:ng2p_e(x,b,KEY,G2,'v2',par)),(lambda y:ng2p_x(y,KEY,nb,G2,'v2',par))
    v={'NG-DWT':'full','NG-DWT(-adv)':'noadv','NG-DWT(-chan)':'nochan','NG-DWT(-NN)':'linear'}[name]
    return (lambda x,b:ng_e(x,b,KEY,G,v,par)),(lambda y:ng_x(y,KEY,nb,G,v,par))
S=pd.read_csv('results_sweep.csv'); S['param']=S['param'].astype(float)
agg=S[S.attack=='none'].groupby(['method','param']).snr.mean().reset_index()
att=[a for a in ATTACKS if a!='none']
S['abs']=S.attack.isin(['awgn30','awgn20','rs8k','lp4k','lp2k','mp3_128','mp3_64','gain0.8'])
sweep=S.groupby(['method','param','attack']).ber.mean().unstack().reset_index().merge(agg,on=['method','param']); sweep['mean_ber_all']=sweep[att].mean(axis=1)
sweep.to_csv('sweep_summary.csv',index=False)
ops={}
for m in agg.method.unique():
    a=agg[agg.method==m]; ops[m]=float(a.iloc[(a.snr-30).abs().argmin()].param)
ops['LSB-1']=1.0; json.dump(ops,open('operating_points.json','w'))
rows=[];stego={}
def run_cfg(label,name,par):
    E,X=cfg(name,par); out=[]
    for cn,x in clips:
        y=E(x,bits[cn]); stego[(label,cn)]=y; r=dict(method=label,clip=cn,type=cn[:2],snr=snr(x,y),psnr=psnr(x,y))
        try: r['pesq']=pesq(FS,x.astype(float)/32768,y.astype(float)/32768,'wb')
        except Exception: r['pesq']=np.nan
        for a in ATTACKS: r['ber_'+a]=float(np.mean(X(attack(y,a,seed=7))!=bits[cn]))
        out.append(r)
    return out
labels=[('LSB-1','LSB',1),('LSB@30dB','LSB',ops['LSB']),('DCT-QIM','DCT-QIM',ops['DCT-QIM']),('DWT-QIM','DWT-QIM',ops['DWT-QIM']),('DWT-SS','DWT-SS',ops['DWT-SS']),
        ('DWT-STDM (fixed)','DWT-STDM',ops['DWT-STDM']),('NG-DWT (proposed)','NG-DWT',ops['NG-DWT']),('NG-DWT -adv','NG-DWT(-adv)',ops['NG-DWT(-adv)']),
        ('NG-DWT -chan','NG-DWT(-chan)',ops['NG-DWT(-chan)']),('NG-DWT -NN (linear)','NG-DWT(-NN)',ops['NG-DWT(-NN)']),('NG-DWT v2','NG-v2',ops['NG-v2']),('NG-DWT v2P (pilots)','NG-v2P',ops['NG-v2P'])]
for l,n,p in labels: rows+=run_cfg(l,n,p); print('done',l,flush=True)
R=pd.DataFrame(rows); R.to_csv('results_operating_points.csv',index=False)
np.savez('stego_ops.npz',**{f'{l}|{cn}':y for (l,cn),y in stego.items()})
# ---- steganalysis (clip-grouped CV, independent hand-crafted feature set)
def seg_feats(s):
    s=s.astype(float); f=[]; co=pywt.wavedec(s,'db4',level=6)
    for c in co[1:]:
        e=np.mean(c**2)+1; f+=[np.log10(e),kurtosis(c),skew(c),np.log10(np.mean(np.diff(c)**2)+1)-np.log10(e)]
    fr,P=ss.welch(s,FS,nperseg=512); ed=np.linspace(0,FS/2,17); f+=[np.log10(P[(fr>=a)&(fr<b+1e-9)].sum()+1e-3) for a,b in zip(ed[:-1],ed[1:])]
    r2=np.diff(s,2); f+=[kurtosis(r2),np.log10(np.var(r2)+1)]; f+=[abs((s.astype(np.int64)&1).mean()-0.5)]
    return np.nan_to_num(np.array(f))
def segs(x): return [x[i*8000:(i+1)*8000] for i in range(8)]
cover_X=[];grp=[]
for gi,(cn,x) in enumerate(clips):
    for s in segs(x): cover_X.append(seg_feats(s)); grp.append(gi)
cover_X=np.array(cover_X); grp=np.array(grp); sa=[]
for l,_,_ in labels:
    SX=np.array([seg_feats(s) for cn,x in clips for s in segs(stego[(l,cn)])])
    X=np.vstack([cover_X,SX]); y=np.r_[np.zeros(len(cover_X)),np.ones(len(SX))]; g=np.r_[grp,grp]
    for cname,clf in (('RF',RandomForestClassifier(150,random_state=0)),('LogReg',make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)))):
        acc=[];auc=[]
        for tr,te in GroupKFold(5).split(X,y,g):
            clf.fit(X[tr],y[tr]); p=clf.predict_proba(X[te])[:,1]; acc.append(np.mean((p>0.5)==y[te])); auc.append(roc_auc_score(y[te],p))
        sa.append(dict(method=l,clf=cname,acc_mean=np.mean(acc),acc_std=np.std(acc),auc_mean=np.mean(auc),auc_std=np.std(auc)))
    # white-box frame detector used inside the guard (never trained on these clips)
    Xf=[];yf=[]
    for cn,x in clips:
        Xf.append(det_feats(dwt(frames_of(x)))); yf.append(np.zeros(nF(x)))
        Xf.append(det_feats(dwt(frames_of(stego[(l,cn)])))); yf.append(np.ones(nF(x)))
    pf=G.D.predict_proba(np.vstack(Xf))[:,1]; yy=np.concatenate(yf)
    sa.append(dict(method=l,clf='GuardDetector(frame)',acc_mean=np.mean((pf>0.5)==yy),acc_std=0,auc_mean=roc_auc_score(yy,pf),auc_std=0))
    print('sa',l,flush=True)
pd.DataFrame(sa).to_csv('results_steganalysis.csv',index=False)
# ---- capacity sweep for proposed method
cap=[]
for m in (1,2,4,8,12,16):
    for cn,x in clips:
        b=np.random.default_rng(zlib.crc32((cn+str(m)).encode())).integers(0,2,nF(x)*m); y=ng_e(x,b,KEY,G,'full',ops['NG-DWT'],m=m)
        r=dict(m=m,bps=m*FS/N,clip=cn,snr=snr(x,y))
        for a in ('none','awgn20','rs8k','mp3_128','mp3_64'): r['ber_'+a]=float(np.mean(ng_x(attack(y,a,seed=7),KEY,len(b),G,'full',ops['NG-DWT'],m=m)!=b))
        cap.append(r)
pd.DataFrame(cap).to_csv('results_capacity.csv',index=False)
# ---- paired stats (Wilcoxon) of proposed vs each other method, per-clip
ref=R[R.method=='NG-DWT (proposed)'].set_index('clip'); stt=[]
for l,_,_ in labels:
    if l.startswith('NG-DWT (p'): continue
    o=R[R.method==l].set_index('clip')
    for k in ('snr','ber_mp3_64','ber_awgn20','ber_rs8k','ber_lp2k'):
        d=(ref[k]-o[k]).values
        try: p=wilcoxon(ref[k].values,o[k].values).pvalue
        except Exception: p=np.nan
        stt.append(dict(vs=l,metric=k,mean_diff=d.mean(),p=p))
for rl in ('NG-DWT v2','NG-DWT v2P (pilots)'):
    rf=R[R.method==rl].set_index('clip')
    for l in ('DWT-STDM (fixed)','NG-DWT (proposed)'):
        o=R[R.method==l].set_index('clip')
        for k in ('snr','pesq','ber_mp3_64','ber_awgn20','ber_rs8k'):
            try: p=wilcoxon(rf[k].values,o[k].values).pvalue
            except Exception: p=np.nan
            stt.append(dict(vs=rl+' vs '+l,metric=k,mean_diff=(rf[k]-o[k]).mean(),p=p))
pd.DataFrame(stt).to_csv('results_stats.csv',index=False); print('ALL DONE')
