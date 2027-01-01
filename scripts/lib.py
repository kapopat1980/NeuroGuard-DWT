import os, numpy as np, pywt, scipy.signal as ss, scipy.fft as sf, subprocess, tempfile, functools
import scipy.io.wavfile as wf
from scipy.stats import kurtosis, skew
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingClassifier
FS=16000; N=1024; LV=4; WV='db4'; DUR=4.0; NC=192; KMAX=14
def to16(z): return np.clip(np.round(z),-32768,32767).astype(np.int16)
def _norm(x,rms=3000.0): return to16(x/(np.sqrt(np.mean(x**2))+1e-12)*rms)
# ---------------- synthetic cover generators (no real recordings are used)
def speech(seed):
    rng=np.random.default_rng(seed); n=int(DUR*FS); t=np.arange(n)/FS; kn=int(DUR*8)+2
    f0=np.interp(t,np.linspace(0,DUR,kn),rng.uniform(95,230,kn))
    ph=np.cumsum(f0/FS); pulses=np.clip(np.diff(np.floor(ph),prepend=0),0,1)
    src=ss.lfilter([1],[1,-1.7,0.75],pulses)
    V=np.array([(730,1090,2440),(270,2290,3010),(300,870,2240),(530,1840,2480),(660,1720,2410),(390,1990,2550)],float)
    seg=int(0.18*FS); ns=n//seg+2; idx=rng.integers(0,len(V),ns); F=np.zeros((n,3))
    for i in range(3): F[:,i]=np.interp(np.arange(n),np.arange(ns)*seg+seg//2,V[idx,i]*rng.uniform(0.92,1.08))
    out=np.zeros(n); zi=[np.zeros(2) for _ in range(3)]; ch=160
    for s in range(0,n,ch):
        y=src[s:s+ch]
        for i in range(3):
            fc=F[s,i]; r=np.exp(-np.pi*(60+0.08*fc)/FS); th=2*np.pi*fc/FS
            y,zi[i]=ss.lfilter([1-r],[1,-2*r*np.cos(th),r*r],y,zi=zi[i])
        out[s:s+ch]=y
    env=np.clip(0.5+0.8*np.sin(2*np.pi*rng.uniform(2.5,4.5)*t+rng.uniform(0,6.28)),0,1)**1.5
    for _ in range(rng.integers(1,3)):
        s0=int(rng.integers(0,n-FS//3)); env[s0:s0+int(rng.integers(FS//8,FS//3))]*=0.02
    b,a=ss.butter(2,3000/(FS/2),'high'); fr=ss.lfilter(b,a,rng.standard_normal(n)); fe=np.zeros(n)
    for _ in range(rng.integers(2,5)):
        s0=int(rng.integers(0,n-FS//6)); fe[s0:s0+FS//10]=rng.uniform(0.2,0.6)
    return _norm(out*env/(np.std(out)+1e-9)+0.5*fr*fe+0.003*rng.standard_normal(n))
def music(seed):
    rng=np.random.default_rng(seed); n=int(DUR*FS); x=np.zeros(n); sc=np.array([0,2,4,7,9]); root=int(rng.integers(48,60)); t0=0.0
    while t0<DUR-0.1:
        d=float(rng.choice([0.25,0.375,0.5]))
        for _ in range(int(rng.integers(1,4))):
            f=440*2**((root+12*int(rng.integers(0,2))+int(rng.choice(sc))-69)/12); L=int(min(d+0.15,DUR-t0)*FS); tt=np.arange(L)/FS
            ph=2*np.pi*np.cumsum(f*(1+0.003*np.sin(2*np.pi*5.5*tt)))/FS
            w=sum(np.sin(h*ph)/h**rng.uniform(1.0,1.8) for h in range(1,9))*np.minimum(tt/0.01,1)*np.exp(-tt*rng.uniform(2,6))
            s0=int(t0*FS); k=max(0,min(L,n-s0)); x[s0:s0+k]+=w[:k]
        t0+=d
    return _norm(x+0.002*rng.standard_normal(n))
def ambient(seed):
    rng=np.random.default_rng(seed); n=int(DUR*FS); t=np.arange(n)/FS
    p=ss.lfilter([0.049922035,-0.095993537,0.050612699,-0.004408786],[1,-2.494956002,2.017265875,-0.522189400],rng.standard_normal(n))
    p=p/np.std(p)*(1+0.5*np.sin(2*np.pi*rng.uniform(0.2,1.0)*t+rng.uniform(0,6.28)))
    for _ in range(3): p=p+0.3*np.sin(2*np.pi*rng.uniform(150,1800)*t+rng.uniform(0,6.28))*(0.5+0.5*np.sin(2*np.pi*rng.uniform(0.2,0.8)*t))
    return _norm(p)
def make_clips(kind):
    q=os.environ.get('NG_QUICK')=='1'
    if kind=='eval':
        n=3 if q else 10
        return [(f'{g.__name__[:2]}{i:02d}',g(base+i)) for g,base in ((speech,0),(music,100),(ambient,200)) for i in range(n)]
    ks=(4,4,4) if q else (14,13,13)
    return [(f'tr{g.__name__[:2]}{i:02d}',g(base+i)) for (g,base),k in zip(((speech,1000),(music,1100),(ambient,1200)),ks) for i in range(k)]
# ---------------- DWT helpers
def frames_of(x): F=len(x)//N; return x[:F*N].reshape(F,N).astype(float)
def dwt(fr): return pywt.wavedec(fr,WV,mode='periodization',level=LV,axis=1)
def idwt(co): return pywt.waverec(co,WV,mode='periodization',axis=1)
def emb_vec(co): return np.concatenate([co[1],co[2]],axis=1)
def set_emb(co,C): co=list(co); co[1]=C[:,:64].copy(); co[2]=C[:,64:].copy(); return co
def rebuild(x,fr_new): y=x.copy(); F=fr_new.shape[0]; y[:F*N]=to16(fr_new.reshape(-1)); return y
@functools.lru_cache(maxsize=64)
def basis(key,F,m):
    rng=np.random.default_rng(key); U=np.zeros((F,m,NC)); L=NC//m; I=np.zeros((F,m,L),int)
    for f in range(F):
        p=rng.permutation(NC)
        for j in range(m):
            I[f,j]=p[j*L:(j+1)*L]; U[f,j,I[f,j]]=rng.choice([-1,1],L)/np.sqrt(L)
    return U,I
def stdm_embed(C,bits,U,D):
    P=np.einsum('fmn,fn->fm',U,C); D=D[:,None]; d=bits*D/2; Q=D*np.round((P-d)/D)+d
    return C+np.einsum('fm,fmn->fn',Q-P,U)
def stdm_extract(C,U,D):
    P=np.einsum('fmn,fn->fm',U,C); D=D[:,None]
    return (np.abs(P-D/2-D*np.round((P-D/2)/D))<np.abs(P-D*np.round(P/D))).astype(int)
# ---------------- baselines (all take cover int16 x, payload bits (F*m,), key)
M=4
def nF(x): return len(x)//N
def lsb_e(x,bits,key,plane=1):
    pos=np.random.default_rng(key).choice(nF(x)*N,len(bits),replace=False); y=x.astype(np.int32); mk=1<<(plane-1)
    y[pos]=(y[pos]&~mk)|(bits.astype(np.int32)*mk); return to16(y)
def lsb_x(y,key,nb,plane=1):
    pos=np.random.default_rng(key).choice(nF(y)*N,nb,replace=False); return (y.astype(np.int32)[pos]>>(plane-1))&1
def _qim(C,bits,I,D):
    C=C.copy(); F=C.shape[0]
    for j in range(I.shape[1]):
        for f in range(F):
            ix=I[f,j]; d=bits[f*I.shape[1]+j]*D/2; C[f,ix]=D*np.round((C[f,ix]-d)/D)+d
    return C
def _qimx(C,I,D):
    F,m,L=I.shape; out=np.zeros(F*m,int)
    for f in range(F):
        for j in range(m):
            c=C[f,I[f,j]]; d0=np.abs(c-D*np.round(c/D)); d1=np.abs(c-D/2-D*np.round((c-D/2)/D)); out[f*m+j]=int((d1<d0).sum()>L/2)
    return out
def dct_e(x,bits,key,D):
    fr=frames_of(x); Cf=sf.dct(fr,type=2,norm='ortho',axis=1); U,I=basis(key,fr.shape[0],M)
    Cf[:,64:256]=_qim(Cf[:,64:256],bits,I,D); return rebuild(x,sf.idct(Cf,type=2,norm='ortho',axis=1))
def dct_x(y,key,nb,D):
    fr=frames_of(y); Cf=sf.dct(fr,type=2,norm='ortho',axis=1); U,I=basis(key,fr.shape[0],M); return _qimx(Cf[:,64:256],I,D)
def dwtq_e(x,bits,key,D):
    co=dwt(frames_of(x)); U,I=basis(key,len(co[0]),M); return rebuild(x,idwt(set_emb(co,_qim(emb_vec(co),bits,I,D))))
def dwtq_x(y,key,nb,D):
    co=dwt(frames_of(y)); U,I=basis(key,len(co[0]),M); return _qimx(emb_vec(co),I,D)
def dwtss_e(x,bits,key,A):
    co=dwt(frames_of(x)); C=emb_vec(co); U,I=basis(key,len(co[0]),M); sg=np.sign(U)*(U!=0); F=C.shape[0]
    s=(2*bits.reshape(F,M)-1)[:,:,None]; C=C+A*np.einsum('fmn,fmn->fn',np.broadcast_to(s,U.shape),sg)
    return rebuild(x,idwt(set_emb(co,C)))
def dwtss_x(y,key,nb,A):
    co=dwt(frames_of(y)); C=emb_vec(co); U,I=basis(key,len(co[0]),M); return (np.einsum('fmn,fn->fm',np.sign(U),C)>0).astype(int).reshape(-1)
def stdm_fixed_e(x,bits,key,D,m=M):
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,m); C=stdm_embed(emb_vec(co),bits.reshape(F,m),U,np.full(F,float(D))); return rebuild(x,idwt(set_emb(co,C)))
def stdm_fixed_x(y,key,nb,D,m=M):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,m); return stdm_extract(emb_vec(co),U,np.full(F,float(D))).reshape(-1)
# ---------------- NeuroGuard-DWT: guard network, detector, training
def pred_feats(co):
    cA=co[0]; E=np.log10((cA**2).sum(1)+100.0); Ep=np.r_[E[:1],E[:-1]]; En=np.r_[E[1:],E[-1:]]
    mg=np.abs(np.fft.rfft(cA,axis=1))[:,1:]+1e-6; fl=np.exp(np.log(mg).mean(1))/mg.mean(1)
    return np.c_[Ep,E,En,fl,np.log10((np.diff(cA,axis=1)**2).sum(1)+100.0)-E,E-Ep]
def det_feats(co):
    def le(a): return np.log10((a**2).sum(1)+1.0)
    def ac(a): a=a-a.mean(1,keepdims=True); return (a[:,1:]*a[:,:-1]).sum(1)/((a*a).sum(1)+1e-9)
    def fl(a): m=np.abs(np.fft.rfft(a,axis=1))+1e-6; return np.exp(np.log(m).mean(1))/m.mean(1)
    a4,d4,d3,d2=co[0],co[1],co[2],co[3]
    return np.c_[le(d4),le(d3),le(d2),le(a4),le(d3)-le(d2),le(d4)-le(a4),kurtosis(d3,axis=1),kurtosis(d4,axis=1),skew(d3,axis=1),ac(d3),ac(d4),fl(d3),fl(d4)]
class Guard:
    def __init__(s): s.m={}
    def predict(s,name,pf):
        if name=='linear': return s.m[name].predict(pf[:,[1]])
        sc,net=s.m[name]; return net.predict(sc.transform(pf))
    def delta(s,name,co,c=0.0):
        k=np.clip(np.round(s.predict(name,pred_feats(co))+c),1,KMAX); return 2.0**k
def ng_e(x,bits,key,G,name='full',c=0.0,m=M):
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,m); D=G.delta(name,co,c)
    return rebuild(x,idwt(set_emb(co,stdm_embed(emb_vec(co),bits.reshape(F,m),U,D))))
def ng_x(y,key,nb,G,name='full',c=0.0,m=M):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,m); return stdm_extract(emb_vec(co),U,G.delta(name,co,c)).reshape(-1)
# ---------------- attacks
def mp3(y,br):
    with tempfile.TemporaryDirectory() as d:
        wf.write(f'{d}/a.wav',FS,y)
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',f'{d}/a.wav','-codec:a','libmp3lame','-b:a',f'{br}k',f'{d}/a.mp3'],check=True)
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',f'{d}/a.mp3','-ar',str(FS),'-ac','1',f'{d}/b.wav'],check=True)
        _,z=wf.read(f'{d}/b.wav')
    z=z.astype(float); n=20000; cc=ss.correlate(z[:n],y[:n].astype(float),'full'); lag=int(np.argmax(cc))-(n-1)
    z=z[lag:] if lag>0 else np.r_[np.zeros(-lag),z]
    z=np.r_[z,np.zeros(max(0,len(y)-len(z)))][:len(y)]; return to16(z)
def _align(z,y):
    z=z.astype(float); n=20000; cc=ss.correlate(z[:n],y[:n].astype(float),'full'); lag=int(np.argmax(cc))-(n-1)
    z=z[lag:] if lag>0 else np.r_[np.zeros(-lag),z]
    z=np.r_[z,np.zeros(max(0,len(y)-len(z)))][:len(y)]; return to16(z)
def codec(y,kind,br):
    """AAC or Opus round trip through ffmpeg (bitrate in kb/s)"""
    with tempfile.TemporaryDirectory() as d:
        wf.write(f'{d}/a.wav',FS,y)
        if kind=='aac': enc=['-c:a','aac','-b:a',f'{br}k']; ext='m4a'
        else: enc=['-c:a','libopus','-b:a',f'{br}k','-application','audio']; ext='opus'
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',f'{d}/a.wav']+enc+[f'{d}/a.{ext}'],check=True)
        subprocess.run(['ffmpeg','-loglevel','error','-y','-i',f'{d}/a.{ext}','-ar',str(FS),'-ac','1',f'{d}/b.wav'],check=True)
        _,z=wf.read(f'{d}/b.wav')
    return _align(z,y)
def attack(y,name,seed=0):
    yf=y.astype(float)
    if name=='none': return y
    if name.startswith('awgn'): return to16(yf+np.random.default_rng(seed).standard_normal(len(y))*np.sqrt(np.mean(yf**2)/10**(int(name[4:])/10)))
    if name=='rs8k': return to16(ss.resample_poly(ss.resample_poly(yf,1,2),2,1))
    if name in('lp4k','lp2k'): return to16(ss.sosfiltfilt(ss.butter(6,(4000 if name=='lp4k' else 2000)/(FS/2),output='sos'),yf))
    if name.startswith('mp3_'): return mp3(y,int(name[4:]))
    if name.startswith('aac_'): return codec(y,'aac',int(name[4:]))
    if name.startswith('opus_'): return codec(y,'opus',int(name[5:]))
    if name=='gain0.8': return to16(yf*0.8)
    raise ValueError(name)
ATTACKS=['none','awgn30','awgn20','rs8k','lp4k','lp2k','mp3_128','mp3_64','gain0.8']
def snr(x,y): x=x.astype(float); return 10*np.log10(np.sum(x**2)/(np.sum((x-y.astype(float))**2)+1e-9))
def psnr(x,y): return 10*np.log10(32767.0**2/(np.mean((x.astype(float)-y.astype(float))**2)+1e-12))

# ================= v2 guard variants (receiver-robust) =================
from scipy.ndimage import median_filter
def feats_orig(co): return pred_feats(co)
def feats_nf(co):
    """noise-aware features: subtract a clip-level noise floor estimated from the cD1 band"""
    cA=co[0]; fl=np.percentile((co[4]**2).mean(1),10)
    Er=np.maximum((cA**2).sum(1)-cA.shape[1]*fl,0.0); E=np.log10(Er+100.0); Ep=np.r_[E[:1],E[:-1]]; En=np.r_[E[1:],E[-1:]]
    mg=np.abs(np.fft.rfft(cA,axis=1))[:,1:]+1e-6; f=np.exp(np.log(mg).mean(1))/mg.mean(1)
    return np.c_[Ep,E,En,f,np.log10((np.diff(cA,axis=1)**2).sum(1)+100.0)-E,E-Ep]
FE={'orig':feats_orig,'nf':feats_nf}
class Guard2:
    def __init__(s): s.m={}
    def delta(s,name,co,c=0.0):
        sc,net,fe,sm=s.m[name]; gg=net.predict(sc.transform(FE[fe](co)))
        if sm: gg=median_filter(gg,size=3,mode='nearest')
        return 2.0**np.clip(np.round(gg+c),1,KMAX)
def ng2_e(x,bits,key,G,name='v2',c=0.0,m=M):
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,m); D=G.delta(name,co,c)
    return rebuild(x,idwt(set_emb(co,stdm_embed(emb_vec(co),bits.reshape(F,m),U,D))))
def ng2_x(y,key,nb,G,name='v2',c=0.0,m=M):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,m); return stdm_extract(emb_vec(co),U,G.delta(name,co,c)).reshape(-1)
MP=6; NPAY=4
def _pil(key,F): return np.random.default_rng(key+99).integers(0,2,(F,MP-NPAY))
def ng2p_e(x,bits,key,G,name='v2',c=0.0):
    """pilot-assisted variant: 4 payload bits + 2 known pilot bits per frame"""
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,MP); D=G.delta(name,co,c)
    allb=np.concatenate([bits.reshape(F,NPAY),_pil(key,F)],axis=1)
    return rebuild(x,idwt(set_emb(co,stdm_embed(emb_vec(co),allb,U,D))))
def ng2p_x(y,key,nb,G,name='v2',c=0.0,cands=(0,-1,1),npil=2):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,MP); D0=G.delta(name,co,c); pl=_pil(key,F)[:,:npil]; C=emb_vec(co)
    ch=stdm_extract(C,U,D0).copy(); found=np.zeros(F,bool)
    for j in cands:
        Dj=np.clip(D0*2.0**j,2.0,2.0**KMAX); bj=stdm_extract(C,U,Dj); ok=(bj[:,NPAY:NPAY+npil]==pl).all(1); take=ok&~found; ch[take]=bj[take]; found|=take
    return ch[:,:NPAY].reshape(-1)

# ================= Gated STDM (G-STDM): fixed step, silence gating, pilot-validated frames, partner copies =================
MG=11
def _gpil(key,F):
    """pilot patterns, never 000: an unembedded frame decodes as zeros and is therefore always rejected"""
    v=np.random.default_rng(key+7).integers(1,8,F); return np.stack([(v>>k)&1 for k in range(3)],axis=1)
def gst_e(x,bits,key,D0,T):
    """frame f carries its own 4 payload bits, the 4 bits of the partner block (f+F/2) and 3 pilot bits; frames with RMS<T are left untouched"""
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,MG); C=emb_vec(co); bl=bits.reshape(F,4)
    allb=np.concatenate([bl,bl[(np.arange(F)+F//2)%F],_gpil(key,F)],axis=1)
    gate=np.sqrt((frames_of(x)**2).mean(1))>=T
    C2=stdm_embed(C,allb,U,np.full(F,float(D0))); C2[~gate]=C[~gate]
    return rebuild(x,idwt(set_emb(co,C2)))
def gst_x(y,key,nb,D0,T=0):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,MG); C=emb_vec(co); D=np.full((F,1),float(D0))
    P=np.einsum('fmn,fn->fm',U,C); t=np.cos(2*np.pi*P/D); hard=(t<0).astype(int); valid=(hard[:,8:11]==_gpil(key,F)).all(1)
    own=t[:,0:4]*valid[:,None]; fp=(np.arange(F)-F//2)%F; part=t[fp][:,4:8]*valid[fp][:,None]
    return ((own+part)<0).astype(int).reshape(-1)
def gst_cover(x,bits_n,T):
    """fraction of frames embedded and fraction of payload blocks with at least one embedded copy"""
    F=len(frames_of(x)); gate=np.sqrt((frames_of(x)**2).mean(1))>=T; cov=gate|gate[(np.arange(F)+F//2)%F]  # block g is in frame g and in frame g-F/2
    cov=gate|gate[(np.arange(F)-F//2)%F]; return gate.mean(),cov.mean()

# ================= G-STDM + erasure code (GE-STDM): sparse-parity code over the partner structure, peeling decoder =================
def _gsup(key,nb=248,d=4):
    rng=np.random.default_rng(key+13); P=np.zeros((nb,d),int)
    for j in range(nb):
        f=j//4; ok=np.array([i for i in range(nb) if i//4!=f]); P[j]=rng.choice(ok,d,replace=False)
    return P
def gec_e(x,bits,key,D0,T):
    """frame f carries systematic block f (4 bits), parity bits 4f..4f+3 (XOR of 4 payload bits of other frames) and 3 pilots; RMS<T frames untouched"""
    co=dwt(frames_of(x)); F=len(co[0]); U,I=basis(key,F,MG); C=emb_vec(co); P=_gsup(key,F*4)
    par=np.array([np.bitwise_xor.reduce(bits[P[j]]) for j in range(F*4)])
    allb=np.concatenate([bits.reshape(F,4),par.reshape(F,4),_gpil(key,F)],axis=1)
    gate=np.sqrt((frames_of(x)**2).mean(1))>=T
    C2=stdm_embed(C,allb,U,np.full(F,float(D0))); C2[~gate]=C[~gate]
    return rebuild(x,idwt(set_emb(co,C2)))
def gec_x(y,key,nb,D0,T=0,ret_info=False):
    co=dwt(frames_of(y)); F=len(co[0]); U,I=basis(key,F,MG); C=emb_vec(co); D=np.full((F,1),float(D0)); P=_gsup(key,F*4)
    Pj=np.einsum('fmn,fn->fm',U,C); hard=(np.cos(2*np.pi*Pj/D)<0).astype(int); valid=(hard[:,8:11]==_gpil(key,F)).all(1)
    val=hard[:,0:4].reshape(-1).copy(); known=np.repeat(valid,4); pv=hard[:,4:8].reshape(-1); pk=np.repeat(valid,4); n0=int(known.sum())
    ch=True
    while ch:
        ch=False
        for j in range(len(P)):
            if not pk[j]: continue
            unk=[i for i in P[j] if not known[i]]
            if len(unk)==1:
                i=unk[0]; v=pv[j]
                for t in P[j]:
                    if t!=i: v^=val[t]
                val[i]=v; known[i]=True; ch=True
    val=np.where(known,val,0)
    return (val,n0,int(known.sum())) if ret_info else val
# ================= real-data hook =================
if os.environ.get('NG_REAL','0')=='1':
    from data import make_clips_real as make_clips
