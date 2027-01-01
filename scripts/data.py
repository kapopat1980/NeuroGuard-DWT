"""Real-audio loader for Kaggle. Scans /kaggle/input, groups files into speech / music / ambient by path keywords,
takes one 4 s window per file (16 kHz mono, RMS 3000, 16-bit) and keeps train and eval files disjoint.
Override the automatic grouping by editing MANUAL (substrings of the file path)."""
import os, re, csv, math, hashlib, numpy as np, scipy.signal as ss
ROOTS=os.environ.get('NG_INPUT','/kaggle/input:/kaggle/working/data').split(':')
N_TRAIN=int(os.environ.get('NG_NTRAIN','30')); N_EVAL=int(os.environ.get('NG_NEVAL','40')); SEED=int(os.environ.get('NG_SEED','0'))
MANUAL={'speech':[], 'music':[], 'ambient':[]}      # e.g. {'speech':['librispeech/dev-clean'], 'music':['genres_original'], 'ambient':['esc50']}
PATS={'ambient':r'esc-?50|urbansound|environmental|ambient|audioset','music':r'gtzan|genres|musdb|fma|music|maestro','speech':r'libri|vctk|speech|common.?voice|tedlium|voice'}
EXTS=('.wav','.flac','.mp3','.ogg','.m4a')
def scan():
    cats={'speech':[],'music':[],'ambient':[]}
    walk=[w for R in ROOTS for w in os.walk(R)]
    for root,_,fs in walk:
        for f in fs:
            if not f.lower().endswith(EXTS): continue
            p=os.path.join(root,f); lp=p.lower(); done=False
            for c,subs in MANUAL.items():
                if any(s.lower() in lp for s in subs): cats[c].append(p); done=True; break
            if done: continue
            if any(MANUAL.values()): continue
            for c in ('ambient','music','speech'):
                if re.search(PATS[c],lp): cats[c].append(p); break
    for c in cats:
        seen={}; 
        for p in sorted(cats[c],key=lambda q:(os.path.basename(q),q)): seen.setdefault(os.path.basename(p),p)
        cats[c]=[seen[k] for k in sorted(seen)]   # one file per basename, order independent of the dataset copy
    return cats
def report():
    cats=scan()
    for c,v in cats.items(): print(f'{c:8s} {len(v):6d} files', (v[:2] if v else 'NONE FOUND'))
    need=N_TRAIN+N_EVAL
    for c,v in cats.items():
        if len(v)<need: print(f'WARNING: {c} has {len(v)} files, {need} wanted (train {N_TRAIN} + eval {N_EVAL}); fewer clips will be used / add a dataset or edit MANUAL')
def _load(path):
    import lib
    x=None
    try:
        import soundfile as sf
        x,sr=sf.read(path,dtype='float32',always_2d=True); x=x.mean(1)
    except Exception:
        pass
    if x is None and path.lower().endswith('.wav'):
        try:
            from scipy.io import wavfile
            sr,x=wavfile.read(path); x=x.astype(np.float64); x=x/(np.abs(x).max()+1e-9) if x.dtype.kind=='f' else x/32768.0
            if x.ndim>1: x=x.mean(1)
        except Exception: x=None
    if x is None:
        import librosa
        x,sr=librosa.load(path,sr=None,mono=True)
    if sr!=lib.FS:
        g=math.gcd(int(sr),lib.FS); x=ss.resample_poly(x,lib.FS//g,int(sr)//g)
    return x.astype(np.float64)
def _window(x,rng,n):
    if len(x)<n:
        if n-len(x)<=0.02*n: x=np.r_[x,np.zeros(n-len(x))]
        else: return None
    hop=n//8; starts=np.arange(0,len(x)-n+1,hop)
    if len(starts)==0: starts=np.array([0])
    r=np.array([np.sqrt(np.mean(x[s:s+n]**2)) for s in starts])
    if r.max()<1e-4: return None
    good=starts[r>=0.25*r.max()]; s=int(rng.choice(good)); return x[s:s+n]
def _level(w):
    import lib
    w=w-w.mean(); w=w/(np.sqrt(np.mean(w**2))+1e-12)*3000.0; pk=np.abs(w).max()
    if pk>32000: w=w*32000/pk
    return lib.to16(w)
def make_clips_real(kind):
    import lib
    cats=scan(); out=[]; man=[]; n=int(lib.DUR*lib.FS)
    for ci,(c,pre) in enumerate((('speech','sp'),('music','mu'),('ambient','am'))):
        files=cats[c]; rng=np.random.default_rng(SEED+17*ci); idx=rng.permutation(len(files)); files=[files[i] for i in idx]
        ntr=N_TRAIN if len(files)>=N_TRAIN+N_EVAL else len(files)//2
        pool=files[:ntr] if kind=='train' else files[ntr:]
        want=N_TRAIN if kind=='train' else N_EVAL; k=0
        for p in pool:
            if k>=want: break
            try: x=_load(p)
            except Exception as e: continue
            w=_window(x,np.random.default_rng(SEED+k+ci*1000),n)
            if w is None: continue
            nm=(f'tr{pre}{k:03d}' if kind=='train' else f'{pre}{k:03d}'); out.append((nm,_level(w))); man.append((nm,p,hashlib.sha256(out[-1][1].tobytes()).hexdigest()[:16])); k+=1
        if k<want: print(f'[data] {c}: only {k}/{want} clips for {kind}')
    with open(f'data_manifest_{kind}.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['clip','file','clip_sha256_16']); w.writerows(man)
    if not out: raise RuntimeError('No audio found under '+':'.join(ROOTS)+'. Add datasets (Add Input) or edit MANUAL in data.py')
    return out
if __name__=='__main__': report()
