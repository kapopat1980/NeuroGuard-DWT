import os; os.makedirs('figs',exist_ok=True)
import numpy as np, pandas as pd, pickle, zlib, json, time
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from lib import *
plt.rcParams.update({'font.size':8,'axes.grid':True,'grid.alpha':.3,'figure.dpi':200,'savefig.bbox':'tight'})
G,st=pickle.load(open('guard.pkl','rb')); KEY=2024; clips=make_clips('eval'); nb=nF(clips[0][1])*M; ops=json.load(open('operating_points.json'))
bits={nm:np.random.default_rng(zlib.crc32(nm.encode())).integers(0,2,nb) for nm,_ in clips}
R=pd.read_csv('results_operating_points.csv'); SW=pd.read_csv('sweep_summary.csv'); SA=pd.read_csv('results_steganalysis.csv'); CAP=pd.read_csv('results_capacity.csv')
ex={}
# ---- extras: per-frame SNR percentile + timing, proposed vs fixed STDM
def fsnr(x,y):
    a=frames_of(x); b=frames_of(y); return 10*np.log10((a**2).sum(1)/(((a-b)**2).sum(1)+1e-9)+1e-12)
rows=[]; tE=[];tX=[]
for cn,x in clips:
    b=bits[cn]
    t=time.time(); yn=ng_e(x,b,KEY,G,'full',ops['NG-DWT']); tE.append(time.time()-t); t=time.time(); ng_x(yn,KEY,nb,G,'full',ops['NG-DWT']); tX.append(time.time()-t)
    yf=stdm_fixed_e(x,b,KEY,ops['DWT-STDM']); yd=dwtq_e(x,b,KEY,ops['DWT-QIM'])
    for l,y in (('NG-DWT (proposed)',yn),('DWT-STDM (fixed)',yf),('DWT-QIM',yd)):
        f=fsnr(x,y); rows.append(dict(method=l,clip=cn,type=cn[:2],p10=np.percentile(f,10),minf=f.min()))
FS_=pd.DataFrame(rows); FS_.to_csv('results_framesnr.csv',index=False)
ex['timing_embed_ms']=float(np.mean(tE)*1000); ex['timing_extract_ms']=float(np.mean(tX)*1000)
# ---- Fig: guard delta map on a speech clip
cn,x=clips[1]; co=dwt(frames_of(x)); D=G.delta('full',co,ops['NG-DWT']); Ef=10*np.log10((frames_of(x)**2).mean(1)+1)
fig,ax=plt.subplots(2,1,figsize=(3.4,3.0),sharex=True); t=np.arange(len(Ef))*N/FS
ax[0].plot(t,Ef,'k'); ax[0].set_ylabel('Frame level (dB)'); ax[1].step(t,np.log2(D),where='mid',c='C3'); ax[1].axhline(np.log2(ops['DWT-STDM']),ls='--',c='C0',label='fixed-step baseline'); ax[1].set_ylabel('$\\log_2\\Delta_f$'); ax[1].set_xlabel('Time (s)'); ax[1].legend(fontsize=6)
plt.savefig('figs/fig_deltamap.png'); plt.close()
# ---- Fig: tradeoff SNR vs BER
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6)); sty={'DCT-QIM':'s-','DWT-QIM':'^-','DWT-SS':'v-','DWT-STDM':'o-','NG-DWT':'D-','NG-v2':'P-','NG-v2P':'*-','LSB':'x:'}
for k,name in enumerate(['mp3_64','awgn20']):
    for m,s in sty.items():
        d=SW[SW.method==m].sort_values('snr'); ax[k].plot(d.snr,d[name],s,ms=3,label=m)
    ax[k].set_xlabel('Mean SNR (dB)'); ax[k].set_ylabel('BER'); ax[k].set_title(['After MP3 64 kb/s','After AWGN (20 dB)'][k]); ax[k].set_xlim(15,55)
ax[0].legend(fontsize=6,ncol=2); plt.savefig('figs/fig_tradeoff.png'); plt.close()
# ---- Fig: BER per attack
att=['awgn30','awgn20','rs8k','lp4k','lp2k','mp3_128','mp3_64','gain0.8']; sel=['DCT-QIM','DWT-QIM','DWT-STDM (fixed)','NG-DWT (proposed)','NG-DWT v2','NG-DWT v2P (pilots)']
fig,ax=plt.subplots(figsize=(7.0,2.5)); w=.14
for i,m in enumerate(sel):
    d=R[R.method==m]; mu=[d['ber_'+a].mean() for a in att]; sd=[d['ber_'+a].std() for a in att]; ax.bar(np.arange(len(att))+i*w,mu,w,yerr=sd,capsize=1.5,label=m,error_kw={'lw':.6})
ax.set_xticks(np.arange(len(att))+2.5*w); ax.set_xticklabels(att); ax.set_ylabel('BER (mean ± std)'); ax.legend(fontsize=6); plt.savefig('figs/fig_ber_attacks.png'); plt.close()
# ---- Fig: PESQ box
ms=['LSB-1','DCT-QIM','DWT-QIM','DWT-SS','DWT-STDM (fixed)','NG-DWT (proposed)','NG-DWT v2','NG-DWT v2P (pilots)']
fig,ax=plt.subplots(figsize=(3.4,2.6)); ax.boxplot([R[(R.method==m)&(R.type=='sp')].pesq.dropna() for m in ms],tick_labels=['LSB-1','DCT\nQIM','DWT\nQIM','DWT\nSS','DWT\nSTDM','NG\nv1','NG\nv2','NG\nv2P'],showfliers=False); ax.set_ylabel('PESQ-WB (speech clips)'); plt.savefig('figs/fig_pesq.png'); plt.close()
# ---- Fig: steganalysis
d=SA[SA.clf=='RF']; fig,ax=plt.subplots(figsize=(3.4,2.6)); ax.barh(d.method,d.acc_mean,xerr=d.acc_std,capsize=1.5,error_kw={'lw':.6}); ax.axvline(.5,c='k',ls='--',lw=.8); ax.set_xlabel('Detection accuracy (RF, grouped 5-fold)'); ax.invert_yaxis(); ax.set_xlim(.4,.9); plt.savefig('figs/fig_steganalysis.png'); plt.close()
# ---- Fig: capacity
C=CAP.groupby('bps').mean(numeric_only=True).reset_index(); fig,ax=plt.subplots(1,2,figsize=(3.6,2.3)); ax[0].plot(C.bps,C.snr,'o-'); ax[0].set_xlabel('Payload (bit/s)'); ax[0].set_ylabel('SNR (dB)')
for a in ('awgn20','mp3_64','rs8k'): ax[1].plot(C.bps,C['ber_'+a],'o-',ms=3,label=a)
ax[1].set_xlabel('Payload (bit/s)'); ax[1].set_ylabel('BER'); ax[1].legend(fontsize=6); plt.tight_layout(); plt.savefig('figs/fig_capacity.png'); plt.close()
# ---- Fig: waveform / spectrogram
cn,x=clips[1]; y=ng_e(x,bits[cn],KEY,G,'full',ops['NG-DWT']); fig,ax=plt.subplots(3,1,figsize=(3.4,3.6)); tt=np.arange(len(x))/FS
ax[0].plot(tt,x,lw=.3,c='k'); ax[0].set_ylabel('Cover')
d=(y.astype(float)-x.astype(float)); ax[1].plot(tt,d,lw=.3,c='C3'); ax[1].set_ylabel('Stego − cover')
f,t2,Sx=ss.spectrogram(d,FS,nperseg=512); ax[2].pcolormesh(t2,f,10*np.log10(Sx+1e-3),shading='auto',cmap='magma'); ax[2].set_ylabel('Diff. spectrum (Hz)'); ax[2].set_xlabel('Time (s)'); ax[2].grid(False); plt.tight_layout(); plt.savefig('figs/fig_wave.png'); plt.close()
# ---- Fig: block diagram
fig,ax=plt.subplots(figsize=(7.0,2.7)); ax.axis('off'); ax.set_xlim(0,14); ax.set_ylim(0,5.4)
def box(x0,y0,w,h,t,c='#e8eef9'):
    ax.add_patch(FancyBboxPatch((x0,y0),w,h,boxstyle='round,pad=0.05',fc=c,ec='k',lw=.7)); ax.text(x0+w/2,y0+h/2,t,ha='center',va='center',fontsize=6.5)
def arr(a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=7,lw=.7))
box(.1,3.9,1.7,.9,'Cover x\n(16-bit PCM)'); box(2.3,3.9,1.9,.9,'Frame (N=1024)\n+ 4-level DWT db4'); box(4.7,3.9,2.0,.9,'c = [cD4 | cD3]\n(192 coefficients)',c='#fdf2d8')
box(4.7,2.3,2.0,.9,'cA4 features\n(unmodified band)',c='#dff3e3'); box(7.2,2.3,2.0,.9,'Guard MLP\n$\\log_2\\Delta_f$ (rounded)',c='#f8dcdc'); box(7.2,3.9,2.1,.9,'Keyed spread-transform\nQIM (m=4 bits/frame)',c='#fdf2d8')
box(9.8,3.9,1.8,.9,'Inverse DWT\n+ int16 rounding'); box(12.0,3.9,1.8,.9,'Stego y'); box(.1,.6,3.1,1.1,'Offline training (train clips only):\ntargets = min(robust, detector cap,\nperceptual cap)',c='#eeeeee'); box(3.7,.6,2.5,1.1,'Frame detector D\n(cross-fitted, hard negatives)',c='#f8dcdc'); box(6.7,.6,2.5,1.1,'Channel model: MP3-64,\n8 kHz resample, AWGN 25 dB',c='#f8dcdc')
for a,b in [((1.8,4.35),(2.3,4.35)),((4.2,4.35),(4.7,4.35)),((6.7,4.35),(7.2,4.35)),((9.3,4.35),(9.8,4.35)),((11.6,4.35),(12.0,4.35)),((5.7,3.9),(5.7,3.2)),((6.7,2.75),(7.2,2.75)),((8.2,3.2),(8.2,3.9)),((3.2,1.15),(3.7,1.15)),((6.2,1.15),(6.7,1.15)),((8.0,1.7),(8.2,2.3))]: arr(a,b)
ax.text(12.9,2.7,'Receiver: y → DWT → recompute $\\Delta_f$ from cA4 →\nSTDM decode with shared key',ha='center',fontsize=6.5,bbox=dict(fc='#e8eef9',ec='k',lw=.6))
plt.savefig('figs/fig_block.png'); plt.close(); json.dump(ex,open('extras.json','w')); print(ex)
print(FS_.groupby('method')[['p10','minf']].agg(['mean','std']).round(2))
