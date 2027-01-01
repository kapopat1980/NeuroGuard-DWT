import pandas as pd, numpy as np, json, os
A=['none','awgn30','awgn20','rs8k','lp4k','lp2k','mp3_128','mp3_64','gain0.8']
R=pd.read_csv('results_operating_points.csv'); g=R.groupby('method',sort=False); out=['# Results summary (auto-generated)\n']
out.append('## Operating points\n'+json.dumps(json.load(open('operating_points.json')))+'\n')
out.append('## Imperceptibility (mean±std)\n'); t=pd.DataFrame({m:{k:f"{d[k].mean():.2f}±{d[k].std():.2f}" for k in ('snr','psnr','pesq')} for m,d in g}).T; out.append(t.to_markdown()+'\n')
sp=R[R.type=='sp'].groupby('method',sort=False).pesq.mean().round(2); out.append('PESQ speech-only:\n'+sp.to_markdown()+'\n')
out.append('## Mean BER per attack\n'); out.append(g[['ber_'+a for a in A]].mean().round(3).to_markdown()+'\n')
out.append('## Steganalysis (feature-based)\n'); S=pd.read_csv('results_steganalysis.csv'); out.append(S.round(3).to_markdown(index=False)+'\n')
if os.path.exists('results_deep_steganalysis.csv'): out.append('## Deep CNN steganalysis\n'+pd.read_csv('results_deep_steganalysis.csv').round(3).to_markdown(index=False)+'\n')
out.append('## Capacity\n'+pd.read_csv('results_capacity.csv').groupby('m').mean(numeric_only=True).round(3).to_markdown()+'\n')
out.append('## Paired tests\n'+pd.read_csv('results_stats.csv').round(4).to_markdown(index=False)+'\n')

def sec(title,fn):
    if os.path.exists(fn): return f'## {title}\n'
    return None
if os.path.exists('results_oracle.csv'):
    o=pd.read_csv('results_oracle.csv'); t=o.groupby(['method','param','attack']).agg(snr=('snr','mean'),ber=('ber','mean')).reset_index()
    p=t.pivot_table(index=['method','param'],columns='attack',values='ber').round(3); p['snr']=t.groupby(['method','param']).snr.mean().round(1)
    out.append('## Oracle-step upper bound (receiver knows the sender steps)\n'+p.to_markdown()+'\n')
if os.path.exists('results_oracle_gate.csv'):
    g=pd.read_csv('results_oracle_gate.csv'); out.append('## Oracle silence gating of fixed-step STDM (T = RMS gate)\n'+g.groupby(['D0','T'])[['snr','pesq','stoi','p10','minf','embedded_frac','ber_none','ber_awgn20','ber_mp3_64']].mean().round(3).to_markdown()+'\n')
if os.path.exists('results_gstdm.csv'):
    g=pd.read_csv('results_gstdm.csv'); cols=['snr','pesq','stoi','p10','minf','embedded_frac','covered_frac']+[c for c in g.columns if c.startswith('ber_')]
    out.append('## G-STDM (practical gated STDM)\n'+g.groupby(['D0','T'])[cols].mean().round(3).to_markdown()+'\n')
    out.append('G-STDM per dataset (type) at D0=3000, T=150 and T=500\n'+g[(g.D0==3000)&(g['T']>0)].groupby(['T','type'])[cols].mean().round(3).to_markdown()+'\n')
if os.path.exists('results_quality_sweep.csv'):
    q=pd.read_csv('results_quality_sweep.csv'); out.append('## PESQ/STOI along the sweeps (speech clips)\n'+q.groupby(['method','param'])[['snr','pesq','stoi','ber_none','ber_awgn20','ber_mp3_64']].mean().round(3).to_markdown()+'\n')
if os.path.exists('results_keys_ci.csv'):
    out.append('## Repeats over 3 keys, bootstrap 95% CI over clips\n'+pd.read_csv('results_keys_ci.csv').round(3).to_markdown(index=False)+'\n')
if os.path.exists('results_extra_codecs.csv'):
    e=pd.read_csv('results_extra_codecs.csv'); out.append('## AAC and Opus\n'+e.groupby('method',sort=False)[[c for c in e.columns if c.startswith('ber_')]].mean().round(3).to_markdown()+'\n')
if os.path.exists('results_capacity_fixed.csv'):
    out.append('## Capacity of fixed-step STDM\n'+pd.read_csv('results_capacity_fixed.csv').groupby('m').mean(numeric_only=True).round(3).to_markdown()+'\n')

if os.path.exists('results_gec.csv'):
    g=pd.read_csv('results_gec.csv'); cols=['snr','pesq','stoi','p10','minf','embedded_frac','covered_frac','known_before','known_after']+[c for c in g.columns if c.startswith('ber_')]
    out.append('## GE-STDM (G-STDM with erasure code)\n'+g.groupby(['D0','T'])[cols].mean().round(3).to_markdown()+'\n')
if os.path.exists('results_opus_guard.csv'):
    o=pd.read_csv('results_opus_guard.csv'); out.append('## Codec-trained guard (v3) vs fixed STDM and v1\n'+o.groupby(['method','param'])[['snr']+[c for c in o.columns if c.startswith('ber_')]].mean().round(3).to_markdown()+'\n')
for f in ('data_manifest_eval.csv',):
    if os.path.exists(f): out.append(f'## Data\n{len(pd.read_csv(f))} eval clips; manifest in {f}\n')
open('results_summary.md','w').write('\n'.join(out)); print('written results_summary.md')
