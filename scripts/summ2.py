import pandas as pd, os
out=['# Part 2 results (auto-generated)\n']
def sec(t,fn,keys,cols):
    if os.path.exists(fn):
        d=pd.read_csv(fn); cols=[c for c in cols if c in d.columns]+[c for c in d.columns if c.startswith('ber_')]
        out.append(f'## {t}\n'+d.groupby(keys)[list(dict.fromkeys(cols))].mean().round(3).to_markdown()+'\n')
sec('GE-STDM (G-STDM + erasure code)','results_gec.csv',['D0','T'],['snr','pesq','stoi','p10','minf','embedded_frac','covered_frac','known_before','known_after'])
sec('G-STDM (no code, new pilots)','results_gstdm.csv',['D0','T'],['snr','pesq','stoi','p10','minf','embedded_frac','covered_frac'])
sec('Codec-trained guard v3 vs fixed STDM and v1','results_opus_guard.csv',['method','param'],['snr'])
open('results_summary_part2.md','w').write('\n'.join(out)); print('written')
