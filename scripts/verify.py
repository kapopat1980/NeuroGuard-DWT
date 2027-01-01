"""Compare a freshly produced results_operating_points.csv with a reference copy (default: results/results_operating_points.csv)."""
import sys, pandas as pd, numpy as np
new=sys.argv[1] if len(sys.argv)>1 else 'results_operating_points.csv'; ref=sys.argv[2] if len(sys.argv)>2 else '../results/results_operating_points.csv'
a=pd.read_csv(ref); b=pd.read_csv(new); cols=['snr','pesq','ber_none','ber_awgn20','ber_mp3_64']; tol=dict(snr=0.2,pesq=0.05,ber_none=0.01,ber_awgn20=0.01,ber_mp3_64=0.01)
ma=a.groupby('method',sort=False)[cols].mean(); mb=b.groupby('method',sort=False)[cols].mean(); ok=True
for m in ma.index.intersection(mb.index):
    for c in cols:
        if abs(ma.loc[m,c]-mb.loc[m,c])>tol[c]: ok=False; print('DIFF',m,c,round(ma.loc[m,c],3),round(mb.loc[m,c],3))
print('REPRODUCED within tolerance' if ok else 'DIFFERENCES FOUND (check dataset copies, library versions, seeds)')
