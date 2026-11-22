from c4 import *
R=pd.read_csv('results_operating_points.csv')
a=R[R.method=='NG-DWT (proposed)'].set_index('clip'); f=R[R.method=='DWT-STDM (fixed)'].set_index('clip')
rows=[[c,{'sp':'speech','mu':'music','am':'ambient'}[c[:2]],f"{a.loc[c,'snr']:.1f}",f"{f.loc[c,'snr']:.1f}",f"{a.loc[c,'pesq']:.2f}",f"{f.loc[c,'pesq']:.2f}",f"{a.loc[c,'ber_mp3_64']:.3f}",f"{f.loc[c,'ber_mp3_64']:.3f}",f"{a.loc[c,'ber_awgn20']:.3f}",f"{f.loc[c,'ber_awgn20']:.3f}"] for c in a.index]
app=[('h1','Appendix A: Per-clip results'),
('p',"Table {T:perclip} lists the per-clip values behind the means reported in Section 6 for the proposed method (NG) and the fixed-step STDM baseline (FX) at their selected operating points. The clip names encode the family (sp = speech-like, mu = music-like, am = ambient) and the generator seed offset."),
('table','perclip',"Per-clip SNR (dB), PESQ-WB and BER for NG-DWT (NG) and fixed-step STDM (FX).",['Clip','Family','SNR NG','SNR FX','PESQ NG','PESQ FX','BER MP3-64 NG','BER MP3-64 FX','BER AWGN20 NG','BER AWGN20 FX'],rows,[800,900,800,800,800,800,1100,1100,1100,1100],True),
('h1','Appendix B: Feature sets'),
('p',"The three feature sets used in the study are summarised in Table {T:feat}. All features are computed with NumPy, SciPy and PyWavelets; the code listing in the archive gives the exact definitions."),
('table','feat',"Feature sets.",['Set','Used by','Features'],[
 ['Guard features φ_f (6)','Guard MLP; computed from cA4 of the cover (sender) or received signal (receiver)','log10(‖cA4‖²+100) of the previous, current and next frame; spectral flatness of |FFT(cA4)|; log10 energy of the first difference minus current log energy; current minus previous log energy'],
 ['Frame-detector features (13)','Gradient-boosting detector D inside guard training and the white-box test','log energy of cD4, cD3, cD2 and cA4; log-energy ratios cD3/cD2 and cD4/cA4; kurtosis of cD3 and cD4; skewness of cD3; lag-1 autocorrelation of cD3 and cD4; spectral flatness of cD3 and cD4'],
 ['Segment features (43)','Independent steganalysers (random forest, logistic regression) on 0.5 s segments','For six wavelet detail levels (db4): log energy, kurtosis, skewness and difference ratio (24); 16 Welch band energies (16); kurtosis and log variance of the second difference (2); LSB-plane bias (1)']],[1700,2600,5900],True),
('h1','Appendix C: Archive contents'),
('table','files',"Files delivered with the paper.",['File','Purpose'],[
 ['lib.py','Synthetic cover generators, DWT/STDM routines, baselines, guard and attacks'],
 ['guard.py, guard.pkl','Guard and detector training (two rounds) and the trained models'],
 ['run.py, results_sweep.csv','Strength sweeps of all methods over nine attacks (per clip)'],
 ['run2.py','Operating-point selection, PESQ, steganalysis, capacity sweep, Wilcoxon tests'],
 ['diag.py, results_diag_frames.csv','Frame-level step-mismatch diagnostics'],
 ['figs.py, figs/','Figure generation and the figures'],
 ['results_*.csv, sweep_summary.csv, operating_points.json','All reported numbers'],
 ['c1.py–c5.py, dump.py, build.js','Manuscript text, tables and document builder']],[3200,7000],True)]
for b in app: B.append(b)
print('words',sum(len(b[1].split()) for b in B if b[0] in('p','h2','h1')))
ad=[('h1','Appendix D: Derivations'),
('p',"This appendix derives the two relations used in Section 3.5 under the stated simplifying assumptions."),
('p',"Distortion. Let u_1..u_m be orthonormal vectors in R^n and c the host vector. The embedder replaces each projection p_j = ⟨u_j, c⟩ by a lattice point q_j and sets c' = c + Σ_j (q_j − p_j) u_j. Then c' − c = Σ_j e_j u_j with e_j = q_j − p_j, and by orthonormality ‖c' − c‖² = Σ_j e_j². For a quantiser with step Δ whose input falls uniformly within a cell, each e_j is uniform on [−Δ/2, Δ/2], so E[e_j²] = Δ²/12 and the expected distortion energy per frame is mΔ²/12. For a frame with samples of RMS ρ the signal energy is Nρ², which gives the local SNR 10 log10(12 N ρ² / (m Δ²)) used in the text. The orthonormal DWT preserves energy, so the same expression holds in the coefficient and in the time domain, before the integer rounding of the output samples, which adds an approximately uniform error of variance 1/12 per sample and is negligible for Δ ≥ 2^6 at the signal levels used here."),
('p',"Error probability. Let the channel add noise z with independent zero-mean components of variance σ² to the samples. Because the transform is orthonormal, the noise in the coefficient vector is again white with variance σ², and the noise in the projection is n_j = ⟨u_j, z⟩ with variance ‖u_j‖² σ² = σ². Without noise, p'_j lies exactly on the lattice of the transmitted bit b, and the nearest point of the other lattice is Δ/2 away, so the decision boundary lies at distance Δ/4 on either side. A bit error therefore occurs when |n_j| > Δ/4 (ignoring the periodic repetition of the lattices, whose contribution is of order Q(3Δ/(4σ))), giving P_e = 2 Q(Δ/(4σ)) with Q(x) = ∫_x^∞ (2π)^{-1/2} e^{−t²/2} dt. For Δ/σ = 13.3 (fixed step 4000, σ = 300) this evaluates to 8.7·10⁻⁴; for the guard's mean step of about 1,650 in the quietest frames it evaluates to 0.175, close to the measured 0.177 (Table {T:lvl})."),
('p',"Limits of the model. Real channels are not white: MP3 coding shapes the quantisation noise by the masking threshold, resampling and low-pass filtering remove energy rather than add noise, and the receiver step mismatch discussed in Section 6.4 is a separate failure mode that the model does not cover. The relations are therefore used here only to explain the order of magnitude of the errors under additive noise.")]
for b in ad: B.append(b)
