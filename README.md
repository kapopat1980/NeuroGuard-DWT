# NeuroGuard-DWT

Code, data lists and results for the manuscript **"An Empirical Study of Neural Step-Size Guidance and Silence Gating in Spread-Transform Audio Steganography"** (L. Patil, K. Popat; submitted to Scientific Reports).

A keyed spread-transform QIM embedder works in a wavelet band; a small neural network (the *guard*) predicts per-frame quantisation steps from the unmodified low band, so no side information is sent. The repository contains the guard variants, a silence-gated scheme (G-STDM) and its erasure-coded version (GE-STDM), oracle receivers, PESQ/STOI sweeps, AAC/Opus channels and CNN steganalysis. **Main finding:** a fixed-step STDM baseline is more robust than every learned variant; the guard improves PESQ at equal SNR; silence gating gives the largest perceptual gain at a cost in capacity.

## Data (public, not redistributed)
LibriSpeech dev-clean (https://www.openslr.org/12), GTZAN (genres_original), ESC-50 (https://github.com/karolpiczak/ESC-50). `results/data_manifest_*.csv` list the files used (one 4 s window per file, 16 kHz mono, RMS 3000; from the current loader the manifest also contains a hash of every clip).

## Reproducing the results
1. Main experiments: `kaggle/NeuroGuard_DWT_Kaggle.ipynb` (about 6 to 8 hours; the CPU session limit is 12 hours, so run it as a *Save & Run All* commit, or use `NG_NEVAL=30`).
2. New experiments only (GE-STDM, codec-trained guard, corrected G-STDM): `kaggle/NeuroGuard_DWT_Kaggle_part2.ipynb` (2 to 4 hours, parallel over CPU cores; results zipped after every step).
Both notebooks write the scripts of `scripts/`, record `environment.txt` (package and tool versions), and produce all CSV files. To run locally: `pip install -r requirements.txt`, set `NG_REAL=1`, place the datasets under `/kaggle/input` or `/kaggle/working/data` (or set `NG_INPUT`), and run from `scripts/`.

## Reproducibility measures
- All clips, keys, payloads and attack noise come from fixed seeds. The loader sorts files by name independently of the dataset copy and removes duplicates, so the same dataset content gives the same clips; every clip is hashed in the manifest.
- The CNN steganalyser is trained with fixed seeds and deterministic settings and averages three seeds. Its results varied by up to 0.19 accuracy between two earlier runs on partly different file samples, so the paper draws no conclusion from them.
- `scripts/verify.py` compares a fresh `results_operating_points.csv` with the reference in `results/` within stated tolerances (SNR 0.2 dB, PESQ 0.05, BER 0.01).
- `CHECKSUMS.sha256` lists SHA-256 sums of all result files.
- Quick check of the environment: set `NG_NEVAL=6` and `NG_NTRAIN=6` (about 20 minutes).

## Layout
`scripts/` code; `results/` main-run results, file lists and figures; `results/part2/` results of the new experiments; `paper/` manuscript, supplementary information and the generators of their text and tables; `kaggle/` notebooks.

## Citation and licence
Archive: https://doi.org/10.5281/zenodo.24433447 (GitHub: https://github.com/kapopat1980/NeuroGuard-DWT). MIT licence (see `LICENSE`).
