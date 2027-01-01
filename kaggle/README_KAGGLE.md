# Kaggle run instructions (NeuroGuard-DWT, real audio)

1. Kaggle -> Create -> New Notebook -> File -> Import Notebook -> upload `NeuroGuard_DWT_Kaggle.ipynb`.
2. Right panel -> Session options: Accelerator = GPU (T4 x2 or P100), Internet = On.
3. Right panel -> Add Input: add the GTZAN music dataset: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification . Speech (LibriSpeech dev-clean) and ambient sound (ESC-50) are downloaded by notebook Step 0 from OpenSLR and GitHub (Internet must be On). You may instead add your own speech/ambient Kaggle datasets and skip Step 0.
4. Run All. Step 1 prints how many files were found in each group (speech / music / ambient). Each group must show files; otherwise edit `MANUAL` in the `data.py` cell (instructions are in the notebook).
5. Expected time: about 8 to 9 hours in total (most of it CPU work: sweeps, attacks and the extra experiments of Step 7; the GPU is only used by the CNN steganalyser, about 10 to 20 minutes). If you need to save time, reduce `NG_NEVAL` to 25.
6. Download `ngdwt_results.zip` from the Output tab (right panel -> Output) and upload it to Claude.

Optional knobs (first code cell): `NG_NEVAL` (clips per group for evaluation, default 40), `NG_NTRAIN` (clips per group for guard training, default 30), `NG_EPOCHS` (CNN epochs, default 25). Reduce `NG_NEVAL` to 25 if you want a faster run.

If any step fails: copy the last 20 lines of the error output and send them to Claude.
