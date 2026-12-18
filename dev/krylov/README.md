# dev/krylov — structure of the electron Krylov chain beyond q~

Static levels a_1, a_2 and the coupling b_1^2 of the chain (paper App. D, "Hybridization and static level"). The rest of the
Krylov-closure study (tails, self-similarity, chain parity, Sigma_q~ locality, size test) is on the `develop` branch. Reads existing ED outputs only (ed2d_allk, ed2d18,
ed2d_scan, ed2d_tw4x4, ed2d_twpole, ed2d_sym, ed2d) through `analyze_cf.lanczos_measure` and
`analyze_compress_nb.{merge_spin0, poles}`. `kr_util.py` finds the checkout and sets `RES = results/`, `OUT = results/krylov/`.
Run from anywhere, e.g. `python dev/krylov/make_fig_a2b1.py` (CPU; set
OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1). Poles are stored relative to mu, so a_n are measured from mu.

| script | notes plan section | what |
|---|---|---|
| a2_disp.py FILES | 3.1 | per-k eps_k, a_0..a_2, b_0^2..b_2^2; bond fits |
| a2_summary.py FILES | 3.1 | slopes of a_1, a_2 vs eps_k, b_1^2 vs eps_k^2 |
| make_fig_a2b1.py | 3.1 | figure a_2(k), b_1^2(k) vs eps_k (U = 8) -> results/krylov/fig_a2b1.* |
