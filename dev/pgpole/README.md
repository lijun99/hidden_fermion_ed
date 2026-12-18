# dev/pgpole — the doped pseudogap pole as a two-level repulsion

Analysis behind the paper's Eqs. (lr), (yrz), Fig. 7 (`fig_level`), the Appendix B numbers on the poles above and below mu,
and the t' test at x = 1/4 (Sec. III C and Appendix A). The Kondo comparison (`siam_kondo.py`), dropped from the paper, is on the `develop` branch. Reads existing ED outputs only
(ed2d_scan, ed2d18, ed2d_tw4x4, ed2d_twpole; ed2d_tpx14 for the t' test) through `analyze_cf.lanczos_measure`, `analyze_compress_nb.{merge_spin0, poles}`
and `analyze_sigpole.sigma_poles`. `pg_util.py` finds the checkout and sets `RES = results/`, `OUT = results/pgpole/`.
The analysis is CPU only (set OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1); `twist20_sym.py` needs the GPU.

| script | what |
|---|---|
| hubbard_levels.py [--out FILE] | every strong low-energy pole of Sigma_c (f1 >= 0.5, \|s1\| <= 0.6t) read as a three-level problem: eps_q~, the pole phi of Sigma_q~ with the largest share of the pole beyond q~ (eps_phi, g^2), static rest B, Delta; 2x2 prediction (s_LR, w_LR); share in phi, N_comp |
| classA.py | runs hubbard_levels over all doped runs (Pool(8)); level-repulsion class (0 < s1 < eps_phi, Delta > 0), antinodal subset, U tracking -> classA.txt, rows_all.json |
| fig_level.py | paper Fig. 7 (level scheme at the antinode; s_LR vs s1; position vs q~ weight for the 164 poles) -> fig_level.pdf/png |
| below_mu.py [--nproc 8] [--out FILE] | the 198 strong Sigma_c poles below mu vs the 164 above (Appendix B): G_c poles bracketing each zero, phi by share and the 2x2 block (B at mu and at s1, plus the old same-side partner), c-q~-phi block -> below_mu_out.txt/.json |
| twist20_sym.py run ... | inputs of the t' test (GPU, ed2d_sym): per twist, G_c at every k and the transverse spin spectrum S^+(p) at every p; driver `dev/jobs/run_tpx14.sh` (twisted 4x4, U = 8, x = 1/4, t' = -0.2/-0.3/-0.4, nine twists) -> results/ed2d_tpx14 |
| phi_scale.py, phi_twist.py | helpers: free-band mu (`phi_scale.mu0`); per twist and k the phi of Sigma_q~, its binding to the factorized threshold and the threshold momentum (`phi_twist`) |
| unbind.py [--nproc 6] [--report] | strong-phi classification and binding shared with the t' test (`STRONG`, `clean`, `qdist`); run alone it bins all clean t' = -0.3 runs against the van Hove doping (not in the paper) |
| tpx14.py [--nproc 6] [--report] | t' test at x = 1/4: strong phi (g^2 >= 0.7t^2), binding and spin partner per t', distinct points -> tpx14.txt, tpx14_rows.json, fig_tpx14.pdf/png |

Order: `classA.py` (writes `rows_all.json`), then `fig_level.py` and `below_mu.py`; for the t' test, the runs of
`run_tpx14.sh`, then `tpx14.py`.
