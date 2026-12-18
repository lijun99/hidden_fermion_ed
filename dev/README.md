# dev/ — scripts behind the appendices

Scripts and job lists beyond the paper's main pipeline, all used in the manuscript: field closure and pole content (`closure_fields.py`, `pole_fields*.py`,
`pole_content.py`, `split_content_gc.py`), dark fermions (`dark_fermion_content.py`), spread poles and multi-pair "else"
content (`spread_poles.py`, `else_pairs.py`, `fields_sym.py` on `ed2d_sym`), spin/charge channels (`chi_channels.py`),
d-wave content, the static levels of the chain (`krylov/`), the level repulsion of the pseudogap pole and the t' test
(`pgpole/`), robustness and review checks. Exploratory and notes-only scripts (FTLM, pair fluctuations, T1/T2
tests, early projection and twist studies, phase string, lattice phenomenology, the Kondo comparison, the extended Hubbard
model and the density-assisted (downfolded) models) are on the `develop`
branch. Kept outside `hidden_fermion/` until 2026-12-08; the old path
`hidden_fermion/dev` is a symlink to this folder.

- Run from the project root (`hidden_fermion/`) or the repository root, e.g. `python dev/pole_content.py`; inputs are read
  from `results/` (the repository's `results` links to `../results`).
- Released modules (`ed2d`, `analyze_compress_nb`, `analyze_sigpole`, ...) are imported from `python/`: each script finds
  the checkout from its real path (`REPO`), with `dev/` inside it or, in the remote run folders
  (`$HF_RUN/{dev,hidden-fermion-ed}`), beside it.
- `jobs/jobs_tw4x4_dop_hB.txt`, `jobs_tw4x4_dop_rest.txt` are per-machine splits of the released `jobs_tw4x4_dop.txt`.
- `gpurun`: GPU wrapper for `ed2d.py`, runs from the repository root (run outside the sandbox).
- Detached drivers (`jobs/run_*.sh`) and per-machine job splits record how the runs were made. They expect
  `HF_RUN` (run folder holding `dev/` and `hidden-fermion-ed/` side by side), optionally `HF_DATA` (large outputs, default
  `$HF_RUN/data`; `results/<dir>` links there) and `PY` (Python with the CUDA modules). Suffixes `_hA`, `_hB`, `_hC` name
  the machine a split ran on: host A and host B have 32 GB and 16 GB V100s, host C 96 GB GPUs (float64 there only where
  memory requires it).
- `spinfermion/`: spin-fluctuation forms of the self-energy against the exact chain (paper appendix "Spin-fluctuation forms of
  the self-energy", composite closure). CPU only;
  outputs and caches in `results/spinfermion/` (`sf_util.py` sets the paths).
  - `phenom_sigma_qt.py`: per k of the twisted 4x4 spin-spectrum runs (`jobs/jobs_spinq_tw4x4.txt`), the exact chain
    statics (a_0, V^2, a_1, b_1^2), the poles of Sigma_q~ and the unit-weight one-loop bubbles (exact A_c x exact S, N(q, w),
    constant and doorway vertex) -> `phenom_cache.pkl`.
  - `ladder_proj.py` (`STATICS=results/statics_fields`): Mori projection of the electron onto {c, d, electron x boson
    composites} with the exact S and M1 of `fields_sym.py statics` (`jobs/jobs_statics_hA.txt`, driver
    `run_statics_hA.sh`, `ed2d_batch.py --mode statics`), against the electron chain cut at the same rank.
  - `composite_su2.py` (`STATICS=...`): the same projection on the SU(2) charge and spin-doublet composites at all offsets
    (rank 32) and its sub-bases; share of q~'s coupling by channel and shell. `appg_metric.py`: their G_c errors in the
    appendix's measure (one norm per cluster over all k and 80 log-spaced Matsubara points 0.05-20t), with the electron
    chain at equal rank, the sum-rule bubble on c and in Sigma_q~ (from `phenom_cache.pkl`) and the static q~.
  - `decouple_check.py --nup 4 --ndn 4`: 10-site tilted cluster (CPU ED), exact composite statics against two-site
    cumulant and Hubbard-I factorizations; `hole_spin_corr.py 4 4`: <S.S> across a hole against the bulk.
    `composite_q.py`, `composite_levels.py`: helpers (composite levels per q, projection utilities).
  - `level_bubble.py`: the bubble as the terminator at level n = 1-4 of the electron chain (in Sigma_q~, Sigma_xi2, ...)
    with the exact a_n, b_n above it, against the static cut, a k-averaged bubble and Lorentzians (bubble moments or the
    exact next-level a, b; Gaussian, semicircle), in the appendix measure -> `level_bubble.txt` (needs `composite_su2.pkl`, `phenom_cache.pkl`).
    `realaxis_terminators.py`: the same terminators on the real axis (A_c at eta = 0.1t), in lambda_c(0.3t) and in the
    near-mu pole of Sigma_c -> `realaxis_terminators.txt`.
- `nb_from_closure.py`: Table III "+neighbors" at x=3/8 from the 4x4 closure_fields runs (near lam_n/lam_c, w0=0.3, {c,d} vs {c,d,x_o,x_s,s_f}); output results/nb_from_closure.txt.
