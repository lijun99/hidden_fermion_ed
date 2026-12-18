# hidden-fermion-ed

Code for the paper

> L. Zhu, *Microscopic identity of the hidden fermions behind the Mott gap and the pseudogap of the Hubbard model* (in preparation).

The code computes single-particle spectra of the two-dimensional Hubbard model (with t′) by
GPU Lanczos exact diagonalization. The fields are the electron c, the composite q = c(2n<sub>σ̄</sub> − 1), and the
on-site pair e = c(1 − n<sub>σ̄</sub>), d = c n<sub>σ̄</sub>. Analysis scripts then give:
- the Mori projection onto span{e, d} = span{c, q};
- the continued-fraction (Krylov) ladder of the electron self-energy;
- the single-pole test of the self-energy;
- the Brillouin-zone maps;
- the comparison of spin-fluctuation (bubble) forms of the self-energy with the chain.

The raw spectra (`.npz`, about 60 MB) are not stored in this repository. They can be regenerated from the job lists in `jobs/`.

## Requirements

- An NVIDIA GPU, with the CUDA toolkit (`nvcc`) to build the extensions (`ed2d_gpu`, full basis; `ed2d_sym`, momentum sectors). The 16-site clusters need a 32 GB GPU. The 18-site
  clusters (Hilbert-space dimension up to 2 × 10⁹, real arithmetic) need about 96 GB of GPU memory.
- Python ≥ 3.9 with `numpy`, `scipy`, `matplotlib` and `pybind11`; see `requirements.txt`.

## Layout

| Folder | Content |
|---|---|
| `cuda_ed/` | CUDA Lanczos kernels (`ed2d_gpu.cu`, full basis; `ed2d_sym.cu`, momentum sectors) and their build script |
| `python/` | exact diagonalization drivers (`ed2d.py`; `ed2d_sym.py` in momentum sectors for the 18-site and larger clusters), batch runner and analysis scripts |
| `jobs/` | job lists that generate every spectrum used in the paper |
| `dev/` | the scripts behind several appendices: field closure and pole content, dark fermions, multi-pair ("else") content, spin/charge channels, static chain levels (`krylov/`), level repulsion and the t′ test (`pgpole/`), robustness and review checks, spin-fluctuation forms (`spinfermion/`) (see `dev/README.md`) |

The `main` branch holds the code behind the paper; exploratory scripts are on the `develop` branch.

Run every command from the repository root. Spectra are written to `results/` and figures to `figures/`.

## Build and check

```bash
cuda_ed/build.sh 70                   # argument: GPU compute capability (sm_XX), e.g. 70 (V100), 80 (A100), 89 (Ada)
python python/ed2d.py test            # GPU vs. independent CPU (scipy) reference on small clusters
python python/ed2d.py test_fields     # composite and neighbor-dressed fields
python python/ed2d.py test_spin_tp    # N_up != N_dn and t'
```

`ED2D_GPU_DIR` can point to a folder with a prebuilt `ed2d_gpu` module (default: `cuda_ed/`).

## Generating the spectra

Each line of a job list holds the arguments of one `ed2d.py run` call. `ed2d_batch.py` runs a list with one job per GPU at
a time:

```bash
python python/ed2d_batch.py --gpus 0 1 2 3 --jobs jobs/jobs_scan.txt
```

Output goes to `results/<folder>/` (the `--out` argument). Logs go to `results/logs/<job list>/`.

| Job list | Output folder | Content |
|---|---|---|
| `jobs_scan.txt` | `results/ed2d_scan` | doping / U / t′ scan, 4×4 and sheared 16-site clusters, every k |
| `jobs_18.txt`, `jobs_18tp.txt`, `jobs_18bc.txt` | `results/ed2d18` | 18-site cluster, x = 0 and 1/9, t′ = 0 and −0.3 |
| `jobs_nbscan.txt` | `results/ed2d_nbscan` | neighbor-dressed fields (x_o, x_s, s_f); one-hole runs |
| `jobs_compress_sf.txt` | `results/ed2d_sf` | spin-flip field, 4×4 and sheared 16 |
| `jobs_twpole.txt` | `results/ed2d_twpole` | sheared 16, x = 1/8, 3×3 twist grid, electron only |
| `jobs_tw4x4.txt` | `results/ed2d_tw4x4` | twisted 4×4, x = 1/8, t′ = 0 and −0.3, electron only |
| `jobs_tw4x4q.txt` | `results/ed2d_tw4x4q` | twisted 4×4, t′ = −0.3, electron and q (Z_q / Z_c map) |
| `jobs_tw4x4_dop.txt` | `results/ed2d_tw4x4` | twisted 4×4: t′ = −0.3 at x = 1/16, 1/4, 3/8; t′ = 0 at x = 1/8 (generic twists) |
| `jobs_tw4x4_dop316.txt` | `results/ed2d_tw4x4` | twisted 4×4: t′ = −0.3 at x = 3/16 (three holes) |
| `jobs_allk.txt` | `results/ed2d_allk` | removal and addition at every point-group star, periodic 4×4 |
| `jobs_twist_grid_U8.txt` (+ `_rerun`) | `results/ed2d` | twisted 4×4 grid (`twists_4x4_wedge.txt`) for the Fermi-level composition |
| `jobs_18x13.txt`, `jobs_18x29.txt` | `results/ed2d18` | 18-site cluster, x = 1/3 and 2/9 (closed shells at U = 0), every k |
| `jobs_corr.txt` | `results/ed2d_corr` | equal-time correlations for the fit of ε<sub>q̃</sub>(k) to the bond correlations |
| `jobs_spq.txt`, `jobs_spq_44tp.txt`, `jobs_spq_hB.txt` | `results/ed2d_spq` | electron spectra at every k with S(q, ω) and N(q, ω): spin-fluctuation (bubble) test |
| `jobs_pfieldQ.txt`, `jobs_pfieldQ_hA.txt`, `jobs_pfieldQ_hB.txt`, `jobs_psh16.txt` | `results/ed2d_pQ`, `ed2d_pQ2`, `ed2d_nearQ` | (π, π) and near-Q spin/charge composites (pole content of the antinodal pole) |
| `jobs_closure_h*.txt`, `jobs_pole_fields_kw4.txt` | `results/closure_fields`, `results/pole_fields_kw` | two-site field closure and pole content (`dev/closure_fields.py`, `dev/pole_fields.py`) |
| `dev/jobs/run_tpx14.sh` (driver of `dev/pgpole/twist20_sym.py`) | `results/ed2d_tpx14` | t′ test: twisted 4×4, U = 8, x = 1/4, t′ = −0.2, −0.3, −0.4, nine twists; G<sub>c</sub> at every k and S<sup>+</sup>(p) |

Runs with N<sub>↑</sub> ≠ N<sub>↓</sub> (`--spin0`) come in pairs, (N<sub>↑</sub>, N<sub>↓</sub>) and (N<sub>↓</sub>, N<sub>↑</sub>). The analysis merges
them (`analyze_compress_nb.merge_spin0`).

## Analysis (CPU)

The scripts are in `python/`; run them as `python python/<script> ...` from the repository root after the spectra exist
(`mkdir -p figures` first for the figure scripts).

| Script | Paper item |
|---|---|
| `analyze_closure.py` (`--basis e,d` or `e,d,xo,xs,sf`) | {e,d} projection and neighbor fields: residual slope λ<sub>n</sub>/λ<sub>c</sub> |
| `analyze_cf.py` | Krylov (continued-fraction) ladder table |
| `analyze_sigpole.py` | single-pole test of Σ<sub>c</sub> (all clusters) |
| `analyze_twpole.py --cluster 4x4 --tps -0.3 --no-title --panels lam f1 --fig figures/fig_pole4x4` | doped antinodal pole, twisted 4×4 figure (paper Fig. 4: λ_c and f_1 maps; `--cluster sh16` for the sheared cluster) |
| `analyze_rhoF.py` | Fermi-level amplitude ratio ρ<sub>F</sub> |
| `analyze_nodal.py` | node-to-antinode contrast of A<sub>c</sub>(k, 0) (pseudogap diagnostic) |
| `analyze_doping4x4.py` | doping and t′ dependence of the antinodal pole and contrast, twisted 4×4 |
| `check_composition.py` | numerical check of the composition identity ρ = Σ/(U − Σ) at every converged pole |
| `make_fig_epsq.py` | static level ε<sub>q̃</sub>(k) = a<sub>1</sub>(k) against ε<sub>k</sub> (paper Fig. 1) |
| `make_figs.py` | self-energy spectra and closure-versus-doping figures (paper Figs. 2 and 3; also a ρ<sub>F</sub> figure, not used in the paper) |
| `make_fig_sigq.py` | Σ<sub>q̃</sub> and Σ<sub>c</sub> on the Fermi surface, `figures/fig_sigq_curves_c` (paper Fig. 9, Appendix H) |
| `make_fig_dopk.py` | doping evolution of the antinodal pseudogap, twisted 4×4 (paper Fig. 5) |
| `make_fig_content.py` | operator content of the Mott and pseudogap poles (paper Fig. 6, Table tab:content values) |
| `dev/pgpole/fig_level.py` (run from `dev/pgpole/`; reads `results/pgpole/rows_all.json` from `dev/pgpole/classA.py`) | level repulsion between q̃ and φ: level scheme, three-level position and weight for the 164 poles above μ, with φ the pole of Σ<sub>q̃</sub> that holds the largest share of the Σ<sub>c</sub> pole (paper Fig. 7; `classA.txt` holds the Appendix B numbers for these poles; writes `results/pgpole/fig_level`) |
| `dev/pgpole/below_mu.py` (run from `dev/pgpole/`) | the 198 strong Σ<sub>c</sub> poles below μ against the 164 above: G<sub>c</sub> poles around each zero, partner φ by share and the 2×2 block, c–q̃–φ block; the Appendix B sample (362 of 378) and medians over distinct poles (numbers in Sec. III E and Appendix B; writes `results/pgpole/below_mu_out.txt/.json`) |
| `dev/pgpole/tpx14.py` (run from `dev/pgpole/`, after the `run_tpx14.sh` spectra) | t′ test at x = 1/4: fraction of strong partners φ (g² ≥ 0.7t²) and their binding at t′ = −0.2, −0.3, −0.4 (Sec. III C and Appendix A; writes `results/pgpole/tpx14.txt`, `fig_tpx14`) |
| `make_fig_incoh.py` | coherence of the low-energy self-energy across doping (paper Fig. 8, Appendix H) |
| `make_fig_coupling.py` | bare and dressed coupling R, R<sup>*</sup> of the electron to the second link (numbers quoted in the Discussion) |
| `analyze_sf_vs_q.py`, `analyze_sf_variants.py` | spin-fluctuation (bubble) forms against the exact self-energy and the chain (appendix "Spin-fluctuation forms of the self-energy"; its composite-closure paragraph is `dev/spinfermion/`) |
| `make_fig_zq.py` (`--tw4x4 --no-title --out figures/fig_zqzc_4x4` for the twisted 4×4 map) | Z<sub>q</sub> / Z<sub>c</sub> Brillouin-zone maps (not in the paper; the Discussion quotes their numbers) |

Energies are in units of the nearest-neighbor hopping t. Momenta are printed in units of π.

## Model conventions

H = −Σ<sub>⟨ij⟩σ</sub> (c<sup>†</sup><sub>iσ</sub>c<sub>jσ</sub> + h.c.) [t<sub>AA</sub>(1−n<sub>iσ̄</sub>)(1−n<sub>jσ̄</sub>) + t<sub>AB</sub>(n<sub>iσ̄</sub>(1−n<sub>jσ̄</sub>) + n<sub>jσ̄</sub>(1−n<sub>iσ̄</sub>)) + t<sub>BB</sub> n<sub>iσ̄</sub>n<sub>jσ̄</sub>] + U Σ<sub>i</sub> n<sub>i↑</sub>n<sub>i↓</sub>.

- The Hubbard model is t<sub>AA</sub> = t<sub>AB</sub> = t<sub>BB</sub> = 1.
- `--tp` adds next-nearest-neighbor bonds scaled by t′ in all three channels.
- Clusters are tori spanned by `--L1`, `--L2`, with boundary signs `--bc` or a twist `--twist θ1 θ2` (units of π).
- `ed2d.py` also accepts density-assisted hopping (t<sub>AB</sub>, t<sub>BB</sub> ≠ 1); the paper uses the Hubbard model only.
