#!/usr/bin/env bash
# Detached driver: jobs_tw4x4_x316_extra.txt on host B GPUs 0 1 2 3 4 5 6 7 (extra twists for the incoherence / prefactor check, 2026-12-03).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_tw4x4_x316_extra.done
mkdir -p results/ed2d_tw4x4
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 2 3 4 5 6 7 --jobs jobs/jobs_tw4x4_x316_extra.txt --python $PY
date > $HF_RUN/run_tw4x4_x316_extra.done
