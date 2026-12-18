#!/usr/bin/env bash
# Detached driver: jobs_18x29.txt (18 sites, x = 2/9) on host C GPUs 0 1, float64 (sm_70 PTX JIT on Blackwell), 2026-12-03.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_18x29.done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 --jobs jobs/jobs_18x29.txt --python $PY
date > $HF_RUN/run_18x29.done
