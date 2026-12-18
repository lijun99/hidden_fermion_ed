#!/usr/bin/env bash
# Detached driver: jobs_chi_channels.txt on host A GPUs 0-7 (Sigma_qt channel decomposition, 2026-12-03).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_chi_channels.done
mkdir -p results/chi_channels
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 2 3 4 5 6 7 --jobs jobs/jobs_chi_channels.txt --python $PY --script $HF_RUN/dev/chi_channels.py
date > $HF_RUN/run_chi_channels.done
