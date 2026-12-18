#!/usr/bin/env bash
# Detached driver: waits for run.done of the U = 12, 16 batch, then jobs_spinq_tw4x4_U8b.txt on host A GPUs 0-7 (2026-12-10).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
until [ -f $HF_RUN/run.done ]; do sleep 60; done
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_U8b.done
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 2 3 4 5 6 7 --jobs jobs/jobs_spinq_tw4x4_U8b.txt --python $PY
date > $HF_RUN/run_U8b.done
