#!/usr/bin/env bash
# Detached driver: jobs_closure_hA2.txt (dev/closure_fields.py) on GPUs 0.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_closure_hA2.done
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 --jobs jobs/jobs_closure_hA2.txt --python $PY --script $HF_RUN/dev/closure_fields.py
date > $HF_RUN/run_closure_hA2.done
