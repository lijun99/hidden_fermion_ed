#!/usr/bin/env bash
# Detached driver: jobs_closure_hC.txt (dev/closure_fields.py) on GPUs 0 1.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_closure_hC.done
mkdir -p $HF_DATA/closure_fields
[ -e results/closure_fields ] || ln -s $HF_DATA/closure_fields results/closure_fields
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 --jobs jobs/jobs_closure_hC.txt --python $PY --script $HF_RUN/dev/closure_fields.py
date > $HF_RUN/run_closure_hC.done
