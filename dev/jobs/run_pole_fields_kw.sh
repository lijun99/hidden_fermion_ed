#!/usr/bin/env bash
# Detached driver: jobs_pole_fields_kw.txt (dev/pole_fields.py --kw --krylov 6), one job at a time on GPU 0 (~250 GB host RAM).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pole_fields_kw.done
mkdir -p $HF_DATA/pole_fields_kw
[ -e results/pole_fields_kw ] || ln -s $HF_DATA/pole_fields_kw results/pole_fields_kw
export ED2D_GPU_DIR=$HF_RUN/gpu_tonumpy OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 --jobs jobs/jobs_pole_fields_kw.txt --python $PY --script $HF_RUN/dev/pole_fields.py
date > $HF_RUN/run_pole_fields_kw.done
