#!/usr/bin/env bash
# Detached driver: jobs_statics_hA.txt (dev/fields_sym.py statics) on host A GPUs 0-7, six at a time.
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_statics_hA.done
[ -e results/statics_fields ] || ln -s $HF_DATA/statics_fields results/statics_fields
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 0 1 2 3 4 5 --jobs $HF_RUN/dev/jobs/jobs_statics_hA.txt --python $PY \
    --script $HF_RUN/dev/fields_sym.py --mode statics
date > $HF_RUN/run_statics_hA.done
