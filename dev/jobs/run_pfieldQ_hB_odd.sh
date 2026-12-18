#!/usr/bin/env bash
# Detached driver: jobs_pfieldQ_hB_odd.txt (chi-field coverage / near-Q composites, 2026-12-03).
HF_RUN=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}
HF_DATA=${HF_DATA:-$HF_RUN/data}   # large outputs; results/<dir> links there
cd $HF_RUN/hidden-fermion-ed || exit 1
rm -f $HF_RUN/run_pfieldQ_hB.done
for d in ed2d_pQ2 ed2d_nearQ; do
  mkdir -p $HF_DATA/$d
  [ -e results/$d ] || ln -s $HF_DATA/$d results/$d
done
mkdir -p results/ed2d_nearQ/A results/ed2d_nearQ/C results/ed2d_nearQ/B
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=${PY:-python}
$PY python/ed2d_batch.py --gpus 1 4 5 6 7 --jobs jobs/jobs_pfieldQ_hB_odd.txt --python $PY
date > $HF_RUN/run_pfieldQ_hB.done
