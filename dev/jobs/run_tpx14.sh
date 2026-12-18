#!/bin/bash
# t' test of how phi leaves (pgpole_notes Sec. unbind): twisted 4x4, U=8, x=1/4 (6,6), t' = -0.2, -0.3, -0.4
# (free-band van Hove doping 0.17, 0.27, 0.42), the nine twists of the x=1/4 U scan. Per twist: G_c at all k + S^+(p) at
# all p (dev/pgpole/twist20_sym.py; t'=-0.3 recomputed with the same code as the reference). Host B V100s, float64.
T=${HF_RUN:?set HF_RUN to the run folder that holds dev/ and hidden-fermion-ed/}; L=${HF_LOGS:-$T/logs}
PY=${PY:-python}; OUT=${HF_OUT:?set HF_OUT to the output folder}; SCRIPT=${SCRIPT:-dev/pgpole/twist20_sym.py}
export ED2D_GPU_DIR=$T/hidden-fermion-ed/cuda_ed OMP_NUM_THREADS=4 MPLCONFIGDIR=$L/mpl
mkdir -p $OUT $L; cd $T; rm -f $L/tpx14.done
TW=("0.2 0.4" "0.3333 0.3333" "0.3333 1" "0.35 0.85" "0.375 0.125" "0.6 0.1" "0.775 0.415" "0.875 0.125" "1 1")
JOBS=()
for tp in -0.2 -0.4 -0.3; do for tw in "${TW[@]}"; do JOBS+=("$tp|$tw"); done; done
for g in 0 1 2 3 4 5 6 7; do
  (
    for ((i = g; i < ${#JOBS[@]}; i += 8)); do
      tp=${JOBS[$i]%%|*}; tw=${JOBS[$i]#*|}
      CUDA_VISIBLE_DEVICES=$g $PY -u $SCRIPT run --L1 4 0 --L2 0 4 --twist $tw --tp $tp --U 8 --nup 6 --out $OUT \
        >> $L/tpx14_g$g.log 2>&1
      echo "$(date) job $i tp=$tp tw=$tw exit $?" >> $L/tpx14_g$g.log
    done
  ) &
done
wait; date > $L/tpx14.done
