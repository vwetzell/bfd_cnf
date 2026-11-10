#!/bin/zsh
# 2026-10-17: noiseless image-level-sheared renders of the 1M fixed-condition desv galaxies (seed 3), then
# dev/shear_deriv_check.py.  CPU only.  Usage: zsh dev/shear_deriv_check.sh > logs/desv/shear_deriv_check.log 2>&1
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; D=$S/data; T=${T:-desv_fixed_nl}
OBS=(--noise-sigma 2.289 --psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
for arm in "g0 0.0" "g1p02 0.02" "g1m02 -0.02"; do
    set -- ${=arm}; out=targets_bdg2_${1}_1m_$T.fits
    [ -f $D/$out ] || ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.sim --n 1000000 --seed 3 \
        --pop bulgedisc_g2 $OBS --g1 $2 --nproc 24 --out data/${out%.fits}_tmp.fits && mv data/${out%.fits}_tmp.fits data/$out ) \
        2>&1 | grep -v Warning
    [ -f $D/$out ] || { echo "render $1 FAILED $(date)"; exit 1; }
done
echo "RENDERS DONE $(date)"
python -u dev/shear_deriv_check.py $T || { echo "CHECK FAILED $(date)"; exit 1; }
echo "=== SDC DONE $(date)"
