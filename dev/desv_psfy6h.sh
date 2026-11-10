#!/bin/zsh
# 2026-10-21: dev/desv_psfy6.sh's targets (real Y6 single-exposure PSF e median / robust sd, seed 3) measured with
# bfd's old Harris window, paired row for row with desv_fixedh -- the PSF-leakage (alpha) test of the Harris flows.
# Usage: zsh dev/desv_psfy6h.sh > logs/desv/psfy6h_render.log 2>&1
cd "$(dirname "$0")/.."
export BFD_WEIGHT=harris BFD_POINT_SOURCE=3.976158
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; SM=1.5; T=psfy6h
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2h.fits; C=$D/copies_${POP}_bdg2h_des15c.fits
OBS=(--noise-sigma 2.289 --psf-e1 -0.0059 --psf-e2 -0.0094 --psf-sigma 0.40 --obs-sd 0.0427 0.0459 0.020 0.28)
for arm in "g0 0.0" "g1p02 0.02" "g1m02 -0.02"; do
    set -- ${=arm}; out=targets_bdg2_${1}_1m_desv_$T.fits
    [ -f $D/$out ] || ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.sim --n 1000000 --seed 3 \
        --pop $POP $OBS --add-noise --g1 $2 --nproc 24 --out data/${out%.fits}_tmp.fits && mv data/${out%.fits}_tmp.fits data/$out ) \
        2>&1 | grep -v Warning
    [ -f $D/$out ] || { echo "render $1 FAILED $(date)"; exit 1; }
done
python dev/desv_check.py $D/targets_bdg2_g0_1m_desv_$T.fits $C $M $SM > $L/preflight_$T.log 2>&1
cat $L/preflight_$T.log; grep -q PASS $L/preflight_$T.log || { echo "pre-flight FAILED $(date)"; exit 1; }
echo "RENDERS DONE $(date)"
