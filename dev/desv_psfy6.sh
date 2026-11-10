#!/bin/zsh
# 2026-10-16 (user): desv 1M targets with the PSF e distribution of real Y6 single exposures -- the
# Piff-model HSM ellipticity of the 87.3M reserve-star exposures (dev/nersc/resstar_psf_spread.py on
# bfd_resstar_piff_with_weights_091026.fits, stargal_weights, g -> distortion e = 2g/(1+|g|^2)):
# median and robust sd (1.4826 MAD) per component.  Everything else as dev/desv.sh, seed 3, so the
# galaxies, pixel noise and the psf_sigma / noise_sigma draws match targets_*_1m_desv row for row
# (sample_obs scales the same z stream) -- paired with the desv run.  CPU renders + pre-flight only.
# Usage: zsh dev/desv_psfy6.sh > logs/desv/psfy6_render.log 2>&1
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; SM=1.5
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2d.fits; C=$D/copies_${POP}_bdg2d_tn15c.fits
E1=${E1:?median e1}; E2=${E2:?median e2}; SD1=${SD1:?robust sd e1}; SD2=${SD2:?robust sd e2}
OBS=(--noise-sigma 2.289 --psf-e1 $E1 --psf-e2 $E2 --psf-sigma 0.40 --obs-sd $SD1 $SD2 0.020 0.28)
T=psfy6
render() {   # out args...: skip if present, write via _tmp so a killed render never looks done
    local out=$1; shift
    [ -f $D/$out ] && return 0
    ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.$* --out data/${out%.fits}_tmp.fits \
        && mv data/${out%.fits}_tmp.fits data/$out ) 2>&1 | grep -v Warning
}
echo "OBS ${OBS[*]} $(date)"
for arm in "g0 0.0" "g1p02 0.02" "g1m02 -0.02"; do
    set -- ${=arm}
    render targets_bdg2_${1}_1m_desv_$T.fits sim --n 1000000 --seed 3 --pop $POP $OBS --add-noise --g1 $2 --nproc 24 \
        || { echo "render $1 FAILED $(date)"; exit 1; }
    if [ $1 = g0 ]; then
        python dev/desv_check.py $D/targets_bdg2_g0_1m_desv_$T.fits $C $M $SM > $L/preflight_$T.log 2>&1
        cat $L/preflight_$T.log; grep -q PASS $L/preflight_$T.log || { echo "pre-flight FAILED $(date)"; exit 1; }
    fi
done
echo "RENDERS DONE $(date)"
