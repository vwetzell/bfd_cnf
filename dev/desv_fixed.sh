#!/bin/zsh
# 2026-10-17 (user): the desv 1M at the templates' single condition -- round PSF sigma 0.40, noise 2.289, no
# per-galaxy PSF/noise scatter (--obs-sd 0 0 0 0) -- seed 3, so the galaxies and the pixel-noise stream match
# targets_*_1m_desv row for row.  The closed loop (flow as truth) showed no size-ceiling dependence while the real
# desv does: if this run loses it too, the real-desv gap is the varied-conditions handling; if it keeps it, the
# moment-noise model.  CPU renders + pre-flight, then dev/closed_desv_local.sh's bias flags and window scan.
# Usage: zsh dev/desv_fixed.sh > logs/desv/fixed_local.log 2>&1
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; SM=1.5
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2d.fits; C=$D/copies_${POP}_bdg2d_tn15c.fits
OBS=(--noise-sigma 2.289 --psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
T=fixed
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
        FIXED=1 python dev/desv_check.py $D/targets_bdg2_g0_1m_desv_$T.fits $C $M $SM > $L/preflight_$T.log 2>&1
        cat $L/preflight_$T.log; grep -q PASS $L/preflight_$T.log || { echo "pre-flight FAILED $(date)"; exit 1; }
    fi
done
echo "RENDERS DONE $(date)"
POP=bulgedisc_g2n_1m_desv_fixed TAG=$T zsh dev/closed_desv_local.sh
