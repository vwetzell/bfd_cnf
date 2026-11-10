#!/bin/zsh
# 2026-10-20 (user: the DES grid sims were measured with bfd's OLD Harris window; test the flow with it before real
# data).  The bdg2n / desv_fixed data set re-measured with BFD_WEIGHT=harris (imsims/sim.py: Harris's coefficients,
# kmax 1.07635 pi / sigma -- bit-identical to bfd 4439acc), tag bdg2h / desv_fixedh, everything else unchanged:
#   1. derivative pre-check: noiseless image-sheared renders vs bfd's analytic dm_dg / d2m_dg2 (dev/shear_deriv_check.sh)
#   2. templates 500k seed 0 noise 0.093 (dev/bdg2n.sh prior)
#   3. copies, desv tn15 build (dev/desv_noiseless.sh), GALAXIES == templates assert, cull 0.01
#   4. fixed-condition 1M targets, seed 3 (dev/desv_fixed.sh) -- same galaxies and noise stream as desv_fixed
#   5. GPU: noise G on bdg2h
# The flow chain and bias then run on Perlmutter (dev/nersc/train_chain.sh DT=bdg2h, dev/nersc/full1m.sbatch).
# POINT_SOURCE for this window: int W k^3 dk / int W k dk = 3.976158 (the same integral gives bfd_cnf's 3.692575
# and Nuttall's 3.909604).
# Usage: zsh dev/desv_harris.sh > logs/desv/harris_local.log 2>&1
cd "$(dirname "$0")/.."
export BFD_WEIGHT=harris BFD_POINT_SOURCE=3.976158 XLA_PYTHON_CLIENT_PREALLOCATE=false
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; SM=1.5; mkdir -p $L
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2h.fits; C0=$D/copies_${POP}_bdg2h_des15.fits; C=$D/copies_${POP}_bdg2h_des15c.fits
G=$D/noiseG_${POP}_bdg2h.npz; T=desv_fixedh
OBS=(--noise-sigma 2.289 --psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
die() { echo "$1 FAILED $(date)"; exit 1; }
imsim() {   # out module args...: skip if present, write via _tmp so a killed render never looks done
    local out=$1; shift
    [ -f $D/$out ] && return 0
    ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.$* --out data/${out%.fits}_tmp.fits \
        && mv data/${out%.fits}_tmp.fits data/$out ) 2>&1 | grep -v Warning
    [ -f $D/$out ]
}
echo "=== 1 derivative pre-check $(date)"
T=desv_fixed_nlh zsh dev/shear_deriv_check.sh > $L/shear_deriv_check_harris.log 2>&1 || die "derivative pre-check"
cat $L/shear_deriv_check_harris.log
echo "=== 2 templates $(date)"
imsim ${M:t} sim --n 500000 --seed 0 --pop $POP --noise-sigma 0.093 --add-noise --nproc 24 || die templates
echo "=== 3 copies $(date)"
[ -f $C ] || imsim ${C0:t} copies build --n 500000 --seed 0 --pop $POP --noise-sigma 2.289 --template-noise 0.093 0 \
    --sigma-range $SM --procs 24 || die "copies render"
if [ ! -f $C ]; then
    JAX_PLATFORMS=cpu python - <<EOF || die "GALAXIES != bdg2h templates"
import fitsio, numpy as np
a = fitsio.read("$C0", ext="GALAXIES", columns=["moments"])["moments"]
b = fitsio.read("$M", columns=["moments"])["moments"]
d = np.abs(a.astype(float) - b.astype(float)).max(0) / np.abs(b.astype(float)).std(0)
print("copies GALAXIES vs bdg2h moments: max |diff| / sd per moment", d)
assert len(a) == len(b) and d.max() < 1e-5
EOF
    python -u dev/cull_copies.py $C0 ${C%.fits}_tmp.fits 0.01 > $L/cull_h15.log 2>&1 && mv ${C%.fits}_tmp.fits $C \
        || die "copies cull"
    tail -3 $L/cull_h15.log
    rm -f $C0   # ponytail: the unculled 26 GB file is only the cull's input
fi
echo "=== 4 targets $(date)"
for arm in "g0 0.0" "g1p02 0.02" "g1m02 -0.02"; do
    set -- ${=arm}
    imsim targets_bdg2_${1}_1m_$T.fits sim --n 1000000 --seed 3 --pop $POP $OBS --add-noise --g1 $2 --nproc 24 \
        || die "targets $1"
done
FIXED=1 python dev/desv_check.py $D/targets_bdg2_g0_1m_$T.fits $C $M $SM > $L/preflight_$T.log 2>&1
cat $L/preflight_$T.log; grep -q PASS $L/preflight_$T.log || die "pre-flight"
echo "=== 5 noise G (GPU) $(date)"
[ -f $G ] || python -u dev/noise_G.py $M $G 200000 2>&1 | grep -v Warning
[ -f $G ] || die noise_G
echo "=== HARRIS LOCAL DONE $(date)"
