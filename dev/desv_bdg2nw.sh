#!/bin/zsh
# 2026-10-24 (user approved): DEEP-template control under the 10-21 window -- the bdg2n recipe (templates at noise 0.093,
# ~25x below targets; copies des15c with --template-noise 0.093 0) re-rendered with the current window.  Targets: the bdg2w
# ones (aligned bulgedisc_g2, 10-21 window, seed 3; step 3 skips).  If this also gives ~+2e-3 the window is implicated
# whatever the template noise; bw32nc (same recipe, 10-20 window) gave +0.2e-3.  bdg2w's header follows.
#
# 2026-10-23 (user approved): the ALIGNED control for m10 -- population bulgedisc_g2 (no bulge misalignment), else exactly
# m10r: the 10-21 window, DES-depth round-PSF templates (bdg2w), desv_fixed/psfy6 targets at seed 3.  Same seeds as m10r, and
# the misalignment is drawn last, so every galaxy matches m10r's row for row except the bulge angle.  Trained with the
# 10-23 recipe (train_chain.sh --noise-g), alongside an m10r retrain under the same recipe.  m10r's header follows.
#
# 2026-10-22 (user approved): controlled rebuild of m10 -- same population, window and targets (step 3 skips, they
# exist), but m10r templates: DES depth (0.611 +/- 9%) with the targets' ROUND 0.40 PSF, no PSF variation (as bdg2d).
# Separates misalignment/window (still +2.4e-3) from the varied template PSF (passes).  Original m10 header follows.
#
#   population  bulgedisc_g2m10: bulge axis = disc axis + N(0, 10 deg) (sim.BULGEDISC_G2M_MISALIGN_DEG)
#   window      the ../bfd working tree of 10-21 ([0.34, 0.4825, 0.16, 0.0175], kmax = sqrt(1.28) pi/sigma): point-source
#               Mr/Mf 3.901137, Mc/Mr 7.100407 (PSF-independent); bfd's analytic derivatives exact here (test_kderivs)
#   templates   m10v: DES deep-field depth (noise 0.611 +/- 9%) and a per-template PSF, sigma ~ N(0.356, 0.032) -- the
#               Y3 COADD_TRUTH r/i/z-weighted, area-weighted value -- with e1, e2 ~ N(0, 0.02) (user: a few percent,
#               below the targets' 0.043)
#   copies      tn15c: copies build --template-psf (each template's own PSF; GALAXIES C_M stay the targets' nominal)
#   noise G     exact per template (dev/noise_G.py --obs), mean over templates
#   targets     desv_fixed and desv_psfy6 conditions, 1M x 3 arms, seed 3
# CPU only (no GPU job may run locally beside it).  Then Perlmutter: train_chain.sh (TPOP=bulgedisc_g2m10 DT=m10v
# CT=tn15c R=bw32mv_s6) and full1m.sbatch, both with BFD_POINT_SOURCE/_MC exported.
# Usage: zsh dev/desv_m10.sh > logs/desv/m10.log 2>&1
cd "$(dirname "$0")/.."
unset BFD_WEIGHT BFD_KDERIVS
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; SM=1.5
POP=bulgedisc_g2; T=bdg2nw; M=$D/moments_${POP}_$T.fits; C0=$D/copies_${POP}_${T}_des15.fits; C=$D/copies_${POP}_${T}_des15c.fits
G=$D/noiseG_${POP}_$T.npz
TOBS=(--psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
FIXED=(--noise-sigma 2.289 --psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
PSFY6=(--noise-sigma 2.289 --psf-e1 -0.0059 --psf-e2 -0.0094 --psf-sigma 0.40 --obs-sd 0.0427 0.0459 0.020 0.28)
die() { echo "$1 FAILED $(date)"; exit 1; }
render() {   # out module args...: skip if present, write via _tmp so a killed render never looks done
    local out=$1; shift
    [ -f $D/$out ] && return 0
    ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.$* --out data/${out%.fits}_tmp.fits \
        && mv data/${out%.fits}_tmp.fits data/$out ) 2>&1 | grep -v Warning
    [ -f $D/$out ]
}
JAX_PLATFORMS=cpu python -c "import bfd, numpy as np; assert np.allclose(bfd.KBlackmanHarris.coeffs, [0.34, 0.4825, 0.16, 0.0175]), bfd.KBlackmanHarris.coeffs" \
    || die "../bfd window is not the 10-21 one"

echo "=== 1 templates $(date)"
render ${M:t} sim --n 500000 --seed 0 --pop $POP --noise-sigma 0.093 --add-noise $TOBS --nproc 24 || die templates
echo "=== 2 noise G (exact, per template) $(date)"
[ -f $G ] || JAX_PLATFORMS=cpu python -u dev/noise_G.py $M $G --obs 0 0 0 0.40 0.093 0 0 0 0 2>&1 | grep -v Warning
[ -f $G ] || die "noise G"
echo "=== 3 targets $(date)"
for arm g in g0 0 g1p02 0.02 g1m02 -0.02; do
    render targets_bdg2w_${arm}_1m_desv_fixed.fits sim --n 1000000 --seed 3 --pop $POP $FIXED --add-noise --g1 $g --nproc 24 \
        || die "targets fixed $arm"
    render targets_bdg2w_${arm}_1m_desv_psfy6.fits sim --n 1000000 --seed 3 --pop $POP $PSFY6 --add-noise --g1 $g --nproc 24 \
        || die "targets psfy6 $arm"
done
echo "=== 4 copies $(date)"
if [ ! -f $C ]; then
    free=$(df --output=avail -B1G $D | tail -1)
    [ $free -ge 56 ] || die "copies: ${free} GB free, need 56 (unculled + culled)"
    render ${C0:t} copies build --n 500000 --seed 0 --pop $POP --noise-sigma 2.289 --template-noise 0.093 0 \
        --template-psf 0 0 0.40 0 0 0 --sigma-range $SM --procs 24 || die "copies render"
    JAX_PLATFORMS=cpu python - <<EOF || die "GALAXIES != bdg2nw templates"
import fitsio, numpy as np
a = fitsio.read("$C0", ext="GALAXIES", columns=["moments", "dm_dg"])
b = fitsio.read("$M", columns=["moments", "dm_dg"])
assert len(a) == len(b) and np.array_equal(a["moments"], b["moments"]) and np.allclose(a["dm_dg"], b["dm_dg"], rtol=1e-6)
print("copies GALAXIES == bdg2nw templates (moments and dm_dg)")
EOF
    python -u dev/cull_copies.py $C0 ${C%.fits}_tmp.fits 0.01 > $L/cull_bdg2nw.log 2>&1 && mv ${C%.fits}_tmp.fits $C || die "copies cull"
    grep -E "^unphysical|^wrote" $L/cull_bdg2nw.log
    rm -f $C0   # ponytail: the unculled 26 GB file is only the cull's input
fi
echo "=== 5 pre-flight (Sigma_X coverage, C_M - <C_tmpl>) $(date)"
for t in fixed psfy6; do
    JAX_PLATFORMS=cpu python dev/desv_check.py $D/targets_bdg2w_g0_1m_desv_$t.fits $C $M $SM 2>&1 | grep -v Warning | tee $L/preflight_bdg2nw_$t.log
done
echo "=== BDG2NW DATA DONE $(date)"
