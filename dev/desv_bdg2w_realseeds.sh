#!/bin/zsh
# 2026-10-27 (user approved): three more real desv_fixed realisations -- desv_bdg2w.sh's FIXED target recipe at render seeds
# 4, 5, 6 (seed 3 = targets_bdg2w_*_1m_desv_fixed) -- to test whether real wgd's g -> 0 bias (+1.38 +/- 0.56) is a catalog
# fluctuation.  CPU only.  Each seed's three arms are md5-checked into Perlmutter's data dir, then data/<pop>.ok releases
# realseeds_chain.sh there (wgd solves, full90k at 16 selection seeds + sel20k + cv6win).
cd "$(dirname "$0")/.."
unset BFD_WEIGHT BFD_KDERIVS
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407
S=../bfd_cnf_imsims; D=$S/data; POP=bulgedisc_g2
FIXED=(--noise-sigma 2.289 --psf-e1 0 --psf-e2 0 --psf-sigma 0.40 --obs-sd 0 0 0 0)
die() { echo "$1 FAILED $(date)"; exit 1; }
render() {   # out module args...: skip if present, write via _tmp so a killed render never looks done
    local out=$1; shift
    [ -f $D/$out ] && return 0
    ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 \
        python -u -m imsims.$* --out data/${out%.fits}_tmp.fits && mv data/${out%.fits}_tmp.fits data/$out ) 2>&1 | grep -v Warning
    [ -f $D/$out ]
}
JAX_PLATFORMS=cpu python -c "import bfd, numpy as np; assert np.allclose(bfd.KBlackmanHarris.coeffs, [0.34, 0.4825, 0.16, 0.0175]), bfd.KBlackmanHarris.coeffs" \
    || die "../bfd window is not the 10-21 one"
R=$(ssh -o BatchMode=yes perlmutter.nersc.gov 'echo $SCRATCH')/bfd_cnf_desv/data
for k in 4 5 6; do
    echo "=== seed $k $(date)"
    fs=()
    for arm g in g0 0 g1p02 0.02 g1m02 -0.02; do
        f=targets_bdg2w_${arm}_1m_desv_fixeds$k.fits; fs+=($f)
        render $f sim --n 1000000 --seed $k --pop $POP $FIXED --add-noise --g1 $g --nproc 24 || die "targets seed $k $arm"
    done
    echo "--- upload seed $k $(date)"
    for t in 1 2 3; do
        scp -q -o BatchMode=yes ${fs/#/$D/} perlmutter.nersc.gov:$R/ || continue
        loc=$(cd $D && md5sum $fs | sort); rem=$(ssh -o BatchMode=yes perlmutter.nersc.gov "cd $R && md5sum $fs" | sort)
        [ "$loc" = "$rem" ] && break
        echo "md5 mismatch, retry $t"; loc=x
    done
    [ "$loc" = "$rem" ] || die "upload seed $k"
    ssh -o BatchMode=yes perlmutter.nersc.gov "touch $R/bulgedisc_g2w_1m_desv_fixeds$k.ok" || die "marker seed $k"
    echo "--- seed $k released $(date)"
done
echo "REALSEEDS RENDER DONE $(date)"
