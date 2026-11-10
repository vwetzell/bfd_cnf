#!/bin/bash
#SBATCH -A des
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J bfd_render
#SBATCH -o /pscratch/sd/v/vwetzell/bfd_cnf_desv/render_%j.out
# 2026-10-27: one desv template set (bdg2w recipe) on ONE Perlmutter CPU node: templates, noise G, copies, cull, pre-flight.
#   The imsims code is unchanged; only --nproc/--procs/--chunk fill the node (output is byte-identical at any worker count:
#   tests/test_sim_nproc.py for sim, and copies at --procs 4/--chunk 250 vs 12/100 locally).  bfd is the LOCAL ../bfd working
#   tree rsynced to $B/bfd_pkg (the env's bfd is Sep 2025, Harris window); the job asserts its window coefficients.
# SEED=<render seed> TAG=<data tag> (moments_bulgedisc_g2_$TAG.fits, copies_..._${TAG}_tn15c.fits, noiseG_..._$TAG.npz).
#   bdg2w itself is SEED=0 TAG=bdg2w; independent sets take new seeds and tags (e.g. SEED=10 TAG=bdg2w10).
# VALIDATE=<n>: no new set -- rebuild copies of bdg2w galaxies [0, n) here and compare them with the existing (locally
#   rendered) moments_bulgedisc_g2_bdg2w.fits and culled copies_bulgedisc_g2_bdg2w_tn15c.fits.  Use -q debug -t 00:30:00.
# Submit from ~/git_repos/bfd_cnf:  sbatch --export=ALL,SEED=10,TAG=bdg2w10 dev/nersc/render_set.sbatch
#   Python runs from node-local /tmp (tmpfs): the env, bfd and imsims are copied there first, because importing from the
#   home file system took 62 s for ONE process and every pool worker re-imports (256 workers never got past it, 10-27).
#   The CUDA libraries (5.8 of the env's 7.3 GB) are left out; JAX runs on the CPU here.
B=$SCRATCH/bfd_cnf_desv; D=$B/data; POP=bulgedisc_g2; NP=${NP:-256}; SM=1.5
E=/tmp/bfd_env; mkdir -p $E /tmp/bfd_py
# 2026-10-27: from $B/bfd_env_cpu.tar when present (the same files, one stream: the rsync from home took 12 min per node)
if [ -f $B/bfd_env_cpu.tar ]; then tar -xf $B/bfd_env_cpu.tar -C $E; else
rsync -a --exclude 'site-packages/nvidia' --exclude 'site-packages/jax_plugins' --exclude 'site-packages/jax_cuda*' \
    ~/.conda/envs/bfd_cnf/ $E/; fi && rsync -a $B/bfd_pkg/bfd ~/git_repos/bfd_cnf_imsims/imsims /tmp/bfd_py/ || { echo "env copy FAILED"; exit 1; }
echo "env copied to /tmp $(date)"
export PATH=$E/bin:$PATH PYTHONPATH=/tmp/bfd_py
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
unset BFD_WEIGHT BFD_KDERIVS
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407
cd ${REPO:-~/git_repos/bfd_cnf}   # REPO: another checkout (the final validation runs from ~/git_repos/bfd_cnf_final)
die() { echo "$1 FAILED $(date)"; exit 1; }
python -c "import bfd, numpy as np; print(bfd.__file__); assert np.allclose(bfd.KBlackmanHarris.coeffs, [0.34, 0.4825, 0.16, 0.0175])" \
    || die "bfd window is not the 10-21 one"
CP=(copies build --n 500000 --pop $POP --noise-sigma 2.289 --template-noise 0.611 0.055 --template-psf 0 0 0.40 0 0 0
    --sigma-range $SM --procs $NP --chunk 100)
if [ -n "$VALIDATE" ]; then
    V=$B/render_validate_$SLURM_JOB_ID.fits
    echo "=== validate: copies of bdg2w galaxies [0, $VALIDATE) $(date)"
    python -u -m imsims.${CP[@]} --seed 0 --galaxy-range 0 $VALIDATE --out $V 2>&1 | grep -v Warning || die copies
    echo "=== compare $(date)"
    python - <<EOF || die compare
import fitsio, numpy as np, sys
sys.path.insert(0, "dev"); from cull_copies import unphysical
n = $VALIDATE
g = fitsio.read("$V", ext="GALAXIES"); t = fitsio.read("$D/moments_${POP}_bdg2w.fits", rows=np.arange(n))
for k in ("moments", "dm_dg"):   # cov/cov_odd differ by design: copies' GALAXIES carry the targets' nominal C_M
    print(f"GALAXIES {k}: identical {np.array_equal(g[k], t[k])}  max |rel diff| {np.max(np.abs(g[k] - t[k]) / np.maximum(np.abs(t[k]), 1e-30)):.2e}")
c = fitsio.read("$V", ext="COPIES")
bad = np.bincount(c["gal"], unphysical(c["moments"]), minlength=n); tot = np.bincount(c["gal"], minlength=n)
c = c[~(unphysical(c["moments"]) | (bad / np.maximum(tot, 1) >= 0.01)[c["gal"]])]   # the 0.01 cull, per template
with fitsio.FITS("$D/copies_${POP}_bdg2w_tn15c.fits") as f:
    ref = f["COPIES"].read(rows=np.arange(len(c)))
print(f"COPIES: {len(c)} kept here; reference prefix gal max {ref['gal'].max()} (< {n}: {ref['gal'].max() < n})")
print(f"COPIES byte-identical to the local render: {c.tobytes() == ref.tobytes()}")
for k in c.dtype.names:
    if not np.array_equal(c[k], ref[k]):
        ulp = np.spacing(np.maximum(np.abs(c[k]), np.abs(ref[k])).astype(np.float32))
        print(f"  {k}: max |diff| {np.max(np.abs(c[k].astype(float) - ref[k])):.3e} = {np.max(np.abs(c[k].astype(float) - ref[k]) / ulp):.1f} float32 ulp")
EOF
    rm -f $V; echo "=== VALIDATE DONE $(date)"; exit
fi
[ -n "$SEED" ] && [ -n "$TAG" ] || die "need SEED and TAG"
M=$D/moments_${POP}_$TAG.fits; C0=$B/copies_${POP}_${TAG}_tn15.fits; C=$D/copies_${POP}_${TAG}_tn15c.fits; G=$D/noiseG_${POP}_$TAG.npz
echo "=== 1 templates seed $SEED $(date)"
[ -f $M ] || { python -u -m imsims.sim --n 500000 --seed $SEED --pop $POP --noise-sigma 0.611 --add-noise --psf-e1 0 --psf-e2 0 \
    --psf-sigma 0.40 --obs-sd 0 0 0 0.055 --nproc $NP --out ${M%.fits}_tmp.fits 2>&1 | grep -v Warning
    mv ${M%.fits}_tmp.fits $M; } || die templates
echo "=== 2 copies $(date)"
if [ ! -f $C ]; then
    python -u -m imsims.${CP[@]} --seed $SEED --out $C0 2>&1 | grep -v Warning; [ -f $C0 ] || die copies
    python - <<EOF || die "GALAXIES != $TAG templates"
import fitsio, numpy as np
a = fitsio.read("$C0", ext="GALAXIES", columns=["moments", "dm_dg"])
b = fitsio.read("$M", columns=["moments", "dm_dg"])
assert len(a) == len(b) and np.array_equal(a["moments"], b["moments"]) and np.allclose(a["dm_dg"], b["dm_dg"], rtol=1e-6)
print("copies GALAXIES == $TAG templates (moments and dm_dg)")
EOF
    python -u dev/cull_copies.py $C0 ${C%.fits}_tmp.fits 0.01 && mv ${C%.fits}_tmp.fits $C || die "copies cull"
    rm -f $C0   # the unculled ~30 GB file is only the cull's input
fi
echo "=== 3 noise G $(date)"
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS   # JAX on CPU, alone on the node now
# --obs SEED ...: the render seed regenerates the templates' per-row noise (0.611 +- 0.055); 10-27 a hard-coded 0 failed seeds 20-22
[ -f $G ] || { python -u dev/noise_G.py $M ${G%.npz}_tmp$$.npz --obs $SEED 0 0 0.40 0.611 0 0 0 0.055 2>&1 | grep -v Warning
    mv ${G%.npz}_tmp$$.npz $G; }
[ -f $G ] || die "noise G"
echo "=== 4 pre-flight $(date)"
FIXED=1 python dev/desv_check.py $D/targets_bdg2w_g0_1m_desv_fixed.fits $C $M $SM 2>&1 | grep -v Warning
echo "=== RENDER DONE $TAG $(date)"
