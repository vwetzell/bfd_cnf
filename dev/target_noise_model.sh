#!/bin/zsh
# 2026-10-17: noiseless shifted copies of the 1M fixed-condition desv galaxies (seed 3, C_M / Sigma_X at noise 2.289,
# exact Sigma_X so --sigma-range 1.0, no template noise), then dev/target_noise_model.py.  CPU only.
# Usage: zsh dev/target_noise_model.sh > logs/desv/target_noise_model.log 2>&1
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; C=copies_bulgedisc_g2_fixed_nl10.fits
echo "build $(date)"
[ -f $S/data/$C ] || ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.copies build --n 1000000 --seed 3 \
    --pop bulgedisc_g2 --noise-sigma 2.289 --sigma-range 1.0 --procs 24 --out data/${C%.fits}_tmp.fits \
    && mv data/${C%.fits}_tmp.fits data/$C ) 2>&1 | grep -v Warning || { echo "BUILD FAILED $(date)"; exit 1; }
[ -f $S/data/$C ] || { echo "BUILD FAILED $(date)"; exit 1; }
echo "analysis $(date)"
JAX_PLATFORMS=cpu python -u dev/target_noise_model.py $C desv_fixed || { echo "ANALYSIS FAILED $(date)"; exit 1; }
echo "=== TNM DONE $(date)"
