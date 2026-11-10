#!/bin/zsh
# 2026-10-17: is the eq.-35 model's +0.36% window e1-response excess (dev/target_noise_model.py) grid discretisation?
# Noiseless copies of the first 200k fixed-condition galaxies at --sigma-step 0.5 (4x finer than the 1.0 build), then
# the model on both grids for those galaxies, paired.  CPU only.  Usage: zsh dev/grid_step_check.sh > logs/desv/grid_step_check.log 2>&1
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; C=copies_bulgedisc_g2_fixed_nl05_200k.fits; N=200000; L=logs/desv
echo "build $(date)"
[ -f $S/data/$C ] || ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu python -u -m imsims.copies build --n 1000000 --seed 3 \
    --pop bulgedisc_g2 --noise-sigma 2.289 --sigma-range 1.0 --sigma-step 0.5 --galaxy-range 0 $N --procs 24 \
    --out data/${C%.fits}_tmp.fits && mv data/${C%.fits}_tmp.fits data/$C ) 2>&1 | grep -v Warning
[ -f $S/data/$C ] || { echo "BUILD FAILED $(date)"; exit 1; }
echo "analysis $(date)"
NGAL=$N SAVE=$L/tnm_step10_200k.npz python -u dev/target_noise_model.py copies_bulgedisc_g2_fixed_nl10.fits desv_fixed 2>/dev/null \
    > $L/tnm_step10_200k.log || { echo "ANALYSIS 1.0 FAILED $(date)"; exit 1; }
NGAL=$N SAVE=$L/tnm_step05_200k.npz python -u dev/target_noise_model.py $C desv_fixed 2>/dev/null \
    > $L/tnm_step05_200k.log || { echo "ANALYSIS 0.5 FAILED $(date)"; exit 1; }
python dev/grid_step_check.py $L/tnm_step10_200k.npz $L/tnm_step05_200k.npz
echo "=== GSC DONE $(date)"
