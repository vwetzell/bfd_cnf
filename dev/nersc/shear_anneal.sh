#!/bin/bash
# 2026-10-31 (SCATTER_SEARCH.md 7): is the shear stages' remaining seed scatter (s11-s8 window er +0.0002, all of it
# fit noise: their targets agree to 2e-5) an optimisation floor?  Resume each nested shear_bw32wgd stage for a fixed
# annealing tail -- 20k steps, batch 65536 (4x), lr 3e-4 cosine to 0 (the converge stop ends at 1.6e-4), EMA 0.9995 --
# same seed, bulk, flags (train_chain.sh's shear stage), -> shear_bw32wgda_<set>_s<seed>.eqx.  Then
# dev/shear_target_seeds.py on the annealed stages.  One interactive node, des_g; GPU 0 does s8 then s13.
# Runs from ~/git_repos/bfd_cnf_cv2 (= bfd_cnf_cv + shear.py --resume):
#   nohup setsid bash dev/nersc/shear_anneal.sh > $SCRATCH/bfd_cnf_desv/final/nested/cv/anneal.out 2>&1 &
if [ -z "$SLURM_JOB_ID" ]; then
    salloc -A ${GACC:-des_g} -C gpu -q interactive -N 1 --gpus-per-node 4 -t 01:30:00 -J bfd_shear_anneal \
        srun -N 1 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0"
    echo "ANNEAL WRAPPER EXIT $? $(date)"; exit
fi
unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
cd ~/git_repos/bfd_cnf_cv2; export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; MV=$B/final/nested/cv
one() {   # set seed gpu
    local t=$1 s=$2 M=$D/moments_bulgedisc_g2_$1.fits out=$F/shear_bw32wgda_$1_s$2.eqx
    [ -f $out ] && return
    CUDA_VISIBLE_DEVICES=$3 python -u shear.py train --data $M --flow $out --init $F/bulk_bw32wgd_${t}_s$s.eqx \
        --resume $F/shear_bw32wgd_${t}_s$s.eqx --template-cut 1200 1.5 --jac-weight 5.0 --deriv-weight 1e4 \
        --noise-g $D/noiseG_bulgedisc_g2_$t.npz --batch 65536 --lr 3e-4 --steps 20000 --ema 0.9995 --seed $s \
        > $MV/shear_anneal_${t}_s$s.log 2>&1 && echo "$t s$s annealed: $(grep -h '^val nll' $MV/shear_anneal_${t}_s$s.log) $(date)" \
        || echo "$t s$s anneal FAILED $(date)"
}
( one bdg2w20 8 0; one bdg2w22 13 0 ) & one bdg2w20 11 1 & one bdg2w20 12 2 & one bdg2w22 10 3 & wait
export JAX_PLATFORMS=cpu N_TEMPLATES=10000
for spec in "bdg2w20 8 11 12" "bdg2w22 10 13"; do
    set -- $spec; t=$1; shift
    python -u dev/shear_target_seeds.py $D/moments_bulgedisc_g2_$t.fits $D/noiseG_bulgedisc_g2_$t.npz \
        $(for s in "$@"; do echo bw32wgda:$s; done) 2>&1 | grep -E "^(bdg|s[0-9]+[: ]|  +(shear|target))" > $MV/shear_target_anneal_$t.log
done
echo "ANNEAL DONE $(date)"
