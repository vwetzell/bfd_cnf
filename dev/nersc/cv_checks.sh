#!/bin/bash
# 2026-10-30 (SCATTER_SEARCH.md): response checks of the --g-resp-cv flows (cv_seeds.sh) against the originals, on one
# shared interactive GPU: (1) dev/resp_pair.py paired chain e-response, same templates, seed vs seed within each recipe
# and CV vs original per seed; (2) dev/gresp_copies.py flow - lensed copy means for all ten flows.
# Usage (login node): nohup setsid bash dev/nersc/cv_checks.sh > $SCRATCH/bfd_cnf_desv/final/nested/cv/checks.out 2>&1 &
if [ -z "$SLURM_JOB_ID" ]; then
    salloc -A ${GACC:-des_g} -C gpu -q shared_interactive -N 1 --gpus 1 -c 32 -t 03:00:00 -J bfd_cvchecks \
        srun -N 1 -n 1 --gpus 1 -c 32 bash "$0"
    echo "CHECKS WRAPPER EXIT $? $(date)"; exit
fi
unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
cd ~/git_repos/bfd_cnf_cv; export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; MV=$B/final/nested/cv
export SX_FROM=$D/targets_bdg2w_g0_1m_desv_fixed.fits
c() { echo $F/centroid_n15c_bw32wgd${1}_${2}_s$3.eqx; }
for t in bdg2w20 bdg2w22; do
    [ $t = bdg2w20 ] && S=(8 11 12) || S=(10 13)
    for v in "" v; do
        python -u dev/resp_pair.py $D/moments_bulgedisc_g2_$t.fits $(for s in ${S[@]}; do c "$v" $t $s; done) 2>&1 \
            | grep -v -e Warning -e '^ ' -e '^$' > $MV/resp_pair_${t}_${v:-orig}.log
    done
    python -u dev/resp_pair.py $D/moments_bulgedisc_g2_$t.fits $(for s in ${S[@]}; do c "" $t $s; c v $t $s; done) 2>&1 \
        | grep -v -e Warning -e '^ ' -e '^$' > $MV/resp_pair_${t}_mixed.log
done
GRESP_OUT=_cv GRESP_FLOWS="bdg2w20=bw32wgd:8,bw32wgd:11,bw32wgd:12,bw32wgdv:8,bw32wgdv:11,bw32wgdv:12;bdg2w22=bw32wgd:10,bw32wgd:13,bw32wgdv:10,bw32wgdv:13" \
    python -u dev/gresp_copies.py 500000 2>&1 | grep -v -e Warning -e log_den > $MV/gresp_copies_cv.log
echo "CV CHECKS DONE $(date)"
