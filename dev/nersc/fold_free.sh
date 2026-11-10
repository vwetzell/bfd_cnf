#!/bin/bash
# 2026-10-29: the four final-run flows (final_run.sh: flow k on template set k, wgd recipe G2=1 NOCG=1, tn15c copies,
# seed 6+k, every train_chain.sh gate) retrained from scratch with the monotone spin-2 bend (MB=1, bulk.py --mono-bend 1;
# FINAL_VALIDATION_RESULTS.md 5.10), so the final-run solves and analysis can be repeated on fold-free flows.
# ONE GPU node, one chain per GPU.  Code: the new frozen copy ~/git_repos/bfd_cnf_final3 = bfd_cnf_final + the
# --mono-bend change (models/bijections.py, bulk.py, tests/test_spin2_radial.py, dev/nersc/train_chain.sh) + this file.
# Flows bw32wgdf_<set>_s<seed> in $SCRATCH/bfd_cnf_desv/flows; logs $FV/logs/train_<flow>.out.
# A 4-up chain can outrun one 4 h interactive allocation; train_chain.sh skips every finished stage, so the loop
# below re-allocates until every chain reports CHAIN DONE or FAILED (an interrupted centroid stage restarts from step 0).
# Usage (login node, from ~/git_repos/bfd_cnf_final3):
#   nohup setsid bash dev/nersc/fold_free.sh > $SCRATCH/bfd_cnf_desv/final/logs/fold_free.out 2>&1 &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; FV=${FV:-$B/final}; export REPO=${REPO:-~/git_repos/bfd_cnf_final3}
# 10-29 final4 (monotone-NET bend, final4.sh): FV=$B/final4 REPO=~/git_repos/bfd_cnf_final4 PFX=bw32wgdn
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w bdg2w20 bdg2w21 bdg2w22)
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo ${PFX:-bw32wgdf}_${SETS[$1-1]}_s$((6 + $1)); }
mkdir -p $FV/logs
state() { tail -n 1 $FV/logs/train_$(fname $1).out 2>/dev/null; }

train_node() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    local k t r pids=()
    for k in 1 2 3 4; do
        state $k | grep -qE "CHAIN DONE|FAILED" && continue
        t=${SETS[$k-1]}; r=$(fname $k)
        CUDA_VISIBLE_DEVICES=$((k - 1)) MB=1 G2=1 NOCG=1 SEED=$((6 + k)) TPOP=bulgedisc_g2 DT=$t CT=tn15c R=$r SX=$SX \
            bash $REPO/dev/nersc/train_chain.sh >> $FV/logs/train_$r.out 2>&1 &
        pids+=($!); sleep 30
    done
    wait "${pids[@]}"
}

case $1 in
_train) train_node ;;
*) for a in 1 2 3; do
       for k in 1 2 3 4; do state $k | grep -qE "CHAIN DONE|FAILED" || break; [ $k = 4 ] && break 2; done
       for t in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
           salloc -A ${GACC:-des_g} -C gpu -q interactive -N 1 --gpus-per-node 4 -t 04:00:00 -J bfd_foldfree \
               srun -N 1 -n 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _train > $FV/logs/fold_free_salloc.out 2>&1
           grep -q "salloc: error" $FV/logs/fold_free_salloc.out || break; sleep 300
       done
       echo "[foldfree] allocation $a ended $(date)"; for k in 1 2 3 4; do echo "  $(fname $k): $(state $k)"; done
   done; echo "[foldfree] DONE $(date)" ;;
esac
