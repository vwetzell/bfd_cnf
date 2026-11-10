#!/bin/bash
# 2026-10-31: block A (final_run.sh: flow k on template set k, seed 6+k, tn15c copies, 12 populations) on chains with
# every fix since final4 (FINAL_VALIDATION_RESULTS.md 5.12-5.17), retrained from scratch, ONE GPU node, one chain per GPU:
#   bulk     monotone-net bend (MB=1, the fold fix) + --spin0-tail-weight 1.0 (S0T: the base-corner runaway that failed
#            final4's s7 / s9 bulks on non-finite tail-gate draws)
#   shear    --deriv-gls (GLS: the shear stage's seed scatter)
#   centroid --g-resp-cv (CV), no --g-resp2-weight, no --noise-g (NOCG), graft without re-whitening (in the code)
#   gates    every train_chain.sh gate; the n=4000 e-resp gate reported only (ERSOFT, block A item 3), Sigma_X scan gates
# then final_run.sh solveall (full90k sd0-15, sel20k, cv6win per item; chains that reached CHAIN DONE only).
# Code: frozen copy ~/git_repos/bfd_cnf_gls (local tree of 10-31); flows bw32gls_<set>_s<6+k>; output $SCRATCH/bfd_cnf_desv/gls4.
# Usage (login node): nohup setsid bash ~/git_repos/bfd_cnf_gls/dev/nersc/gls4.sh > $SCRATCH/bfd_cnf_desv/gls4/gls4.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; export FV=$B/gls4 REPO=~/git_repos/bfd_cnf_gls PFX=bw32gls
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w bdg2w20 bdg2w21 bdg2w22)
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo ${PFX}_${SETS[$1-1]}_s$((6 + $1)); }
state() { tail -n 1 $FV/logs/train_$(fname $1).out 2>/dev/null; }
mkdir -p $FV/logs

train_node() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    local k t r pids=()
    for k in 1 2 3 4; do
        state $k | grep -qE "CHAIN DONE|FAILED" && continue
        t=${SETS[$k-1]}; r=$(fname $k)
        CUDA_VISIBLE_DEVICES=$((k - 1)) MB=1 NOCG=1 S0T=1.0 GLS=1 CV=1 ERSOFT=1 SEED=$((6 + k)) TPOP=bulgedisc_g2 DT=$t \
            CT=tn15c R=$r SX=$SX bash $REPO/dev/nersc/train_chain.sh >> $FV/logs/train_$r.out 2>&1 &
        pids+=($!); sleep 30
    done
    wait "${pids[@]}"
}

case $1 in
_train) train_node ;;
*) echo "[gls4] train $(date)"
   for a in 1 2 3; do   # a chain can outrun one 4 h allocation; train_chain.sh skips every finished stage
       for k in 1 2 3 4; do state $k | grep -qE "CHAIN DONE|FAILED" || break; [ $k = 4 ] && break 2; done
       for t in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
           salloc -A ${GACC:-des_g} -C gpu -q interactive -N 1 --gpus-per-node 4 -t 04:00:00 -J bfd_final_train \
               srun -N 1 -n 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _train > $FV/logs/train_salloc.out 2>&1
           grep -q "salloc: error" $FV/logs/train_salloc.out || break; sleep 300
       done
       echo "[gls4] allocation $a ended $(date)"; for k in 1 2 3 4; do echo "  $(fname $k): $(state $k)"; done
   done
   for k in 1 2 3 4; do echo "  $(fname $k): $(grep -h ' bulk:\| shear:\| centroid:\|FAILED\|reported, not failed' $FV/logs/train_$(fname $k).out | cut -c1-240)"; done
   echo "[gls4] solves $(date)"
   bash $REPO/dev/nersc/final_run.sh solveall > $FV/logs/solveall.out 2>&1
   tail -8 $FV/logs/solveall.out; echo "[gls4] DONE $(date)" ;;
esac
