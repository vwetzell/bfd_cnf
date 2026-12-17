#!/bin/bash
# 2026-12-17 (user: "yes please" to the noise-perturbed barrier): fb5 = fb4 with ONE change, the fold barrier evaluated at
#   template moments + N(0, 13.94 C_template) noise (bulk.py --fold-noise 13.94 = the DES target/template covariance ratio),
#   because fb4 FAILED its fold gate on 3 of 4 bulks (s8 2223, s9 20, s10 2244 folds at fixed targets, faint, high |e|,
#   past the templates in Mc/Mr and Mr/Mf, where an |e|-only spread never put the barrier).  Flows bw32fn_<set>_s<seed>.
#   Pre-agreed rules unchanged from fb4 (below).  fb4's header follows:
# fb4 = the mx4af recipe with ONE change, the FREE spin-2 bend
#   (--mono-bend 0) + the fold barrier (bulk.py --fold-weight 10) instead of the capped tanh basis (the rings,
#   FINAL_VALIDATION_RESULTS "Rings ..."; local one-chain test dev/j0b_local/freebend/run.sh).  The bulk changes, so EVERY
#   stage retrains (bulk_base, bulk, shear, centroid), same template sets / seeds as mx4af: bw32fb_<set>_s<seed>.
# PRE-AGREED (2026-12-17, before any result):
#   TRAIN: every chain gate passes (CHAIN DONE), and NO fold (min 1 + 2q dh/dq > 0) at the fixed targets' observed moments
#     for all 4 bulks (the free bend without the barrier folded on 6 of 8).
#   SOLVE (later, mx4af's estimator, fixed targets, full90k): m(g->0) within 2 sigma of 0; per-flow sd <= ~0.45e-3
#     (mx4af 0.35e-3); report the sn1-3 bins and the sn3 selection-seed scatter (mx4af +-2e-3).
# Usage (login node): nohup setsid bash dev/nersc/fb5.sh train > $SCRATCH/bfd_cnf_desv/fb5/train.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/fb5; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 MIX=1 SO=1 AF=1 MB=0 FW=10 FN=13.94; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10)
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo bw32fn_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
state() { tail -n 1 $O/logs/train_$(fname $1).out 2>/dev/null; }
mkdir -p $O/logs

train_node() {   # 4 full chains, one per GPU
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    local i pids=()
    for i in 0 1 2 3; do
        state $i | grep -qE "CHAIN DONE|FAILED" && continue
        env CUDA_VISIBLE_DEVICES=$i \
            SEED=${SETS[$i]#*:} TPOP=bulgedisc_g2 DT=${SETS[$i]%:*} CT=tn15c R=$(fname $i) SX=$SX \
            bash $REPO/dev/nersc/train_chain.sh >> $O/logs/train_$(fname $i).out 2>&1 &
        pids+=($!); sleep 30
    done
    wait "${pids[@]}"
}

alloc() {   # name nodes walltime subcommand: interactive GPU allocation, retried every 5 min if refused
    for t in $(seq 36); do
        salloc -A m5099_g -C gpu -q interactive -N $2 --gpus-per-node 4 -t $3 -J bfd_fb5_$1 \
            srun -N $2 -n $2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" $4 > $O/logs/salloc_$1.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$1.out || return; sleep 300
    done
}

preflight() {
    local ok=1 i f t
    for i in 0 1 2 3; do t=${SETS[$i]%:*}
        for f in $D/moments_bulgedisc_g2_$t.fits $D/copies_bulgedisc_g2_${t}_tn15c.fits $D/noiseG_bulgedisc_g2_$t.npz \
                 $D/copylabelcorr_bulgedisc_g2_${t}_tn15c.npz; do [ -f $f ] || { echo "MISSING $f"; ok=0; }; done
        [ -f $F/bulk_base_$(fname $i).eqx ] && echo "NOTE $(fname $i) bulk_base exists (stage will be skipped)"
    done
    grep -q -- '--fold-weight ${FW:-0}' $REPO/dev/nersc/train_chain.sh && grep -q 'def fold_penalty' $REPO/bulk.py && grep -q -- '--fold-noise ${FN:-0}' $REPO/dev/nersc/train_chain.sh && grep -q 'fold-noise' $REPO/bulk.py \
        || { echo "REPO $REPO lacks the fold barrier"; ok=0; }
    ( cd $REPO && ~/.conda/envs/bfd_cnf/bin/python -c "import bulk, centroid, models.shear" ) || { echo "REPO import FAILED"; ok=0; }
    [ $ok = 1 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; return 1; }
}

case $1 in
_train) train_node ;;
preflight) preflight ;;
train) echo "[fb5] train start $(date)"; preflight || exit 1
   for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" || { alloc train 1 04:00:00 _train; break; }; done
   for i in 0 1 2 3; do echo "  $(fname $i): $(state $i)"
       grep -h " bulk\| shear:\|centroid\|FAILED\|reported" $O/logs/train_$(fname $i).out | cut -c1-260 | sed 's/^/    /'; done
   echo "[fb5] TRAIN DONE $(date)" ;;
esac
