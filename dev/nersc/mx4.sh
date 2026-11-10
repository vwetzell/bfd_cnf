#!/bin/bash
# 2026-11-08 (FINAL_VALIDATION_RESULTS "s9 centroid response drift"; user: move forward with the mix fix): clfix4 + its
#   alpha run again with ONE change, the centroid --mixed-batch (train_chain.sh MIX=1).  Bulk and shear stages are clfix4's
#   own (bw32cl_<set>_s<seed>, copied in as bw32mx_*, so train_chain.sh skips them); only the centroid stage trains, same
#   seeds and template sets.  Pops fixed fixeds4 fixeds7 fixeds7g05, full90k at 16 selection seeds, solved as clfix4.
# PRE-AGREED (2026-11-08, before any result):
#   GATE (after training, run locally: dev/j0b_local/mx4/gate.sh = dev/resp_vs_sigmax.py NG=500000 ELL=1, fig 3.3's test):
#     every seed's flow - copies stays within +-0.3e-3 of its own size-1 value at all 7 sizes; any seed failing -> stop
#     and report before the solves.  Every chain gate must pass (CHAIN DONE).
#   FINAL (dev/final_analysis_clfix4_alpha.py, unchanged, alpha measured from THESE flows): PASS if
#     |m1(g->0)| + 2 sigma <= 1.0e-3 in full90k, else FAIL.  Reported, not gated: m1(0.02) (the literature's quantity),
#     alpha, per-flow sd, the budget.
#   Estimated: training ~1.5 node-h (4 centroid stages on one node); solves ~15 node-h (16 x ~0.95 node-h, as clfix4).
#   STAGED (user 11-08): stage 1 = SOLVE_GROUPS=fixed (~4.3 node-h), then dev/mx4_stage1.py: paired Delta m1 (mx4 - clfix4,
#   same rows), sigma^2 = row-bootstrap^2 + (per-flow sd/2)^2; GO to stage 2 (SOLVE_GROUPS="fixeds4 fixeds7|fixeds7g05")
#   iff Delta - sigma >= +0.04e-3, else STOP.
# 2026-11-10 (user OK): mx4af = mx4 + ONE change, the centroid --sx-size-offset 1 --resp-at-flow.  Bulk and shear stages unchanged
#   (clfix4's), same seeds/sets, gate and FINAL rule.  Launch env: OUTDIR=mx4af TAG=bw32af SO=1 AF=1 (dev/j0b_local/mx4af/run_all.sh).
#   Stage 1 base is mx4 (MX4_FV=$O MX4_TAG=bw32af BASE_FV=$B/mx4 BASE_TAG=bw32mx): GO iff Delta - sigma >= +0.04e-3 (written before
#   any result).  To keep GPUs busy, stage 2 is ONE allocation: SOLVE_GROUPS="fixeds4 fixeds7 fixeds7g05" (~2.5 h of a 3.5 h limit;
#   an allocation is released the moment its last solve ends, so the longer limit costs nothing).
# Usage (login node, ONLY with the user's explicit OK), two phases with the local gate between:
#   nohup setsid bash dev/nersc/mx4.sh train > $SCRATCH/bfd_cnf_desv/mx4/train.out 2>&1 < /dev/null &
#   SOLVE_GROUPS=fixed nohup setsid bash dev/nersc/mx4.sh solve > $SCRATCH/bfd_cnf_desv/mx4/solve.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/${OUTDIR:-mx4}; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 MIX=1; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10); POPS=(${RUN_POPS:-fixed fixeds4 fixeds7 fixeds7g05})
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo ${TAG:-bw32mx}_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
sname() { echo bw32cl_${SETS[$1]%:*}_s${SETS[$1]#*:}; }   # clfix4's flows: bulk + shear stages reused
state() { tail -n 1 $O/logs/train_$(fname $1).out 2>/dev/null; }
mkdir -p $O/logs $O/claims $O/runs

train_node() {   # 4 chains, one per GPU (bulk and shear stages skipped: clfix4's are copied in)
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

solve_node() {   # node j: the j-th trained flow (TR), POPS in order (first item fills the flow's selection cache)
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
    local tr=($TR) k r t p out; k=${tr[$SLURM_NODEID]}; r=$(fname $k); t=${SETS[$k]%:*}
    cd $REPO
    for p in "${POPS[@]}"; do
        [ -f $O/claims/${r}__$p.done ] && continue
        echo "node $SLURM_NODEID: $r $p start $(date)"; out=$O/runs/$r/$p; rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$F/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$t.fits \
                 EXTRA=
          [[ $p == *g05 ]] && EXTRA+=" --g 0.05"
          export SOLVES="$(for x in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $x $x; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $O/logs/${r}__$p.out 2>&1
        if grep -q "FULL1M DONE" $O/logs/${r}__$p.out && [ $(cat $out/solve_*.log | grep -c "windowed, corrected:") = 18 ]; then
            touch $O/claims/${r}__$p.done; echo "node $SLURM_NODEID: $r $p SOLVED $(date)"
        else
            echo "node $SLURM_NODEID: $r $p SOLVE FAILED $(date)"
        fi
    done
}

alloc() {   # name nodes walltime subcommand: interactive GPU allocation, retried every 5 min if refused
    for t in $(seq 36); do
        salloc -A m5099_g -C gpu -q interactive -N $2 --gpus-per-node 4 -t $3 -J bfd_${OUTDIR:-mx4}_$1 \
            srun -N $2 -n $2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" $4 > $O/logs/salloc_$1.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$1.out || return; sleep 300
    done
}

preflight() {   # login node, no allocation: inputs present, code has the mix option
    local ok=1 i f t st
    for i in 0 1 2 3; do t=${SETS[$i]%:*}
        for st in bulk_base bulk shear; do [ -f $F/${st}_$(sname $i).eqx ] || { echo "MISSING $F/${st}_$(sname $i).eqx"; ok=0; }; done
        for f in $D/moments_bulgedisc_g2_$t.fits $D/copies_bulgedisc_g2_${t}_tn15c.fits $D/noiseG_bulgedisc_g2_$t.npz \
                 $D/copylabelcorr_bulgedisc_g2_${t}_tn15c.npz; do
            [ -f $f ] || { echo "MISSING $f"; ok=0; }
        done
    done
    for p in "${POPS[@]}"; do   # fixeds7g05 = the fixeds7 files' +-0.05 arms
        ls $D/targets_bdg2w_*_1m_desv_${p%g05}.fits > /dev/null 2>&1 || { echo "MISSING targets for $p"; ok=0; }
    done
    ( cd $REPO && JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python -c "import bias; m = [p for p in '${POPS[*]}'.split() if 'bulgedisc_g2w_1m_desv_' + p not in bias.CATALOGS]; assert not m, m" ) \
        || { echo "bias.py population table incomplete"; ok=0; }
    grep -q '"${MIX=1}"' $REPO/dev/nersc/train_chain.sh && grep -q -- '${MIX:+--mixed-batch}' $REPO/dev/nersc/train_chain.sh \
        && grep -q '"${CLC=1}"' $REPO/dev/nersc/train_chain.sh && grep -q -- "--mixed-batch" $REPO/centroid.py \
        && grep -q 'SEL_LIKELIHOOD = "conditional"' $REPO/bias.py && grep -q 'MS:-1' $REPO/dev/nersc/full1m.sbatch \
        || { echo "REPO $REPO is not the mx4 tree"; ok=0; }
    [ -z "$AF" ] || { grep -q 'AF:+--resp-at-flow' $REPO/dev/nersc/train_chain.sh && grep -q -- '"--resp-at-flow"' $REPO/centroid.py; } \
        || { echo "REPO $REPO lacks --resp-at-flow"; ok=0; }
    ( cd $REPO && ~/.conda/envs/bfd_cnf/bin/python -c "import centroid, models.shear" ) || { echo "REPO import FAILED"; ok=0; }
    [ $ok = 1 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; return 1; }
}

case $1 in
_train) train_node ;;
_solve) solve_node ;;
preflight) preflight ;;
train) echo "[mx4] train start $(date)"; preflight || exit 1
   for i in 0 1 2 3; do for e in eqx eqx.json; do for st in bulk_base bulk shear; do
       a=$F/${st}_$(sname $i).$e; z=$F/${st}_$(fname $i).$e
       [ -f $z ] || cp -p $a $z || { echo "[mx4] no $a"; exit 1; }
   done; done; done
   for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" || { alloc train 1 04:00:00 _train; break; }; done
   for i in 0 1 2 3; do echo "  $(fname $i): $(state $i)"
       grep -h " centroid:\|FAILED\|reported" $O/logs/train_$(fname $i).out | cut -c1-260 | sed 's/^/    /'; done
   echo "[mx4] TRAIN DONE $(date)" ;;
solve) echo "[mx4] solve start $(date)"; preflight || exit 1
   export TR=$(for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" && printf '%s ' $i; done)
   n=$(wc -w <<< "$TR"); [ $n = 4 ] || { echo "[mx4] only flows '$TR' trained FAILED"; exit 1; }
   IFS="|" read -ra GRPS <<< "${SOLVE_GROUPS:-fixed fixeds4|fixeds7 fixeds7g05}"
   for grp in "${GRPS[@]}"; do   # <= 2 pops (~2 h) per 3 h allocation
       export RUN_POPS="$grp"; echo "[mx4] solves: pops $grp on $n nodes $(date)"
       alloc solve_${grp%% *} $n 03:30:00 _solve; grep "node " $O/logs/salloc_solve_${grp%% *}.out
   done
   [ $(ls $O/claims/*__fixed.done 2>/dev/null | wc -l) = 4 ] && { grep -q "MX4 STAGE1 DONE" $O/stage1.log 2>/dev/null || \
       ( cd $REPO && export PATH=~/.conda/envs/bfd_cnf/bin:$PATH && python -u dev/mx4_stage1.py ) > $O/stage1.log 2>&1; tail -3 $O/stage1.log; }
   nd=$(ls $O/claims/*.done 2>/dev/null | wc -l)
   [ $nd = 16 ] || { echo "[mx4] $nd/16 solved"; echo "[mx4] SOLVE DONE $(date)"; exit 0; }
   ( cd $REPO && export PATH=~/.conda/envs/bfd_cnf/bin:$PATH FINAL_FV=$O \
       FINAL_FLOWS="$(for i in 0 1 2 3; do printf '%s ' $(fname $i); done)" && python dev/final_analysis_clfix4_alpha.py ) \
       > $O/analysis_alpha.log 2>&1 && tail -4 $O/analysis_alpha.log || echo "[mx4] analysis FAILED"
   echo "[mx4] SOLVE DONE $(date)" ;;
esac
