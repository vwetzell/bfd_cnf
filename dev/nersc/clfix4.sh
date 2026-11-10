#!/bin/bash
# 2026-11-07 (FINAL_VALIDATION_RESULTS.md 5.21, clfix): 4-seed full90k run with the up-to-date method -- J0's bulks (copied,
#   BJW=0 MB S0T; the taper lives only in the shear stage), then train_chain.sh's 11-07 defaults: shear with NO point-source
#   taper (E0=2, GLS GLS2 SPLIT), centroid CV G2=1 O2 with BOTH --noise-g and --copy-label-corr (CLC=1, per-set file built
#   from the set's own copies and the image-free exact K $D/copy_label_K_exact.npz).  Flows bw32cl_<set>_s<seed> on J0's
#   template sets and seeds.  Pops fixed, fixeds4 (2 realisations), full90k at 16 selection seeds (sd0-3 + SOLVES sd4-15),
#   sel20k/cv6win at sd0.  alpha is NOT measured here (user: the proper alpha measurement comes later).
# PRE-AGREED (2026-11-07, before any result): K-comb over 4 flows x 2 realisations, budget as a2s2x4 (target row
#   bootstrap, flow sd/sqrt(4), selection over 16 seeds, alpha).  Using the PROVISIONAL alpha 3.06 +- 0.18 (local A2s),
#   PASS(provisional) if |m1(g->0)| + 2 sigma <= 1.0e-3 in full90k, else FAIL; the verdict is final only after the proper
#   alpha measurement.  Reported, not gated: m1(0.02), per-flow sd, sel20k/cv6win sd0 and cv6win - sel20k (the faint-small
#   strip, -1.15 +- 0.35e-3 in a2s2x4).  Every chain gate must pass (CHAIN DONE).
#   Estimated: training ~1.5-2 node-h (4 chains on one node), solves ~4.7 node-h (8 x full1m).
# Usage (login node, ONLY with the user's explicit OK): nohup setsid bash clfix4.sh > $SCRATCH/bfd_cnf_desv/clfix4/clfix4.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/clfix4; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10); POPS=(${RUN_POPS:-fixed fixeds4})
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo bw32cl_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
jname() { echo bw32j0_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
state() { tail -n 1 $O/logs/train_$(fname $1).out 2>/dev/null; }
mkdir -p $O/logs $O/claims $O/runs

train_node() {   # 4 chains, one per GPU (bulk stages skipped: J0's bulks are copied in)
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
        salloc -A m5099_g -C gpu -q interactive -N $2 --gpus-per-node 4 -t $3 -J bfd_clfix4_$1 \
            srun -N $2 -n $2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" $4 > $O/logs/salloc_$1.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$1.out || return; sleep 300
    done
}

preflight() {   # login node, no allocation: inputs present, code is the order2 + split-clip tree
    local ok=1 i f t
    for i in 0 1 2 3; do t=${SETS[$i]%:*}
        for f in $F/bulk_base_$(jname $i).eqx $F/bulk_$(jname $i).eqx $D/moments_bulgedisc_g2_$t.fits \
                 $D/copies_bulgedisc_g2_${t}_tn15c.fits $D/noiseG_bulgedisc_g2_$t.npz; do
            [ -f $f ] || { echo "MISSING $f"; ok=0; }
        done
    done
    for p in "${POPS[@]}"; do   # fixeds7g05 = the fixeds7 files' +-0.05 arms
        ls $D/targets_bdg2w_*_1m_desv_${p%g05}.fits > /dev/null 2>&1 || { echo "MISSING targets for $p"; ok=0; }
    done
    ( cd $REPO && JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python -c "import bias; m = [p for p in '${POPS[*]}'.split() if 'bulgedisc_g2w_1m_desv_' + p not in bias.CATALOGS]; assert not m, m" ) \
        || { echo "bias.py population table incomplete"; ok=0; }
    [ -f $D/copy_label_K_exact.npz ] || { echo "MISSING $D/copy_label_K_exact.npz"; ok=0; }
    grep -q '"${CLC=1}"' $REPO/dev/nersc/train_chain.sh && grep -q '"${NOCG=}"' $REPO/dev/nersc/train_chain.sh \
        && grep -q '"${E0=2}"' $REPO/dev/nersc/train_chain.sh && grep -q "def exact" $REPO/dev/copy_label_corr.py \
        && grep -q "copy-label-corr" $REPO/centroid.py && grep -q 'SEL_LIKELIHOOD = "conditional"' $REPO/bias.py \
        && [ -f $REPO/dev/multi_solve.py ] && grep -q 'MS:-1' $REPO/dev/nersc/full1m.sbatch \
        || { echo "REPO $REPO is not the clfix tree"; ok=0; }
    ( cd $REPO && ~/.conda/envs/bfd_cnf/bin/python -c "import centroid, models.shear" ) || { echo "REPO import FAILED"; ok=0; }
    [ $ok = 1 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; return 1; }
}

case $1 in
_train) train_node ;;
_solve) solve_node ;;
preflight) preflight ;;
*) echo "[clfix4] start $(date)"; preflight || exit 1
   for i in 0 1 2 3; do for e in eqx eqx.json; do for st in bulk_base bulk; do
       a=$F/${st}_$(jname $i).$e; z=$F/${st}_$(fname $i).$e
       [ -f $z ] || cp -p $a $z || { echo "[clfix4] no $a"; exit 1; }
   done; done; done
   for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" || { alloc train 1 04:00:00 _train; break; }; done
   echo "[clfix4] training ended $(date)"
   for i in 0 1 2 3; do echo "  $(fname $i): $(state $i)"
       grep -h " bulk:\| shear:\| centroid:\|FAILED\|reported" $O/logs/train_$(fname $i).out | cut -c1-260 | sed 's/^/    /'; done
   export TR=$(for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" && printf '%s ' $i; done)
   n=$(wc -w <<< "$TR"); [ $n = 0 ] && { echo "[clfix4] no flow trained"; exit 1; }
   echo "[clfix4] solves: flows $TR on $n nodes, pops ${POPS[*]} $(date)"
   alloc solve_${POPS[0]} $n 03:00:00 _solve
   grep "node " $O/logs/salloc_solve_${POPS[0]}.out; echo "[clfix4] DONE $(date)" ;;
esac
