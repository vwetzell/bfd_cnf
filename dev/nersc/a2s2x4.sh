#!/bin/bash
# 2026-11-06 (FINAL_VALIDATION_RESULTS.md 5.21): 4-seed run of the A2s2 recipe -- J0's bulks (copied, BJW=0 MB S0T), then
#   shear GLS GLS2 SPLIT (--shear-split 1) and centroid CV NOCG G2=1 O2 (--adapter-order2 1, net2 on its own clip via
#   centroid._order2_split_opt), every other flag as J0.  NO --sx-scale-inv (withdrawn 11-05: noisy labels break the Sigma_X
#   scaling).  Selection likelihood: bias.py's default, CONDITIONAL (11-06); the binomial numbers that pair with J0 are
#   rebuilt offline from the same saved PQRs (dev/resolve_conditional.py prints both; final_analysis_j0.py is binomial).  Flows bw32o2_<set>_s<seed> on J0's template sets and seeds, so every solve pairs with J0's on the same
#   targets.  Stage 1 (default RUN_POPS): fixed, fixeds4 -- 8 solves (closednw2 dropped 11-06: its truth reference is itself
#   off, generator test 11-05).  The recipe and solve settings are train_chain.sh's / full1m.sbatch's DEFAULTS (11-06), not
#   repeated here; each chain log's first line 'recipe ...' records what it resolved to.  Stage 2 (optional; local A2s
#   alpha 3.06 vs J0 2.95 +- 0.18 on 11-06, so not needed by the pre-agreed rule): RUN_POPS="fixeds7 fixeds7g05" -- 8 solves.  Then gls4/ana/final_analysis_j0.py with
#   FINAL_FV=$S/a2s2x4 FINAL_FLOWS="bw32o2_...".  Account m5099_g.  Code ~/git_repos/bfd_cnf_si (rsync of the local tree).
#   Estimated: training ~1.5 node-h (4 chains on one node), stage 1 ~4.7 node-h, stage 2 ~5 node-h (J0's rates).
# Usage (login node, ONLY with the user's explicit OK): nohup setsid bash a2s2x4.sh > $SCRATCH/bfd_cnf_desv/a2s2x4/a2s2x4.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/a2s2x4; export REPO=~/git_repos/bfd_cnf_si
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10); POPS=(${RUN_POPS:-fixed fixeds4})
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
fname() { echo bw32o2_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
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
        salloc -A m5099_g -C gpu -q interactive -N $2 --gpus-per-node 4 -t $3 -J bfd_a2s2x4_$1 \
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
    for p in closednw2 fixed fixeds4 fixeds7; do   # fixeds7g05 = the fixeds7 files' +-0.05 arms
        ls $D/targets_bdg2w_*_1m_desv_$p.fits > /dev/null 2>&1 || { echo "MISSING targets for $p"; ok=0; }
    done
    ( cd $REPO && JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python -c "import bias; m = [p for p in 'closednw2 fixed fixeds4 fixeds7 fixeds7g05'.split() if 'bulgedisc_g2w_1m_desv_' + p not in bias.CATALOGS]; assert not m, m" ) \
        || { echo "bias.py population table incomplete"; ok=0; }
    grep -q "selection-likelihood" $REPO/bias.py && grep -q "_order2_split_opt" $REPO/centroid.py && grep -q '"${O2=1}"' $REPO/dev/nersc/train_chain.sh \
        && grep -q 'deconvolve-sigmax ${SELLIK:+' $REPO/dev/nersc/full1m.sbatch && grep -q 'SEL_LIKELIHOOD = "conditional"' $REPO/bias.py && grep -q 'deconvolve-sigmax' $REPO/dev/multi_gpu.sh \
        || { echo "REPO $REPO is not the order2 + split-clip tree"; ok=0; }
    ( cd $REPO && ~/.conda/envs/bfd_cnf/bin/python -c "import centroid; assert hasattr(centroid, '_order2_split_opt')" ) || { echo "REPO import FAILED"; ok=0; }
    [ $ok = 1 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; return 1; }
}

case $1 in
_train) train_node ;;
_solve) solve_node ;;
preflight) preflight ;;
*) echo "[a2s2x4] start $(date)"; preflight || exit 1
   for i in 0 1 2 3; do for e in eqx eqx.json; do for st in bulk_base bulk; do
       a=$F/${st}_$(jname $i).$e; z=$F/${st}_$(fname $i).$e
       [ -f $z ] || cp -p $a $z || { echo "[a2s2x4] no $a"; exit 1; }
   done; done; done
   for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" || { alloc train 1 04:00:00 _train; break; }; done
   echo "[a2s2x4] training ended $(date)"
   for i in 0 1 2 3; do echo "  $(fname $i): $(state $i)"
       grep -h " bulk:\| shear:\| centroid:\|FAILED\|reported" $O/logs/train_$(fname $i).out | cut -c1-260 | sed 's/^/    /'; done
   export TR=$(for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" && printf '%s ' $i; done)
   n=$(wc -w <<< "$TR"); [ $n = 0 ] && { echo "[a2s2x4] no flow trained"; exit 1; }
   echo "[a2s2x4] solves: flows $TR on $n nodes, pops ${POPS[*]} $(date)"
   alloc solve_${POPS[0]} $n 03:00:00 _solve
   grep "node " $O/logs/salloc_solve_${POPS[0]}.out; echo "[a2s2x4] DONE $(date)" ;;
esac
