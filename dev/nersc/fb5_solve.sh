#!/bin/bash
# 2026-12-17 (user: "run the solve straight away if everything passes"): fb5's gate + solves + analysis, after fb5.sh train.
#   1. GATE: all 4 chains CHAIN DONE, and dev/fold_check.py PASS on each shear-stage flow at the fixed targets' observed
#      moments (both arms; non-finite log P counted above the template cut only).  Any failure -> stop, no solves.
#   2. SOLVES: as mx4af (full1m.sbatch per flow and pop: full90k sd0-15, sel20k, cv6win) PLUS the S/N bins sn1-3 at sd0-3
#      (sn_af.sh's windows) in the same call; pops fixed fixeds4 | fixeds7 fixeds7g05, one node per flow.
#   3. ANALYSIS: dev/final_analysis_ch3.py MODE=main NO_PSFY6=1 on the 4 flows -> $O/ch3_numbers_fb5_round.{json,log}.
# Usage (login node): nohup setsid bash dev/nersc/fb5_solve.sh run > $SCRATCH/bfd_cnf_desv/fb5/solve.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/fb5; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10)
fname() { echo bw32fn_${SETS[$1]%:*}_s${SETS[$1]#*:}; }
state() { tail -n 1 $O/logs/train_$(fname $1).out 2>/dev/null; }
NSOLVE=30   # 18 (full90k sd0-15, sel20k, cv6win) + 12 (sn1-3 x sd0-3)
mkdir -p $O/logs $O/claims $O/runs

fold_node() {   # one flow per GPU
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false
    cd $REPO; local i t pids=()
    for i in 0 1 2 3; do t=${SETS[$i]%:*}
        CUDA_VISIBLE_DEVICES=$i python -u dev/fold_check.py $F/shear_$(fname $i).eqx $D/moments_bulgedisc_g2_$t.fits \
            $D/targets_bdg2w_g1p02_1m_desv_fixed.fits $D/targets_bdg2w_g1m02_1m_desv_fixed.fits > $O/logs/fold_$(fname $i).log 2>&1 &
        pids+=($!)
    done
    wait "${pids[@]}"
}

solve_node() {   # node j: flow j, POPS in order (first item fills the flow's selection cache)
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
    local k=$SLURM_NODEID r t p out x nm
    r=$(fname $k); t=${SETS[$k]%:*}
    cd $REPO
    for p in $RUN_POPS; do
        [ -f $O/claims/${r}__$p.done ] && continue
        echo "node $k: $r $p start $(date)"; out=$O/runs/$r/$p; rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$F/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$t.fits EXTRA=
          [[ $p == *g05 ]] && EXTRA+=" --g 0.05"
          export SOLVES="$(for x in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $x $x; done
                           for nm in sn1:2200:4704 sn2:4704:14111 sn3:14111:90000; do for x in 0 1 2 3; do
                               printf '%s_sd%d:%d:2.2:3.5:%s:%s ' ${nm%%:*} $x $x $(cut -d: -f2 <<< $nm) $(cut -d: -f3 <<< $nm); done; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $O/logs/${r}__$p.out 2>&1
        if grep -q "FULL1M DONE" $O/logs/${r}__$p.out && [ $(cat $out/solve_*.log | grep -c "windowed, corrected:") = $NSOLVE ]; then
            touch $O/claims/${r}__$p.done; echo "node $k: $r $p SOLVED $(date)"
        else
            echo "node $k: $r $p SOLVE FAILED $(date)"
        fi
    done
}

alloc() {   # name nodes walltime subcommand: interactive GPU allocation, retried every 5 min if refused (up to 6 h)
    local t
    for t in $(seq 72); do
        salloc -A m5099_g -C gpu -q interactive -N $2 --gpus-per-node 4 -t $3 -J bfd_fb5_$1 \
            srun -N $2 -n $2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" $4 > $O/logs/salloc_$1.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$1.out || return; sleep 300
    done
}

case $1 in
_fold) fold_node ;;
_solve) solve_node ;;
run) echo "[fb5] solve phase start $(date)"
   for i in 0 1 2 3; do state $i | grep -q "CHAIN DONE" || { echo "[fb5] $(fname $i) not trained: $(state $i)"; echo "[fb5] GATE FAIL"; exit 1; }; done
   if [ "$(cat $O/logs/fold_*.log 2>/dev/null | grep -c 'fold gate.*PASS')" != 4 ]; then
       alloc fold 1 00:30:00 _fold
       for i in 0 1 2 3; do grep -h "fold gate" $O/logs/fold_$(fname $i).log || echo "  $(fname $i): no fold result"; done
       [ "$(cat $O/logs/fold_*.log | grep -c 'fold gate.*PASS')" = 4 ] || { echo "[fb5] GATE FAIL (fold)"; exit 1; }
   fi
   echo "[fb5] GATE PASS $(date)"
   for grp in "fixed fixeds4" "fixeds7 fixeds7g05"; do
       export RUN_POPS="$grp"; echo "[fb5] solves: pops $grp $(date)"
       alloc solve_${grp%% *} 4 04:00:00 _solve; grep "node " $O/logs/salloc_solve_${grp%% *}.out
   done
   nd=$(ls $O/claims/*.done 2>/dev/null | wc -l); echo "[fb5] $nd/16 solved"
   [ $nd = 16 ] || { echo "[fb5] SOLVE INCOMPLETE $(date)"; exit 1; }
   ( cd $REPO && export PATH=~/.conda/envs/bfd_cnf/bin:$PATH JAX_PLATFORMS=cpu NO_PSFY6=1 MODE=main OUT=$O/ch3_numbers_fb5_round.json \
       FLOWS="$(for i in 0 1 2 3; do printf '%s:%s ' $O $(fname $i); done)" && python -u dev/final_analysis_ch3.py ) \
       > $O/ch3_numbers_fb5_round.log 2>&1 && tail -n 40 $O/ch3_numbers_fb5_round.log || echo "[fb5] analysis FAILED"
   echo "[fb5] ALL DONE $(date)" ;;
esac
