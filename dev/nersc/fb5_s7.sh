#!/bin/bash
# 2026-12-17: rerun fb5's s7 chain (its shear stage went NaN at step ~62.5k: one non-finite step, no guard; the replay
#   on the same GPU type converged, 75k steps) with the train_loop.guard (optax.apply_if_finite: a non-finite step is
#   skipped, a finite one is untouched; > SKIP_BUDGET skips fails the stage) and the GLS heads' log-precision logged at
#   every val check.  The bulk is fb5's own (kept: train_chain skips existing files); shear + centroid retrain.  One GPU
#   (shared_interactive), fb5's exact environment, appending to fb5's s7 log; then fb5_solve.sh run (fold gate, solves
#   if all 4 pass, ch3 analysis).
# PRE-AGREED (before the run): report the guard's skip count (0 expected; > 10 fails the stage) and the GLS
#   log-precision trajectory (sets a future cap); the chain gates and fb5's fold gate / solve rules are unchanged.
# Usage (login node): nohup setsid bash dev/nersc/fb5_s7.sh > $SCRATCH/bfd_cnf_desv/fb5/s7.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; O=$B/fb5; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 MIX=1 SO=1 AF=1 MB=0 FW=10 FN=13.94; unset BFD_WEIGHT BFD_KDERIVS
r=bw32fn_bdg2w_s7
grep -q 'def guard' $REPO/train_loop.py && grep -q 'train_loop.guard' $REPO/shear.py || { echo "[fb5_s7] REPO lacks the guard"; exit 1; }
[ -f $B/flows/bulk_$r.eqx ] || { echo "[fb5_s7] bulk_$r missing"; exit 1; }
rm -f $B/flows/shear_$r.eqx $B/flows/shear_$r.eqx.json   # none expected (the failed stage wrote nothing)
echo "[fb5_s7] start $(date)"; echo "=== RERUN with train_loop.guard $(date)" >> $O/logs/train_$r.out
unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
for t in $(seq 36); do
    salloc -A m5099_g -C gpu -q shared_interactive -N 1 --gpus 1 -c 32 -t 03:00:00 -J bfd_fb5_s7 \
        srun -N 1 -n 1 --gpus 1 -c 32 env SEED=7 TPOP=bulgedisc_g2 DT=bdg2w CT=tn15c R=$r SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits \
        bash $REPO/dev/nersc/train_chain.sh >> $O/logs/train_$r.out 2> $O/logs/salloc_s7.err
    grep -q "salloc: error" $O/logs/salloc_s7.err || break; sleep 300
done
echo "[fb5_s7] chain: $(tail -n 1 $O/logs/train_$r.out) $(date)"
tail -n 1 $O/logs/train_$r.out | grep -q "CHAIN DONE" || { echo "[fb5_s7] FAILED"; exit 1; }
cd $REPO && bash dev/nersc/fb5_solve.sh run > $O/solve.out 2>&1
echo "[fb5_s7] solve phase: $(tail -n 1 $O/solve.out)"
