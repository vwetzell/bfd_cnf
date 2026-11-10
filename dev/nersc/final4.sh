#!/bin/bash
# 2026-10-29: the final run (final_run.sh block A) repeated on fold-free flows with the monotone-NET spin-2 bend
# (bulk.py --mono-bend 1, models/bijections._MONO_J; FINAL_VALIDATION_RESULTS.md 5.11: local one-flow test passed).
# Code: frozen copy ~/git_repos/bfd_cnf_final4 = bfd_cnf_final3 + the monotone-net bijections.py/bulk.py/tests and
# shear.py's kept-rows val nll.  Flows bw32wgdn_<set>_s<6+k>; everything else under $SCRATCH/bfd_cnf_desv/final4.
#   1. training: fold_free.sh (ONE interactive GPU node, one chain per GPU, every train_chain.sh gate; re-allocates)
#   2. solves:   final_run.sh solveall (both interactive slots, 4 nodes each; only chains that reached CHAIN DONE --
#                a chain that fails a gate is not solved), 12 populations x full90k sd0-15, sel20k, cv6win.
# Usage (login node): nohup setsid bash ~/git_repos/bfd_cnf_final4/dev/nersc/final4.sh > $SCRATCH/bfd_cnf_desv/final4/final4.out 2>&1 < /dev/null &
export FV=$SCRATCH/bfd_cnf_desv/final4 REPO=~/git_repos/bfd_cnf_final4 PFX=bw32wgdn
mkdir -p $FV/logs
echo "[final4] train $(date)"
bash $REPO/dev/nersc/fold_free.sh > $FV/logs/fold_free.out 2>&1
cat $FV/logs/fold_free.out | tail -6
echo "[final4] solves $(date)"
bash $REPO/dev/nersc/final_run.sh solveall > $FV/logs/solveall.out 2>&1
tail -8 $FV/logs/solveall.out; echo "[final4] DONE $(date)"
