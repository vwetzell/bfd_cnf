#!/bin/bash
# 2026-11-06 (RESULTS 5.21): selection terms for two split windows, small32 (Mr/Mf 2.2-3.2 x Mf 2200-20000) and faint3k (Mr/Mf 2.2-3.5 x Mf 3000-20000), seeds 0-3, on the 4 a2s2x4 flows: which strip (Mr/Mf 3.2-3.5 or Mf 2200-3000) carries cv6win - sel20k = -1.15 +- 0.35.
#   Re-solves only (RESOLVE=1) on fixed's saved PQR, one flow per node, 4 GPUs x 8 solves.  The terms depend only on the
#   flow, draws and window (not the targets; fixeds4's sd0 solves were cache hits of fixed's), so fixeds4 reuses them
#   offline: SEL16=1 SPLIT=1 python dev/a2s2x4_tests.py win.  User asked for this run 2026-11-06.  ~4 nodes x ~10 min.
# Usage (login node): nohup setsid bash ~/git_repos/bfd_cnf_si/dev/nersc/a2s2x4_split.sh > $SCRATCH/bfd_cnf_desv/a2s2x4/split.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/a2s2x4; export REPO=~/git_repos/bfd_cnf_si
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w:7 bdg2w20:8 bdg2w21:9 bdg2w22:10)
fname() { echo bw32o2_${SETS[$1]%:*}_s${SETS[$1]#*:}; }

node() {   # node k: flow k, 15 seeds x {sel20k, cv6win}, 4 at a time
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
    local k=$SLURM_NODEID r t out n
    r=$(fname $k); t=${SETS[$k]%:*}; out=$O/runs/$r/fixed
    cd $REPO
    echo "node $k: $r start $(date)"
    ( export POP=bulgedisc_g2w_1m_desv_fixed R=$out FLOW=$F/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$t.fits \
             EXTRA= RESOLVE=1
      export SOLVES="$(for x in 0 1 2 3; do printf 'small32_sd%d:%d:2.2:3.2:2200:20000 faint3k_sd%d:%d:2.2:3.5:3000:20000 ' $x $x $x $x; done)"
      bash $REPO/dev/nersc/full1m.sbatch ) > $O/logs/split_$r.out 2>&1
    n=$(cat $out/solve_small32_sd*.log $out/solve_faint3k_sd*.log | grep -c "windowed, corrected:")
    echo "node $k: $r $n/8 corrected lines $(date)"
}

case $1 in
_node) node ;;
*) echo "[split] start $(date)"; echo "$$ $(hostname)" > $O/split.pid
   for t in $(seq 36); do   # interactive allocation, retried every 5 min if refused
       salloc -A m5099_g -C gpu -q interactive -N 4 --gpus-per-node 4 -t 00:40:00 -J bfd_a2s2x4_split \
           srun -N 4 -n 4 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _node > $O/logs/salloc_split.out 2>&1
       grep -q "salloc: error" $O/logs/salloc_split.out || break; sleep 300
   done
   grep "node \|salloc: error" $O/logs/salloc_split.out; echo "[split] DONE $(date)" ;;
esac
