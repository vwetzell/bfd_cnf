#!/bin/bash
#SBATCH -A m5099_g
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --gpus-per-node 4
#SBATCH -t 01:30:00
#SBATCH -J bfd_full1m
#SBATCH -o /pscratch/sd/v/vwetzell/bfd_cnf_desv/full1m_%j.out
# 2026-10-16: the full 1M desv catalog through the bw32 flow, x6rA recipe, no zero arm.
#   1. 4 GPUs x 250k-target shards at --batch-budget $BB, default 229376 (dev/multi_gpu.sh, draw seeds 1001-1004)
#      229376 since 2026-11-06: 458752 (J0's) OOMs order2 (--adapter-order2) flows -- jit_one's Taylor-peel temp is ~52 KB per
#      target-draw, 22 GiB at 458752 on top of ~18 GB resident.  Changes the draw partition (seed per batch), not the estimate.
#   2. merge the shard PQRs (dev/merge_pqr.py)
#   3. re-solves on the merged PQR, spread over the 4 GPUs: full90k (window Mf 2200-90000,
#      Mr/Mf 2.2-3.5) at selection seeds 0-3, then sel20k (2200-20000) and cv6win (3000-20000, 2.2-3.2)
# Submit from ~/git_repos/bfd_cnf:  sbatch dev/nersc/full1m.sbatch
# RESOLVE=1 R=<run dir>: skip 1-2 and the full90k wave, redo sel20k/cv6win on the saved merged PQR
#   plus a full90k sd0 repeat (must reproduce the first wave's m1).
#   SOLVES="name:seed:size_lo:size_hi:flux_lo:flux_hi[:--flag=value] ...": extra solves (with RESOLVE=1: only those).
# POP=<bias.py population> TAG=<run-dir tag>: another target catalog (default the desv 1M, tag bw32).
# FLOW=<eqx> TD=<template catalog, --train-data> NOISEG=<G.npz>: the flow (required) / bias.py's per-pop / none.
# EXTRA="<flags>": more bias.py flags for the shards AND the re-solves.
# NOISEG unset or empty: no --template-noise-g kernel (2026-10-25: D1, the template-noise shear counted twice).
# 2026-10-27: re-solves share selection terms through --sel-cache $SELCACHE (default $S/sel_cache), keyed by a hash of every
#   input (flow file, draws, conditions, window, ...): a flow's solves of further realisations skip the selection-term pass.
# Solves start 20 s apart: two re-solve-only runs lost 2 of 3 simultaneous starts to a Bus error.
# 2026-11-06 (RESULTS 5.21): the settled solve settings are the default here AND in dev/multi_gpu.sh (the shards):
#   --deconvolve-sigmax always; NO --template-noise-g unless NOISEG=<G.npz> is set (D1: template noise counted twice);
#   the selection likelihood is bias.py's default (conditional; SELLIK=binomial overrides -- the binomial version is also
#   rebuilt offline from the saved PQR by dev/resolve_conditional.py and the final analyses); POP and FLOW are required (the old bw32 defaults were stale); the
#   point-source chart constants of every current catalog are exported unless set.
cd ${REPO:-~/git_repos/bfd_cnf}   # REPO: another checkout (the final validation runs from ~/git_repos/bfd_cnf_final)
: "${POP:?set POP, the bias.py population}" "${FLOW:?set FLOW, the centroid .eqx}"
export BFD_POINT_SOURCE=${BFD_POINT_SOURCE:-3.901137} BFD_POINT_SOURCE_MC=${BFD_POINT_SOURCE_MC:-7.100407}
S=$SCRATCH/bfd_cnf_desv; export POP; R=${R:-$S/full1m_${TAG:-bw32}_$SLURM_JOB_ID}; mkdir -p $R
export PY=~/.conda/envs/bfd_cnf/bin/python DATA=$S/data FLOW
export NOISEG TD
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
NT=1000000; PQR=$R/desv_tnc15c_bw32_1m.npz
if [ -z "$RESOLVE" ]; then
echo "=== 1: shards $(date)"
N=$NT BB=${BB:-229376} OUT=$R/shards NGPU=4 SELCACHE=${SELCACHE:-$S/sel_cache} bash dev/multi_gpu.sh || { echo "SHARDS FAILED"; exit 1; }
echo "=== 2: merge $(date)"
$PY dev/merge_pqr.py $PQR $R/shards/shard{0,1,2,3}.npz || { echo "MERGE FAILED"; exit 1; }
fi
echo "=== 3: re-solves $R $(date)"
BF=(--pop $POP --data-dir $DATA --flow $FLOW --samples 8192 --alpha 0.5 --chunk 4096
  --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
  --window-jacobian full --window-taper 0.05 150 --deconvolve-templates --deconvolve-sigmax ${SELLIK:+--selection-likelihood $SELLIK}
  ${NOISEG:+--template-noise-g $NOISEG} ${TD:+--train-data $TD} --template-cut 1200 1.5
  --n-targets $NT --load-pqr $PQR --sel-cache ${SELCACHE:-$S/sel_cache})
solve() {   # gpu name seed size_lo size_hi flux_lo flux_hi [extra flag, e.g. --window-fd=0.0025]
    CUDA_VISIBLE_DEVICES=$1 $PY -u bias.py "${BF[@]}" $EXTRA --seed $3 --window-size $4 $5 --window-flux $6 $7 ${8:-} \
        > $R/solve_$2.log 2>&1 &
    sleep 20
}
# 2026-11-08: MS=1 (default) runs the re-solves as 4 dev/multi_solve.py processes, one per GPU, each looping over its
#   share of the specs in ONE process (the per-process startup was ~90 s a solve against seconds of solving: ~15 min a
#   node per population on selection-cache hits).  Same specs, same per-solve logs.  MS=0: the old one process per solve.
SPECS=()
if [ -z "$RESOLVE" ]; then
    SPECS+=(full90k_sd0:0:2.2:3.5:2200:90000 full90k_sd1:1:2.2:3.5:2200:90000 full90k_sd2:2:2.2:3.5:2200:90000
            full90k_sd3:3:2.2:3.5:2200:90000 sel20k_sd0:0:2.2:3.5:2200:20000 cv6win_sd0:0:2.2:3.2:3000:20000)
elif [ -z "$SOLVES" ]; then
    SPECS+=(full90k_sd0_repeat:0:2.2:3.5:2200:90000 sel20k_sd0:0:2.2:3.5:2200:20000 cv6win_sd0:0:2.2:3.2:3000:20000)
fi
SPECS+=($SOLVES)
if [ "${MS:-1}" = 1 ]; then
    for g in 0 1 2 3; do
        mine=(); for ((j = g; j < ${#SPECS[@]}; j += 4)); do mine+=(${SPECS[$j]}); done
        [ ${#mine[@]} = 0 ] && continue
        CUDA_VISIBLE_DEVICES=$g $PY -u dev/multi_solve.py $R "${mine[@]}" -- "${BF[@]}" $EXTRA > $R/multi_solve_gpu$g.log 2>&1 &
        sleep 20
    done; wait
else
    k=0
    for spec in "${SPECS[@]}"; do
        IFS=: read -r n sd a b c d e <<< "$spec"
        solve $((k % 4)) $n $sd $a $b $c $d $e; k=$((k + 1)); [ $((k % 4)) = 0 ] && wait
    done; wait
fi
for f in $R/solve_*.log; do
    echo "--- ${f##*/solve_}: $(grep -E 'top draw|traceless|WARNING|windowed, (un)?corrected' $f | tr -s ' ' | tr '\n' '|')"
done
echo "=== FULL1M DONE $(date)"
