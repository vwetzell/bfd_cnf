#!/bin/bash
# 2026-10-16: run bias.py on NGPU GPUs of one node at once -- one independent process per GPU
# (CUDA_VISIBLE_DEVICES=k), each on its own --target-offset/--n-targets slice with its own --draw-seed
# (1001 + k; 1001 is the single-process default) so the shards never share random draws.
# Logs are timestamped per line (dev/batch_sweep_summary.py reads them); peak memory sampled per GPU.
# Env: PY FLOW DATA N (total targets) OFF (0) NGPU (4) BB (65536) OUT EXTRA (more bias.py flags)
#   NOISEG (--template-noise-g; unset/empty = none, the 2026-10-25 D1 fix) TD (--train-data, default bias.py's per-pop one)
#   POP (required) SELLIK (--selection-likelihood; default bias.py's, conditional).  2026-11-06: --deconvolve-sigmax always (settled).
# Usage: N=40000 BB=131072 OUT=logs/mg bash dev/multi_gpu.sh
# ponytail: each shard also recomputes the selection terms and its own N_ns slice; merging shard PQRs
# into one solve is a concatenate + --load-pqr step, to add when production needs it.
cd "$(dirname "$0")/.."
PY=${PY:-python}; NGPU=${NGPU:-4}; OFF=${OFF:-0}; BB=${BB:-65536}; OUT=${OUT:-logs/multi_gpu}
DATA=${DATA:-../bfd_cnf_imsims/data}
: "${N:?set N, the total number of targets}" "${POP:?set POP}" "${FLOW:?set FLOW}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$OUT"
NG=${NOISEG-}
BF=(--pop "$POP" --data-dir "$DATA" --flow "$FLOW" --samples 8192 --alpha 0.5 --chunk 4096
  --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
  --window-jacobian full --window-taper 0.05 150 --deconvolve-templates --deconvolve-sigmax
  ${SELLIK:+--selection-likelihood "$SELLIK"} ${NG:+--template-noise-g "$NG"} ${TD:+--train-data "$TD"} --template-cut 1200 1.5
  --window-size 2.2 3.5 --window-flux 2200 90000 --batch-budget "$BB" ${SELCACHE:+--sel-cache "$SELCACHE"})
per=$(( N / NGPU ))
stamp() { while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done; }
shard() {   # k: one shard; 2026-10-22 a shard died silently at startup (empty log, 3 nodes) -> record exit, retry once
    local k=$1 try st
    for try in 1 2; do
        CUDA_VISIBLE_DEVICES=$k $PY -u bias.py "${BF[@]}" $EXTRA --target-offset $(( OFF + k * per )) --n-targets $per \
            --draw-seed $(( 1001 + k )) --save-pqr "$OUT/shard${k}.npz" 2>&1 | stamp >> "$OUT/shard${k}_bb_${BB}.log"
        st=${PIPESTATUS[0]}
        echo "$(date +%s.%N) SHARD $k TRY $try EXIT $st" >> "$OUT/shard${k}_bb_${BB}.log"
        [ -f "$OUT/shard${k}.npz" ] && return 0
    done
    return 1
}
pids=(); smis=()
for (( k = 0; k < NGPU; k++ )); do
    nvidia-smi -i $k --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$OUT/mem_gpu$k.txt" &
    smis+=($!)
    : > "$OUT/shard${k}_bb_${BB}.log"
    shard $k &
    pids+=($!)
done
t0=$(date +%s)
for p in "${pids[@]}"; do wait $p; done
kill "${smis[@]}" 2>/dev/null; wait "${smis[@]}" 2>/dev/null
echo "== $NGPU shards x $per targets, budget $BB: wall $(( $(date +%s) - t0 )) s"
for (( k = 0; k < NGPU; k++ )); do
    echo "shard $k: peak $(sort -n "$OUT/mem_gpu$k.txt" | tail -1) MiB  $(grep -ciE 'RESOURCE_EXHAUSTED|out of memory' "$OUT/shard${k}_bb_${BB}.log") OOM lines"
done
$PY dev/batch_sweep_summary.py "$OUT/shard*_bb_${BB}.log" | tee "$OUT/summary.txt"
awk '{for (i = 1; i <= NF; i++) if ($i == "target-arms/s") s += $(i - 1)} END {printf "AGGREGATE %.1f target-arms/s over the node\n", s}' "$OUT/summary.txt"
