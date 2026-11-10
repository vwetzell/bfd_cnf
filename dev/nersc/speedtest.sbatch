#!/bin/bash
#SBATCH -A m5099_g
#SBATCH -C gpu&hbm40g
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --gpus-per-node 4
#SBATCH -t 00:30:00
#SBATCH -J bfd_speedtest
#SBATCH -o /pscratch/sd/v/vwetzell/bfd_cnf_desv/speedtest_%j.out
# 2026-10-16: bw32 bias.py throughput on one Perlmutter A100-40GB node.
#   A: --batch-budget sweep, one budget per GPU at once, the same first 10k desv targets, default seeds
#      (the 65536 run reproduces the local logs/desv/bsweep_bw32_fast/bb_65536.log).
#   B: all 4 GPUs at the fastest budget from A, 40k targets (10k per GPU) via dev/multi_gpu.sh.
# Env overrides: BBS (4 budgets, one per GPU), NT (targets in A, 10000), PHASE_B (1; 0 skips B).
# Submit from ~/git_repos/bfd_cnf:  sbatch [--export=ALL,BBS="...",NT=20000,PHASE_B=0] dev/nersc/speedtest.sbatch
cd ~/git_repos/bfd_cnf
S=$SCRATCH/bfd_cnf_desv; OUT=$S/speedtest_$SLURM_JOB_ID; mkdir -p $OUT/A
export PY=~/.conda/envs/bfd_cnf/bin/python DATA=$S/data FLOW=$S/flows/centroid_tnc15c_bw32.eqx
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
echo "=== A: budget sweep $(date)"
BBS=(${BBS:-65536 131072 196608 262144}); pids=(); smis=()
for k in 0 1 2 3; do
    bb=${BBS[$k]}
    nvidia-smi -i $k --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $OUT/A/mem_$bb.txt &
    smis+=($!)
    # one budget per GPU: multi_gpu.sh with NGPU=1 on device k, offset 0, default draw seed
    ( export CUDA_VISIBLE_DEVICES=$k
      $PY -u bias.py --pop bulgedisc_g2n_1m_desv --data-dir $DATA --flow $FLOW --samples 8192 --alpha 0.5 --chunk 4096 \
        --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005 \
        --window-jacobian full --window-taper 0.05 150 --deconvolve-templates \
        --template-noise-g $DATA/noiseG_bulgedisc_g2_bdg2d.npz --template-cut 1200 1.5 \
        --window-size 2.2 3.5 --window-flux 2200 90000 --batch-budget $bb --n-targets ${NT:-10000} 2>&1 \
        | while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done > $OUT/A/bb_$bb.log ) &
    pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
kill "${smis[@]}" 2>/dev/null; wait "${smis[@]}" 2>/dev/null
for bb in "${BBS[@]}"; do
    echo "bb $bb: peak $(sort -n $OUT/A/mem_$bb.txt | tail -1) MiB, OOM lines $(grep -ciE 'RESOURCE_EXHAUSTED|out of memory' $OUT/A/bb_$bb.log); $(grep -E 'windowed, corrected' $OUT/A/bb_$bb.log | tr -s ' ' | cut -d' ' -f2-12)"
done
$PY dev/batch_sweep_summary.py "$OUT/A/bb_*.log" | tee $OUT/A/summary.txt
best=$(awk '{for (i = 1; i <= NF; i++) if ($i == "target-arms/s") print $(i - 1), $3}' $OUT/A/summary.txt | sort -gr | head -1 | awk '{print $2}')
[ "${PHASE_B:-1}" = 0 ] && { echo "=== SPEEDTEST DONE (A only) $(date)"; exit 0; }
echo "=== B: 4 GPUs at budget ${best:-65536} $(date)"
N=40000 BB=${best:-65536} OUT=$OUT/B NGPU=4 bash dev/multi_gpu.sh
echo "=== SPEEDTEST DONE $(date)"
