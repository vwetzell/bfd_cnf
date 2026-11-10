#!/bin/zsh
# 2026-10-17: closed-loop desv (dev/closed_loop_desv.py, bw32 flow as truth) through the production bias flags on
# the local GPU: full1m integration at --batch-budget 65536 (window full90k, selection seed 0, --save-pqr), then
# re-solves on that PQR for the size-ceiling / flux-floor scan, strictly serial.  Compare with the real desv
# scan (pqr/nersc/solve_*.log) by the paired window-difference bootstrap.
# Usage: zsh dev/closed_desv_local.sh > logs/desv/closed_local.log 2>&1
# Other target sets through the same flags: POP=<catalog key> TAG=<name> (logs/desv/TAG, pqr/TAG); other flows:
# FLOW=<eqx> TD=<template catalog for --train-data> NOISEG=<G.npz>.
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${TAG:-closed}; L=logs/desv/$T; P=pqr/$T/desv_${T}_bw32_1m.npz; mkdir -p $L pqr/$T
ollama_off() { for m in $(ollama ps 2>/dev/null | awk 'NR > 1 {print $1}'); do ollama stop $m >/dev/null 2>&1; done; }
( while kill -0 $$ 2>/dev/null; do ollama_off; sleep 30; done ) &
BF=(--pop ${POP:-bulgedisc_g2n_1m_desv_closed} --flow ${FLOW:-flows/desm/centroid_tnc15c_bw32.eqx} --samples 8192 --alpha 0.5
  --chunk 4096 --batch-budget 65536 --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0
  --g 0.02 --window-fd 0.005 --window-jacobian full --window-taper 0.05 150 --deconvolve-templates
  --template-noise-g ${NOISEG:-../bfd_cnf_imsims/data/noiseG_bulgedisc_g2_bdg2d.npz} ${TD:+--train-data} $TD --template-cut 1200 1.5 --n-targets 1000000)
rep() { grep -E 'top draw|traceless|windowed, (un)?corrected' $1 | tr -s ' ' | tr '\n' '|'; }
echo "=== integrate $(date)"
[ -f $P ] || python -u bias.py $BF --seed 0 --window-size 2.2 3.5 --window-flux 2200 90000 --save-pqr $P \
    > $L/solve_full90k_sd0.log 2>&1 || { echo "INTEGRATION FAILED $(date)"; exit 1; }
echo "full90k_sd0: $(rep $L/solve_full90k_sd0.log)"
for spec in "sel20k_sd0:2.2:3.5:2200:20000" "sz34_sd0:2.2:3.4:2200:20000" "sz33_sd0:2.2:3.3:2200:20000" \
            "sz32_sd0:2.2:3.2:2200:20000" "sz31_sd0:2.2:3.1:2200:20000" "sz30_sd0:2.2:3.0:2200:20000" \
            "fl3k_sd0:2.2:3.5:3000:20000" "cv6win_sd0:2.2:3.2:3000:20000"; do
    IFS=: read -r n a b c d <<< "$spec"
    python -u bias.py $BF --seed 0 --window-size $a $b --window-flux $c $d --load-pqr $P > $L/solve_$n.log 2>&1 \
        || { echo "RESOLVE $n FAILED $(date)"; exit 1; }
    echo "$n: $(rep $L/solve_$n.log)"
done
echo "=== ${(U)T} DONE $(date)"
