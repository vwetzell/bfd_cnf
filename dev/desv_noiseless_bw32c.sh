#!/bin/zsh
# 2026-10-19 (user: per-template Sigma_X marginalization with the current chart).  dev/desv_noiseless_bw32.sh verbatim
# (bdg2n templates, bdg2n_des15c copies, bw32: own chart base, bulk width 32, shear with --deriv-weight 1e4, centroid
# --g-resp-grid --adapter, seed 6, censored cut 1200 1.5) under the Mc Mf / Mr^2 chart slot (models.bijections.conc_slot)
# instead of Mc/Mr - Phi(Mr/Mf)/(Mr/Mf); r = bw32nc.  Stops after the centroid gates: the fixed-condition bias runs on
# Perlmutter (dev/nersc/full1m.sbatch, FLOW/TD/NOISEG as for bw32n), paired with logs/desv/fixed_bw32n.
# Usage: zsh dev/desv_noiseless_bw32c.sh > logs/desv/noiseless_bw32c.log 2>&1
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; F=flows/desm; SM=1.5; CUT=(--template-cut 1200 1.5); s=6; r=bw32nc
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2n.fits; C=$D/copies_${POP}_bdg2n_des15c.fits; SX=$D/targets_bdg2_g0_1m_desv.fits
G=$D/noiseG_${POP}_bdg2n.npz; cf=$F/centroid_n15c_$r.eqx; cl=$L/centroid_n15c_$r.log
ollama_off() { for m in $(ollama ps 2>/dev/null | awk 'NR > 1 {print $1}'); do ollama stop $m >/dev/null 2>&1; done; }
( while kill -0 $$ 2>/dev/null; do ollama_off; sleep 30; done ) &
gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $L/tail_gate.log | grep -q PASS; }
die() { echo "$1 FAILED $(date)"; exit 1; }
echo "=== noise G $(date)"
[ -f $G ] || python -u dev/noise_G.py $M $G 200000 2>&1 | grep -v Warning || die noise_G
[ -f $G ] || die noise_G
echo "=== bulk $(date)"
[ -f $F/bulk_base_$r.eqx ] || python -u bulk.py train --data $M --flow $F/bulk_base_$r.eqx --converge $CUT \
    --batch 16384 --lr 3e-3 --tail-weight 1.0 --ema 0.9995 --seed $s > $L/bulk_base_$r.log 2>&1 || die bulk_base_$r
gate bulk $F/bulk_base_$r.eqx || echo "bulk_base_$r tail gate FAIL (chart constants only; continuing as x6r)"
[ -f $F/bulk_$r.eqx ] || { python -u bulk.py train --data $M --flow $F/bulk_$r.eqx --chart-from $F/bulk_base_$r.eqx $CUT \
    --jac-weight 5.0 --tail-weight 1.0 --converge --batch 16384 --lr 3e-3 --ema 0.9995 --seed $s --bulk-width 32 \
    > $L/bulk_$r.log 2>&1 && gate bulk $F/bulk_$r.eqx; } || die bulk_$r
echo "$r bulk: $(grep -h 'CONVERGED\|kept rows\|net sizes' $L/bulk_base_$r.log $L/bulk_$r.log | tr '\n' ' ') $(date)"
[ -f $F/shear_$r.eqx ] || { python -u shear.py train --data $M --flow $F/shear_$r.eqx --init $F/bulk_$r.eqx $CUT --jac-weight 5.0 \
    --deriv-weight 1e4 --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s > $L/shear_$r.log 2>&1 \
    && gate shear $F/shear_$r.eqx; } || die shear_$r
echo "$r shear: $(grep -h 'CONVERGED\|^val nll\|net sizes' $L/shear_$r.log | tr '\n' ' ') $(date)"
cfail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; die "centroid_n15c_$r $1"; }
if [ ! -f $cf ]; then
    systemd-run --user --scope -q -p MemoryMax=48G -p MemorySwapMax=0 env \
        XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 XLA_FLAGS=--xla_gpu_enable_command_buffer= python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 400 --aniso-max 0.10 --scale-margin $SM --copies $C --train-data $M $CUT \
        --init $F/shear_$r.eqx --flow $cf --steps 200000 --batch 8192 --seed $s \
        --g-resp-weight 1.0 --g-resp-grid --adapter > $cl 2>&1 || cfail train
    gate centroid $cf || cfail "tail gate"
    er=$(awk '/ellipticity response/ {print $NF}' $cl | tail -1)
    awk -v x="$er" 'BEGIN {exit !(x > 0.97 && x < 1.03)}' || cfail "e-response gate (ratio $er)"
    python -u dev/eresp_scan.py $C $M $cf $CUT 2>&1 | grep -v -e Warning -e log_den > $L/eresp_scan_c_$r.log || cfail "Sigma_X scan gate"
    echo "$r centroid: e-resp $er; $(tail -1 $L/eresp_scan_c_$r.log); $(grep -h 'net sizes' $cl) $(date)"
fi
