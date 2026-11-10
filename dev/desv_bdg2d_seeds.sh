#!/bin/zsh
# 2026-10-21 (user): re-validate at DES TEMPLATE depth.  The 2026-10-20 headline (bw32nc, 3 seeds) used bdg2n templates
# (noise 0.093, sigma_Mf 9.3, fixed); real DES deep-field templates are ~6.6x noisier.  Here the bw32nc recipe verbatim
# (current Mc chart, bulk width 32, shear --deriv-weight 1e4, centroid --g-resp-grid --adapter, censored cut 1200 1.5)
# on the DES-depth templates bdg2d (noise 0.611, sigma_Mf 60.9, +/-9% varobs) and their culled copies tn15c, seeds
# 6/7/8 (r = bw32dc_s$s), each through desv_fixed and desv_psfy6 (1M, seed 3) with bdg2d's noise G -- the same
# targets as the bw32nc table.  Local, strictly serial.  Existing bdg2d files predate today's ../bfd weightfunction
# edit, so they match the targets' c3 = 0.012604 window (nothing is re-rendered here).
# Usage: zsh dev/desv_bdg2d_seeds.sh > logs/desv/bdg2d_seeds.log 2>&1
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset BFD_WEIGHT BFD_POINT_SOURCE BFD_KDERIVS
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; F=flows/desm; SM=1.5; CUT=(--template-cut 1200 1.5)
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2d.fits; C=$D/copies_${POP}_bdg2d_tn15c.fits; G=$D/noiseG_${POP}_bdg2d.npz
SX=$D/targets_bdg2_g0_1m_desv.fits
ollama_off() { for m in $(ollama ps 2>/dev/null | awk 'NR > 1 {print $1}'); do ollama stop $m >/dev/null 2>&1; done; }
( while kill -0 $$ 2>/dev/null; do ollama_off; sleep 30; done ) &
die() { echo "$1 FAILED $(date)"; exit 1; }
gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $L/tail_gate.log | grep -q PASS; }
bias1m() {  # tag pop flow
    POP=$2 TAG=$1 FLOW=$3 TD=$M NOISEG=$G zsh dev/closed_desv_local.sh > $L/bias_$1.log 2>&1 || die "bias $1"
    grep -E "^(full90k|sel20k|cv6win)" $L/bias_$1.log
}
for s in 6 7 8; do
    r=bw32dc_s$s; cf=$F/centroid_tnc15c_$r.eqx; cl=$L/centroid_tnc15c_$r.log
    echo "=== chain $r $(date)"
    [ -f $F/bulk_base_$r.eqx ] || python -u bulk.py train --data $M --flow $F/bulk_base_$r.eqx --converge $CUT \
        --batch 16384 --lr 3e-3 --tail-weight 1.0 --ema 0.9995 --seed $s > $L/bulk_base_$r.log 2>&1 || die bulk_base_$r
    gate bulk $F/bulk_base_$r.eqx || echo "bulk_base_$r tail gate FAIL (chart constants only; continuing as x6r)"
    [ -f $F/bulk_$r.eqx ] || { python -u bulk.py train --data $M --flow $F/bulk_$r.eqx --chart-from $F/bulk_base_$r.eqx $CUT \
        --jac-weight 5.0 --tail-weight 1.0 --converge --batch 16384 --lr 3e-3 --ema 0.9995 --seed $s --bulk-width 32 \
        > $L/bulk_$r.log 2>&1 && gate bulk $F/bulk_$r.eqx; } || die bulk_$r
    echo "$r bulk: $(grep -h 'CONVERGED\|kept rows\|net sizes' $L/bulk_base_$r.log $L/bulk_$r.log | tr '\n' ' ') $(date)"
    [ -f $F/shear_$r.eqx ] || { python -u shear.py train --data $M --flow $F/shear_$r.eqx --init $F/bulk_$r.eqx $CUT \
        --jac-weight 5.0 --deriv-weight 1e4 --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s > $L/shear_$r.log 2>&1 \
        && gate shear $F/shear_$r.eqx; } || die shear_$r
    echo "$r shear: $(grep -h 'CONVERGED\|^val nll\|net sizes' $L/shear_$r.log | tr '\n' ' ') $(date)"
    if [ ! -f $cf ]; then
        cfail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; die "centroid_tnc15c_$r $1"; }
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
    echo "=== bias $r $(date)"
    bias1m fixed_$r bulgedisc_g2n_1m_desv_fixed $cf
    bias1m psfy6_$r bulgedisc_g2n_1m_desv_psfy6 $cf
done
echo "=== BDG2D SEEDS DONE $(date)"
