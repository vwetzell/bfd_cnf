#!/bin/zsh
# 2026-10-21 (user: test the k-space template derivatives, and the Harris flows' PSF leakage; Perlmutter down -> local).
# Strictly serial (imsims loads JAX: no CPU renders beside a GPU job):
#   1. GPU  psfy6h targets through bwh_s6 (bfd's analytic derivatives) -> pqr/psfy6h_bwh, paired with the Perlmutter
#           fixedh run (logs/desv/fixed_bwh_pm) for alpha (dev/psfe_paired_slope.py)
#   2. CPU  bdg2k = bdg2h re-rendered with BFD_KDERIVS=1 (imsims/kderivs.py: exact image-derived dm_dg / d2m_dg2 for
#           templates AND copies); same seeds, so moments are bdg2h's bit for bit and only the derivative columns change
#   3. GPU  noise G on bdg2k (its dm_dg of pure noise changes too)
#   4. GPU  chain bwk_s6 (bw32nc recipe, seed 6) on bdg2k
#   5. GPU  fixedh and psfy6h through bwk_s6 -> pqr/fixedh_bwk, pqr/psfy6h_bwk; alpha for both flows
# Usage: zsh dev/desv_harris_k.sh > logs/desv/harris_k.log 2>&1
cd "$(dirname "$0")/.."
export BFD_WEIGHT=harris BFD_POINT_SOURCE=3.976158 XLA_PYTHON_CLIENT_PREALLOCATE=false
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv; F=flows/desm; SM=1.5; CUT=(--template-cut 1200 1.5); s=6; r=bwk_s6
POP=bulgedisc_g2; M=$D/moments_${POP}_bdg2k.fits; C0=$D/copies_${POP}_bdg2k_des15.fits; C=$D/copies_${POP}_bdg2k_des15c.fits
G=$D/noiseG_${POP}_bdg2k.npz; SX=$D/targets_bdg2_g0_1m_desv_fixedh.fits; cf=$F/centroid_n15c_$r.eqx; cl=$L/centroid_n15c_$r.log
MH=$D/moments_${POP}_bdg2h.fits; GH=$D/noiseG_${POP}_bdg2h.npz
ollama_off() { for m in $(ollama ps 2>/dev/null | awk 'NR > 1 {print $1}'); do ollama stop $m >/dev/null 2>&1; done; }
( while kill -0 $$ 2>/dev/null; do ollama_off; sleep 30; done ) &
die() { echo "$1 FAILED $(date)"; exit 1; }
imsim() {   # out module args...: skip if present, write via _tmp so a killed render never looks done
    local out=$1; shift
    [ -f $D/$out ] && return 0
    ( cd $S && OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu BFD_KDERIVS=1 python -u -m imsims.$* --out data/${out%.fits}_tmp.fits \
        && mv data/${out%.fits}_tmp.fits data/$out ) 2>&1 | grep -v Warning
    [ -f $D/$out ]
}
bias1m() {  # tag pop flow td noiseg
    POP=$2 TAG=$1 FLOW=$3 TD=$4 NOISEG=$5 zsh dev/closed_desv_local.sh > $L/bias_$1.log 2>&1 || die "bias $1"
    grep -E "^(full90k|sel20k|cv6win)" $L/bias_$1.log
}
alpha() {   # pqr_a pop_a pqr_b pop_b tag  (A = fixed, B = psfy6)
    local pa=$1 qa=$2 pb=$3 qb=$4 t=$5
    for w in "full90k 2.2 3.5 2200 90000" "sel20k 2.2 3.5 2200 20000"; do
        set -- ${=w}
        python -u dev/psfe_paired_slope.py $pa $qa $pb $qb $2 $3 $4 $5 0.05 150 2>&1 | grep -v Warning \
            > $L/psfe_fit/paired_${t}_$1.log
    done
}
mkdir -p $L/psfe_fit
echo "=== 1 psfy6h through bwh_s6 $(date)"
bias1m psfy6h_bwh bulgedisc_g2n_1m_desv_psfy6h flows/pm/centroid_n15c_bwh_s6.eqx $MH $GH
echo "=== 2 bdg2k templates + copies $(date)"
imsim ${M:t} sim --n 500000 --seed 0 --pop $POP --noise-sigma 0.093 --add-noise --nproc 24 || die templates
JAX_PLATFORMS=cpu python - <<EOF || die "bdg2k moments != bdg2h"
import fitsio, numpy as np
a, b = (fitsio.read(p, columns=["moments", "dm_dg", "d2m_dg2"]) for p in ("$M", "$MH"))
assert np.array_equal(a["moments"], b["moments"]), "moments differ"
for k in ("dm_dg", "d2m_dg2"):
    d = np.abs(a[k] - b[k]) / np.abs(b[k]).mean(0)
    print(f"bdg2k vs bdg2h {k}: moments identical; median |change| / mean|bdg2h| per slot\\n", np.median(d, 0))
EOF
[ -f $C ] || imsim ${C0:t} copies build --n 500000 --seed 0 --pop $POP --noise-sigma 2.289 --template-noise 0.093 0 \
    --sigma-range $SM --procs 24 || die "copies render"
if [ ! -f $C ]; then
    JAX_PLATFORMS=cpu python - <<EOF || die "GALAXIES != bdg2k templates"
import fitsio, numpy as np
a = fitsio.read("$C0", ext="GALAXIES", columns=["moments", "dm_dg"])
b = fitsio.read("$M", columns=["moments", "dm_dg"])
assert len(a) == len(b) and np.array_equal(a["moments"], b["moments"]) and np.allclose(a["dm_dg"], b["dm_dg"], rtol=1e-6)
print("copies GALAXIES == bdg2k templates (moments and dm_dg)")
EOF
    python -u dev/cull_copies.py $C0 ${C%.fits}_tmp.fits 0.01 > $L/cull_k15.log 2>&1 && mv ${C%.fits}_tmp.fits $C || die "copies cull"
    grep -E "^unphysical|^wrote" $L/cull_k15.log
    rm -f $C0   # ponytail: the unculled 26 GB file is only the cull's input
fi
echo "=== 3 noise G $(date)"
[ -f $G ] || BFD_KDERIVS=1 python -u dev/noise_G.py $M $G 200000 2>&1 | grep -v Warning
[ -f $G ] || die noise_G
gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $L/tail_gate.log | grep -q PASS; }
echo "=== 4 chain $r $(date)"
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
echo "=== 5 fixedh, psfy6h through $r $(date)"
bias1m fixedh_bwk bulgedisc_g2n_1m_desv_fixedh $cf $M $G
bias1m psfy6h_bwk bulgedisc_g2n_1m_desv_psfy6h $cf $M $G
alpha logs/desv/fixed_bwh_pm/desv_tnc15c_bw32_1m.npz bulgedisc_g2n_1m_desv_fixedh pqr/psfy6h_bwh/desv_psfy6h_bwh_bw32_1m.npz bulgedisc_g2n_1m_desv_psfy6h bwh
alpha pqr/fixedh_bwk/desv_fixedh_bwk_bw32_1m.npz bulgedisc_g2n_1m_desv_fixedh pqr/psfy6h_bwk/desv_psfy6h_bwk_bw32_1m.npz bulgedisc_g2n_1m_desv_psfy6h bwk
for t in bwh bwk; do for w in full90k sel20k; do echo "alpha $t $w: $(tail -4 $L/psfe_fit/paired_${t}_$w.log | tr '\n' ' ')"; done; done
echo "=== HARRIS K DONE $(date)"
