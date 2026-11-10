#!/bin/zsh
# 2026-10-29: local one-flow test of the monotone-NET spin-2 bend (models/bijections._MONO_J, bulk.py --mono-bend 1):
# train_chain.sh's bulk_base -> bulk (--jac-weight) -> shear stages and gates for bdg2w20 seed 8 (the final-run flow 2
# recipe, wgd), no centroid stage; then dev/dmdg_foldfree.py's check -- the shear stage against its own target by |e|
# (FINAL_VALIDATION_RESULTS.md 5.11: the 4-knot bend's shear stage missed it by +0.025 at |e| 0.2-0.3).
# Pass: shear - its target within ~ +-0.001 for |e| < 0.3, as the old free-bend flow (+0.0007 at 0.2-0.3).
# Usage: nohup zsh dev/mono_local.sh > flows/mono_local.out 2>&1 &
cd ${0:A:h}/..
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
D=../bfd_cnf_imsims/data; F=flows; s=8; t=bdg2w20; r=bw32wgdn_${t}_s$s; CUT=(--template-cut 1200 1.5)
M=$D/moments_bulgedisc_g2_$t.fits; NG=$D/noiseG_bulgedisc_g2_$t.npz; SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
L=$F/logs_$r; mkdir -p $L
gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $L/tail_gate.log | grep -q PASS; }
die() { echo "$1 FAILED $(date)"; exit 1; }
echo "=== $r $(date)"; nvidia-smi -L
[ -f $F/bulk_base_$r.eqx ] || python -u bulk.py train --data $M --flow $F/bulk_base_$r.eqx --converge $CUT \
    --batch 16384 --lr 3e-3 --tail-weight 1.0 --ema 0.9995 --seed $s --mono-bend 1 > $L/bulk_base_$r.log 2>&1 || die bulk_base
gate bulk $F/bulk_base_$r.eqx || echo "bulk_base tail gate FAIL (chart constants only; continuing, as train_chain.sh)"
[ -f $F/bulk_$r.eqx ] || { python -u bulk.py train --data $M --flow $F/bulk_$r.eqx --chart-from $F/bulk_base_$r.eqx $CUT \
    --jac-weight 5.0 --tail-weight 1.0 --converge --batch 16384 --lr 3e-3 --ema 0.9995 --seed $s --bulk-width 32 \
    --mono-bend 1 > $L/bulk_$r.log 2>&1 && gate bulk $F/bulk_$r.eqx; } || die bulk
echo "bulk: $(grep -h 'CONVERGED\|val nll' $L/bulk_$r.log | tr '\n' ' ') $(date)"
[ -f $F/shear_$r.eqx ] || { python -u shear.py train --data $M --flow $F/shear_$r.eqx --init $F/bulk_$r.eqx $CUT \
    --jac-weight 5.0 --deriv-weight 1e4 --noise-g $NG --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s \
    > $L/shear_$r.log 2>&1 && gate shear $F/shear_$r.eqx; } || die shear
echo "shear: $(grep -h 'CONVERGED\|val nll' $L/shear_$r.log | tr '\n' ' ') $(date)"
DMDG_D=$D DMDG_FL=$F DMDG_STAGES=shear DMDG_FLOWS="bdg2w20=wgd:8,wgdn:8" DMDG_OUT=$L/dmdg.npy \
    python -u dev/dmdg_foldfree.py > $L/dmdg.log 2>&1 || die dmdg
echo "=== MONO LOCAL DONE $(date)"
