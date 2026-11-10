#!/bin/zsh
# Local, serial: four converged shear stages on bulk_bw32wgdn_bdg2w20_s8 (seeds 8, 9; with/without --q-loss 1e4),
# then dev/qs_seed_test.py.  Usage: nohup zsh dev/qs_seed_test.sh > flows/qs_seed_test.out 2>&1 &
cd ${0:A:h}/..
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 XLA_PYTHON_CLIENT_PREALLOCATE=false; unset BFD_WEIGHT BFD_KDERIVS
export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
D=../bfd_cnf_imsims/data; F=flows/qs_seed; mkdir -p $F
for spec in 8:base 9:base 8:q 9:q; do
    s=${spec%:*}; k=${spec#*:}; X=(); [ $k = q ] && X=(--q-loss 1e4)
    out=$F/shear_${k}_s$s.eqx
    [ -f $out ] || python -u shear.py train --data $D/moments_bulgedisc_g2_bdg2w20.fits --flow $out \
        --init flows/bulk_bw32wgdn_bdg2w20_s8.eqx --template-cut 1200 1.5 --jac-weight 5.0 --deriv-weight 1e4 \
        --noise-g $D/noiseG_bulgedisc_g2_bdg2w20.npz --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s $X \
        > $F/shear_${k}_s$s.log 2>&1 || { echo "$k s$s FAILED $(date)"; exit 1; }
    echo "$k s$s: $(grep -h 'CONVERGED\|^val nll' $F/shear_${k}_s$s.log | tr '\n' ' ') $(date)"
done
python -u dev/qs_seed_test.py $F/shear_base_s8.eqx $F/shear_base_s9.eqx $F/shear_q_s8.eqx $F/shear_q_s9.eqx 2>&1 \
    | grep -v -e Warning -e jit_wrapper
echo "=== QS SEED TEST DONE $(date)"
