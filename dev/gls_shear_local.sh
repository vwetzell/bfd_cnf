#!/bin/bash
# 2026-10-31 (FINAL_VALIDATION_RESULTS 5.17): shear stages of bdg2w20 s8 and s11 retrained from their frozen nested bulks
# with the deriv term's Q part as the Gaussian likelihood of D | m (--deriv-gls, learned smooth conditional covariance),
# otherwise the nested recipe (train_chain.sh shear stage: template cut, jac weight 5, deriv weight 1e4, noise G,
# converge, batch 16384, lr 6e-3, EMA 0.9995).  Local GPU, serial.  -> flows/lastlayer/shear_bw32wgdG_bdg2w20_s<seed>.eqx
cd ~/gitrepos/bfd_cnf
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 XLA_PYTHON_CLIENT_PREALLOCATE=false; unset BFD_WEIGHT BFD_KDERIVS
L=flows/lastlayer
for s in 8 11; do
    out=$L/shear_bw32wgdG_bdg2w20_s$s.eqx
    [ -f $out ] && continue
    python -u shear.py train --data $L/moments_bulgedisc_g2_bdg2w20.fits --flow $out --init $L/bulk_bw32wgd_bdg2w20_s$s.eqx \
        --template-cut 1200 1.5 --jac-weight 5.0 --deriv-weight 1e4 --deriv-gls --noise-g $L/noiseG_bulgedisc_g2_bdg2w20.npz \
        --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s > $L/shear_gls_s$s.log 2>&1 \
        && echo "s$s done $(grep -h '^val nll' $L/shear_gls_s$s.log) $(date)" || echo "s$s FAILED $(date)"
done
echo "GLS SHEAR DONE"
