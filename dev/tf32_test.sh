#!/bin/zsh
# 2026-10-15: TF32 ("default") vs full float32 ("highest") matmuls in bias.py on the x6r flow, two separate
# processes per precision, first 5000 desv targets with the x6rA flags.  Compare with dev/tf32_compare.py.
cd "$(dirname "$0")/.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
D=../bfd_cnf_imsims/data; L=logs/desv; F=flows/desm
BF=(--samples 8192 --alpha 0.5 --chunk 4096 --batch-budget 32768 --no-zero-arm
  --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
  --window-jacobian full --window-taper 0.05 150 --deconvolve-templates --template-noise-g $D/noiseG_bulgedisc_g2_bdg2d.npz
  --template-cut 1200 1.5)
for run in highest_A default_A highest_B default_B; do
    t0=$(date +%s)
    BFD_MATMUL_PRECISION=${run%_*} python -u bias.py --pop bulgedisc_g2n_1m_desv $BF --flow $F/centroid_tnc15c_x6r.eqx \
        --window-size 2.2 3.5 --window-flux 2200 90000 --n-targets 5000 --save-pqr pqr/tf32_$run.npz > $L/tf32_$run.log 2>&1
    echo "$run exit $? wall $(( $(date +%s) - t0 )) s  $(grep -E 'windowed, corrected' $L/tf32_$run.log | tr -s ' ')"
done
echo "TF32 TEST DONE $(date)"
