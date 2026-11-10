#!/bin/bash
# Flux-scaled Mr/Mf taper (tau = 0.0609 sqrt(max(1 - (1e4/Mf)^2, 0))) + hard low-flux edge, re-solved on the
# saved x6rA per-target PQR with the same 4 selection seeds as the (0.05, 150) runs -> paired comparison. (2026-10-15)
cd "$(dirname "$0")/.."
S=../bfd_cnf_imsims; D=$S/data; L=logs/desv
BF=(--pop bulgedisc_g2n_1m_desv --samples 8192 --alpha 0.5 --chunk 4096 --batch-budget 32768 --no-zero-arm
  --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
  --window-jacobian full --window-taper 0.0609 150 --window-taper-m0 10000 --deconvolve-templates
  --template-noise-g $D/noiseG_bulgedisc_g2_bdg2d.npz --template-cut 1200 1.5)
for sd in 0 1 2 3; do
    python -u bias.py "${BF[@]}" --flow flows/desm/centroid_tnc15c_x6r.eqx --window-size 2.2 3.5 \
        --window-flux 2200 90000 --seed $sd --n-targets 300000 --load-pqr pqr/desv_tnc15c_x6rA.npz \
        > $L/bias_x6rA_tscaled_sd$sd.log 2>&1 || echo "sd$sd FAILED"
    echo "sd$sd: $(grep -E 'top draw|traceless|P_s =|windowed, (un)?corrected' $L/bias_x6rA_tscaled_sd$sd.log | tr -s ' ' | tr '\n' '|')"
done
echo "TSCALED DONE $(date)"
