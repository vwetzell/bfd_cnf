#!/bin/zsh
# 2026-10-31 (FINAL_VALIDATION_RESULTS 5.17): does the bin-free GLS response term (centroid.py --g-resp-gls) remove the
# centroid stage's seed scatter?  Local bdg2w, frozen shear_bw32wgd_bdg2w_s7, the cv_local_g2.sh L4/L5 recipe (CV, no
# --g-resp2-weight, --n-aniso 150, grid seed 9) plus --g-resp-gls: G4 seed 7, G5 seed 107.  Compare (G4, G5) against the
# existing (L4, L5) with dev/chain_resp_pairs.py.   nohup zsh dev/gls_centroid_local.sh > flows/cv_gls/run.out 2>&1 &
# Training from scratch with the frozen GLS weights diverged (noise-scale weights at an identity start: unweighted dz
# errors 4x the trivial map at 20k steps), so this is a GLS REFINEMENT: --resume L4 / L5 (converged unweighted fits),
# frozen neighbour-difference heads, 50k steps at lr 3e-4 (warmup + cosine).
cd ${0:A:h}/..
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
D=../bfd_cnf_imsims/data; O=flows/cv_gls; mkdir -p $O
M=$D/moments_bulgedisc_g2_bdg2w.fits; C=$D/copies_bulgedisc_g2_bdg2w_tn15c.fits; NG=$D/noiseG_bulgedisc_g2_bdg2w.npz
for spec in G4:7:L4 G5:107:L5; do
    parts=(${(s/:/)spec}); n=$parts[1]; s=$parts[2]; base=$parts[3]
    cf=$O/centroid_$n.eqx; [ -f $cf ] && continue
    echo "=== $n seed $s $(date)"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 150 --aniso-max 0.10 --scale-margin 1.5 --copies $C --train-data $M \
        --template-cut 1200 1.5 --init flows/shear_bw32wgd_bdg2w_s7.eqx --flow $cf --resume flows/cv_local/centroid_$base.eqx --steps 50000 --lr 3e-4 --batch 8192 --seed $s \
        --aniso-seed 9 --g-resp-weight 1.0 --g-resp-grid --adapter --g-resp-cv $NG --g-resp-gls > $O/$n.log 2>&1 \
        || { echo "$n FAILED $(date)"; continue; }
    echo "$n: $(grep -h 'resp MDD \[final\]\|ellipticity response' $O/$n.log | tr '\n' ' ') $(date)"
done
echo "=== GLS CENTROID DONE $(date)"
