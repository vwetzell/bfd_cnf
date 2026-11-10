#!/bin/zsh
# 2026-10-30 (SCATTER_SEARCH.md): local decomposition of the centroid stage's seed scatter on bdg2w, frozen
# shear_bw32wgd_bdg2w_s7, production recipe (train_chain.sh G2=1 NOCG=1) EXCEPT --n-aniso 150 (403 points with
# --g-resp2-weight OOM the 16 GB RTX 4080: the (K, N, 10) response grid alone is 5.5 GB).  Runs, in order:
#   L1  CV  seed 7    grid seed 9 (= the default for seed 7)
#   L2  CV  seed 107  grid seed 9        L1 vs L2: init + data order, under the control variate
#   O1  old seed 7    grid seed 9
#   O2  old seed 107  grid seed 9        O1 vs O2: the same, old recipe
#   L3  CV  seed 7    grid seed 109      L1 vs L3: the Sigma_X training grid alone
# cv_local_g2.sh: L4-L6 = L1, L2, L3 WITHOUT --g-resp2-weight (does the second-order supervision, coupled to the
# first-order spin-0 slopes through the first-order-in-g adapter, cause the base-point misfit and seed/grid gaps?)
cd ${0:A:h}/..
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
D=../bfd_cnf_imsims/data; O=flows/cv_local; mkdir -p $O
M=$D/moments_bulgedisc_g2_bdg2w.fits; C=$D/copies_bulgedisc_g2_bdg2w_tn15c.fits; NG=$D/noiseG_bulgedisc_g2_bdg2w.npz
for spec in L4:7:9:cv L5:107:9:cv L6:7:109:cv; do
    parts=(${(s/:/)spec}); n=$parts[1]; s=$parts[2]; ag=$parts[3]; kind=$parts[4]
    cf=$O/centroid_$n.eqx; [ -f $cf ] && continue
    cvf=(); [ $kind = cv ] && cvf=(--g-resp-cv $NG)
    echo "=== $n seed $s grid $ag $kind $(date)"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 150 --aniso-max 0.10 --scale-margin 1.5 --copies $C --train-data $M \
        --template-cut 1200 1.5 --init flows/shear_bw32wgd_bdg2w_s7.eqx --flow $cf --steps 200000 --batch 8192 --seed $s \
        --aniso-seed $ag --g-resp-weight 1.0 --g-resp-grid --adapter $cvf > $O/$n.log 2>&1 \
        || { echo "$n FAILED $(date)"; continue; }
    echo "$n: $(grep -h 'resp MDD \[final\]\|ellipticity response' $O/$n.log | tr '\n' ' ') $(date)"
done
echo "=== CV LOCAL G2=0 DONE $(date)"
