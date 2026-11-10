#!/bin/bash
# 2026-10-31: cv_seeds.sh with the candidate final recipe (SCATTER_SEARCH.md 11): --g-resp-cv, NO --g-resp2-weight
# (with the first-order-in-g adapter the second-order supervision forces a coherent first-order misfit; local L4: the
# response residual's coherent part goes from z +513 to z -2.7), and the centroid graft no longer re-whitens the frozen
# shear layer (RESULTS 5.15; ~/git_repos/bfd_cnf_cv3).  Flows bw32wgdw_*, logs nested/cv2.  Original header follows.
# 2026-10-30: does the g_resp control variate (centroid.py --g-resp-cv) remove the training-seed m1 scatter?
# SCATTER_SEARCH.md: ~99% of the centroid g_resp label's scatter given the template is the template's own dm_dg scatter,
# which the frozen shear stage has already averaged; --g-resp-cv lenses each template along the shear stage's own target
# path (dm_dg + noise-G with that set's G file, d2m_dg2), cutting the residual variance x10 (e1 slot) to x120.
# Centroid stage only, on the nested experiment's frozen shear_bw32wgd stages and seeds (FINAL_VALIDATION_RESULTS.md 5:
# original paired s11-s8 +2.79, s12-s8 +1.95, s13-s10 -0.41 x1e-3), recipe exactly the nested one (G2=1 NOCG=1) plus
# --g-resp-cv; then the nested solves (fixed + fixeds4, full90k sd0-15, sel20k, cv6win) for dev/nested_analysis.py.
# Interactive, des_g.  Training: 2 nodes, one seed per GPU (5 of 8); solves: 3 nodes, node k does specs k and k+3.
# Runs from ~/git_repos/bfd_cnf_cv (= bfd_cnf_final2 + this centroid.py):
#   nohup setsid bash dev/nersc/cv2_seeds.sh all > $SCRATCH/bfd_cnf_desv/final/nested/cv2/all.out 2>&1 &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; NV=$B/final/nested; MV=$NV/cv2; export REPO=~/git_repos/bfd_cnf_cv3
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SPECS=(bdg2w20:8 bdg2w20:11 bdg2w20:12 bdg2w22:10 bdg2w22:13)          # template set : training seed
POPS=(fixed fixeds4)
name() { echo bw32wgdw_${1%%:*}_s${1##*:}; }
mkdir -p $MV $NV/logs $NV/runs
setup() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    cd $REPO; export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
    export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
    spec=${SPECS[$IDX]}; t=${spec%%:*}; s=${spec##*:}; r=$(name $spec)
}

train_node() {
    setup
    local M=$D/moments_bulgedisc_g2_$t.fits C=$D/copies_bulgedisc_g2_${t}_tn15c.fits
    local SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits cf=$F/centroid_n15c_$r.eqx cl=$MV/centroid_n15c_$r.log
    gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $MV/tail_gate.log | grep -q PASS; }
    fail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; echo "gpu $IDX $r: $1 FAILED $(date)"; }
    [ -f $cf ] && { echo "gpu $IDX $r: exists"; return; }
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 400 --aniso-max 0.10 --scale-margin 1.5 --copies $C --train-data $M \
        --template-cut 1200 1.5 --init $F/shear_bw32wgd_${t}_s$s.eqx --flow $cf --steps 200000 --batch 8192 --seed $s \
        --g-resp-weight 1.0 --g-resp-grid --adapter --g-resp-cv $D/noiseG_bulgedisc_g2_$t.npz \
        > $cl 2>&1 || { fail train; return; }
    gate centroid $cf || { fail "tail gate"; return; }
    local er; er=$(awk '/ellipticity response/ {print $NF}' $cl | tail -1)
    awk -v x="$er" 'BEGIN {exit !(x > 0.97 && x < 1.03)}' || echo "gpu $IDX $r: e-resp gate $er outside 0.97-1.03 (reported, not reinstated)"
    python -u dev/eresp_scan.py $C $M $cf --template-cut 1200 1.5 2>&1 | grep -v -e Warning -e log_den > $MV/eresp_scan_c_$r.log
        [ ${PIPESTATUS[0]} = 0 ] || { fail "Sigma_X scan gate"; return; }   # the pipe's status is grep's
    echo "gpu $IDX $r: e-resp $er; $(tail -1 $MV/eresp_scan_c_$r.log); $(grep 'resp MDD \[final\]' $cl) $(date)"
}

solve_one() {
    setup; unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE JAX_COMPILATION_CACHE_DIR   # solve env exactly as nested_seeds.sh's
    local p out
    [ -f $F/centroid_n15c_$r.eqx ] || { echo "node $SLURM_NODEID $r: no flow, not solved"; return; }
    for p in "${POPS[@]}"; do
        out=$NV/runs/$r/$p
        [ -f $out/done ] && continue
        rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$F/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$t.fits \
                 EXTRA=--deconvolve-sigmax JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
          export SOLVES="$(for k in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $k $k; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $NV/logs/${r}__$p.out 2>&1
        [ $(cat $out/solve_*.log 2>/dev/null | grep -c "windowed, corrected:") = 18 ] && touch $out/done \
            || echo "node $SLURM_NODEID $r $p: FAILED (see $NV/logs/${r}__$p.out)"
        echo "node $SLURM_NODEID $r $p: $(grep -h 'windowed, corrected:' $out/solve_full90k_sd0.log 2>/dev/null | tr -s ' ') $(date)"
    done
}

case $1 in
train) salloc -A ${GACC:-des_g} -C gpu -q interactive -N 2 --gpus-per-node 4 -t 02:30:00 -J bfd_cv2_train \
           srun -N 2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _train ;;
_train) for i in 0 1 2 3; do k=$((SLURM_NODEID * 4 + i)); [ $k -lt ${#SPECS[@]} ] && { IDX=$k CUDA_VISIBLE_DEVICES=$i train_node & }; done; wait ;;
solve) salloc -A ${GACC:-des_g} -C "gpu&hbm40g" -q interactive -N ${NSOLVE:-3} --gpus-per-node 4 -t 04:00:00 -J bfd_cv2_solve \
           srun -N ${NSOLVE:-3} --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _solve ;;
_solve) if [ -n "$SOLVE_IDX" ]; then L=($SOLVE_IDX); IDX=${L[$SLURM_NODEID]} solve_one   # one listed spec per node
        else for k in $SLURM_NODEID $((SLURM_NODEID + 3)); do [ $k -lt ${#SPECS[@]} ] && IDX=$k solve_one; done; fi
        true ;;   # a node with nothing left must not exit 1: srun would kill the other nodes (it did, 10-31)
check) salloc -A ${GACC:-des_g} -C gpu -q shared_interactive -N 1 --gpus 1 -c 32 -t 01:00:00 -J bfd_cv2_check \
           srun -N 1 -n 1 --gpus 1 -c 32 bash "$0" _check ;;
_check) IDX=0 setup; export SX_FROM=$D/targets_bdg2w_g0_1m_desv_fixed.fits
        for t in bdg2w20 bdg2w22; do
            [ $t = bdg2w20 ] && S=(8 11 12) || S=(10 13)
            python -u dev/resp_pair.py $D/moments_bulgedisc_g2_$t.fits $(for s in ${S[@]}; do echo $F/centroid_n15c_bw32wgdw_${t}_s$s.eqx; done) \
                2>&1 | grep -E "^(===|N |centroid|- first|   se)" > $MV/resp_pair_$t.log
        done
        N_TEMPLATES=8000 JAX_PLATFORMS=cpu python dev/shear_resync_check.py $D/moments_bulgedisc_g2_bdg2w20.fits bw32wgdw:8 2>&1 \
            | grep -E "^(bdg|s[0-9]|  +chain)" > $MV/shear_resync_check.log; true ;;
all) for st in train check solve solve2; do
         for k in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
             case $st in solve) SOLVE_IDX="0 1 2" NSOLVE=3 bash "$0" solve ;; solve2) SOLVE_IDX="3 4" NSOLVE=2 bash "$0" solve ;;
                         *) bash "$0" $st ;; esac > $MV/seeds_$st.out 2>&1
             grep -q "salloc: error" $MV/seeds_$st.out || break; sleep 300
         done
         echo "[cv2seeds] $st done $(date)"; grep -E "^(node|gpu)" $MV/seeds_$st.out
     done; echo "[cv2seeds] ALL DONE $(date)" ;;
*) sed -n 2,10p "$0"; exit 1 ;;
esac
