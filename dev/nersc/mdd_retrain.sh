#!/bin/bash
# 2026-10-28: centroid stage only, retrained with the conditional-mean response penalty (centroid.py --resp-mdd-weight)
# for bdg2w20 seeds 8 and 11 (FINAL_VALIDATION_RESULTS.md 5.4: s11 misfits its own lensed-copy response target by 1.2%
# where s8 fits it; the per-galaxy g_resp MSE cannot see it).  Same init (the frozen shear_bw32wgd_bdg2w20_s$s), seed and
# command as train_chain.sh's centroid stage with the nested-run settings (NOCG=1, G2=1), plus --resp-mdd-weight 10
# (the 2026-10-12 value, dev/desv_mddseeds.sh).  Flows: centroid_n15c_bw32wgdm_bdg2w20_s$s.eqx.  Gates as train_chain.sh.
# Usage (login node, from ~/git_repos/bfd_cnf_final): nohup setsid bash dev/nersc/mdd_retrain.sh > $SCRATCH/bfd_cnf_desv/final/nested/mdd/all.out 2>&1 &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; MV=$B/final/nested/mdd; export REPO=~/git_repos/bfd_cnf_final
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SEEDS=(8 11); T=bdg2w20; LAM=10
mkdir -p $MV
node() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    cd $REPO; export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
    export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
    local s=${SEEDS[$SLURM_NODEID]} r M C SX cf cl
    r=bw32wgdm_${T}_s$s; M=$D/moments_bulgedisc_g2_$T.fits; C=$D/copies_bulgedisc_g2_${T}_tn15c.fits
    SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits; cf=$F/centroid_n15c_$r.eqx; cl=$MV/centroid_n15c_$r.log
    gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $MV/tail_gate.log | grep -q PASS; }
    fail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; echo "node $SLURM_NODEID $r: $1 FAILED $(date)"; }
    [ -f $cf ] && { echo "node $SLURM_NODEID $r: exists"; return; }
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 400 --aniso-max 0.10 --scale-margin 1.5 --copies $C --train-data $M \
        --template-cut 1200 1.5 --init $F/shear_bw32wgd_${T}_s$s.eqx --flow $cf --steps 200000 --batch 8192 --seed $s \
        --g-resp-weight 1.0 --g-resp-grid --adapter --g-resp2-weight 1 --resp-mdd-weight $LAM > $cl 2>&1 || { fail train; return; }
    gate centroid $cf || { fail "tail gate"; return; }
    local er; er=$(awk '/ellipticity response/ {print $NF}' $cl | tail -1)
    awk -v x="$er" 'BEGIN {exit !(x > 0.97 && x < 1.03)}' || echo "node $SLURM_NODEID $r: e-resp gate $er outside 0.97-1.03 (reported, not reinstated)"
    python -u dev/eresp_scan.py $C $M $cf --template-cut 1200 1.5 2>&1 | grep -v -e Warning -e log_den > $MV/eresp_scan_c_$r.log \
        || { fail "Sigma_X scan gate"; return; }
    echo "node $SLURM_NODEID $r: e-resp $er; $(tail -1 $MV/eresp_scan_c_$r.log); $(grep 'resp MDD \[final\]' $cl) $(date)"
}
case $1 in
_node) node ;;
*) for t in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
       salloc -A ${GACC:-des_g} -C gpu -q interactive -N 2 --gpus-per-node 4 -t 02:30:00 -J bfd_mdd \
           srun -N 2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _node > $MV/salloc.out 2>&1
       grep -q "salloc: error" $MV/salloc.out || break; sleep 300
   done; cat $MV/salloc.out | grep "^node"; echo "[mdd] DONE $(date)" ;;
esac
