#!/bin/bash
# 2026-10-29: paired m1 solves of the --resp-mdd-weight centroid retrains (dev/nersc/mdd_retrain.sh,
# centroid_n15c_bw32wgdm_bdg2w20_s{8,11}) on fixed and fixeds4, exactly as nested_seeds.sh's solve stage (full90k sd0-15,
# sel20k, cv6win), so dev/nested_analysis.py can difference them against the bw32wgd flows on the same galaxies.
# Interactive, des_g, 2 nodes (one flow each, both realisations in turn).  Runs from ~/git_repos/bfd_cnf_final:
#   nohup setsid bash dev/nersc/mdd_solve.sh > $SCRATCH/bfd_cnf_desv/final/nested/logs/all_mddsolve.out 2>&1 &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; NV=$B/final/nested; export REPO=~/git_repos/bfd_cnf_final
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
FLOWS=(bw32wgdm_bdg2w20_s8 bw32wgdm_bdg2w20_s11); T=bdg2w20
POPS=(fixed fixeds4)
mkdir -p $NV/logs $NV/runs

solve_node() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    local r=${FLOWS[$SLURM_NODEID]} p out
    for p in "${POPS[@]}"; do
        out=$NV/runs/$r/$p
        [ -f $out/done ] && continue
        rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$B/flows/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$T.fits \
                 EXTRA=--deconvolve-sigmax JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none PATH=~/.conda/envs/bfd_cnf/bin:$PATH
          export SOLVES="$(for k in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $k $k; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $NV/logs/${r}__$p.out 2>&1
        [ $(cat $out/solve_*.log 2>/dev/null | grep -c "windowed, corrected:") = 18 ] && touch $out/done \
            || echo "node $SLURM_NODEID $r $p: FAILED (see $NV/logs/${r}__$p.out)"
        echo "node $SLURM_NODEID $r $p: $(grep -h 'windowed, corrected:' $out/solve_full90k_sd0.log 2>/dev/null | tr -s ' ') $(date)"
    done
}

case $1 in
_solve) solve_node ;;
*) for t in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
       salloc -A ${GACC:-des_g} -C "gpu&hbm40g" -q interactive -N 2 --gpus-per-node 4 -t 03:00:00 -J bfd_mdd_solve \
           srun -N 2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _solve > $NV/logs/mddsolve_salloc.out 2>&1
       grep -q "salloc: error" $NV/logs/mddsolve_salloc.out || break; sleep 300
   done; grep "^node" $NV/logs/mddsolve_salloc.out; echo "[mddsolve] DONE $(date)" ;;
esac
