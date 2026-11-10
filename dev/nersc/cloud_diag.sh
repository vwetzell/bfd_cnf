#!/bin/bash
# 2026-10-30: does the eq.-36 copy cloud the deterministic centroid map omits move corrected m?  DIAGNOSTIC re-solve
# of two final-run flows on the SAME desv_fixed targets with bias.py --spin2-cloud (M1/M2 kernel widened per target by
# the cloud variance / C_M, exp(A) Mf^B (Mr/Mf)^C fitted on bdg2w copies, dev/cloud_deficit.py); compare with
# final/runs/<flow>/fixed.  Code: frozen copy ~/git_repos/bfd_cnf_diag = bfd_cnf_final + bias.py --spin2-cloud.
# One interactive GPU node per flow.  Usage (login node, from ~/git_repos/bfd_cnf_diag):
#   nohup setsid bash dev/nersc/cloud_diag.sh > $SCRATCH/bfd_cnf_desv/final/cloud_diag/run.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; OUT=$B/final/cloud_diag; export REPO=~/git_repos/bfd_cnf_diag
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
CLOUD="12.404932 -2.035985 -0.774011"
SPECS=(bdg2w20:8 bdg2w22:10)
mkdir -p $OUT
node() {
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    local spec=${SPECS[$SLURM_NODEID]} t s r
    t=${spec%%:*}; s=${spec##*:}; r=bw32wgd_${t}_s$s
    mkdir -p $OUT/$r/fixed
    ( export POP=bulgedisc_g2w_1m_desv_fixed R=$OUT/$r/fixed FLOW=$B/flows/centroid_n15c_$r.eqx NOISEG= \
             TD=$D/moments_bulgedisc_g2_$t.fits EXTRA="--deconvolve-sigmax --spin2-cloud $CLOUD" \
             JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none PATH=~/.conda/envs/bfd_cnf/bin:$PATH
      cd $REPO && bash $REPO/dev/nersc/full1m.sbatch ) > $OUT/${r}__fixed.out 2>&1
    echo "node $SLURM_NODEID $r: $(grep -h 'windowed, corrected:' $OUT/$r/fixed/solve_full90k_sd0.log 2>/dev/null | tr -s ' ') $(date)"
}
case $1 in
_node) node ;;
*) for k in $(seq 60); do
       salloc -A ${GACC:-des_g} -C "gpu&hbm40g" -q interactive -N 2 --gpus-per-node 4 -t 02:00:00 -J bfd_clouddiag \
           srun -N 2 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _node > $OUT/salloc.out 2>&1
       grep -q "salloc: error" $OUT/salloc.out || break; sleep 300
   done
   cat $OUT/salloc.out | grep "^node"; echo "[clouddiag] DONE $(date)" ;;
esac
