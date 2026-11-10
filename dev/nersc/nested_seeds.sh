#!/bin/bash
# 2026-10-28: nested seed experiment (FINAL_VALIDATION_RESULTS.md): 2 more training seeds on each of bdg2w20 and
# bdg2w22, same wgd recipe as final_run.sh, so each set has 3 seeds (bdg2w already has 2: wgd_s6, flow 1).  Each new
# flow is solved on fixed and fixeds4 (full90k sd0-15, sel20k, cv6win) and differenced against the final-run flows on
# the same galaxies.  Interactive, des_g.  Runs from ~/git_repos/bfd_cnf_final.
#   bash dev/nersc/nested_seeds.sh all     (login node, setsid): train (4 nodes, one chain each), then solve (4 nodes x 2 items)
# Gates: train_chain.sh's.  A flow that fails ONLY the n=4000 e-resp gate is reported, not reinstated (user's call, as
# for flow 3); its solves are skipped.
B=$SCRATCH/bfd_cnf_desv; D=$B/data; NV=$B/final/nested; export REPO=~/git_repos/bfd_cnf_final
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SPECS=(bdg2w20:11 bdg2w20:12 bdg2w22:13 bdg2w22:14)          # template set : training seed
POPS=(fixed fixeds4)
name() { echo bw32wgd_${1%%:*}_s${1##*:}; }
mkdir -p $NV/logs $NV/runs
nopmi() { unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)'); }

train_node() {
    nopmi
    local s=${SPECS[$SLURM_NODEID]} t r; t=${s%%:*}; r=$(name $s)
    G2=1 NOCG=1 SEED=${s##*:} TPOP=bulgedisc_g2 DT=$t CT=tn15c R=$r SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits \
        bash $REPO/dev/nersc/train_chain.sh > $NV/logs/train_$r.out 2>&1
    echo "node $SLURM_NODEID $r: $(tail -n 1 $NV/logs/train_$r.out)"
}

solve_node() {
    nopmi
    local s=${SPECS[$SLURM_NODEID]} t r p out; t=${s%%:*}; r=$(name $s)
    grep -qs "CHAIN DONE" $NV/logs/train_$r.out || { echo "node $SLURM_NODEID $r: no CHAIN DONE, not solved"; return; }
    for p in "${POPS[@]}"; do
        out=$NV/runs/$r/$p
        [ -f $out/done ] && continue
        rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$B/flows/centroid_n15c_$r.eqx NOISEG= TD=$D/moments_bulgedisc_g2_$t.fits \
                 EXTRA=--deconvolve-sigmax JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none PATH=~/.conda/envs/bfd_cnf/bin:$PATH
          export SOLVES="$(for k in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $k $k; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $NV/logs/${r}__$p.out 2>&1
        [ $(cat $out/solve_*.log 2>/dev/null | grep -c "windowed, corrected:") = 18 ] && touch $out/done \
            || echo "node $SLURM_NODEID $r $p: FAILED (see $NV/logs/${r}__$p.out)"
        echo "node $SLURM_NODEID $r $p: $(grep -h 'windowed, corrected:' $out/solve_full90k_sd0.log 2>/dev/null | tr -s ' ') $(date)"
    done
}

case $1 in
train) salloc -A ${GACC:-des_g} -C gpu -q interactive -N 4 --gpus-per-node 4 -t 03:00:00 -J bfd_nested_train \
           srun -N 4 --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _train ;;
_train) train_node ;;
solve) salloc -A ${GACC:-des_g} -C "gpu&hbm40g" -q interactive -N ${N:-4} --gpus-per-node 4 -t 03:00:00 -J bfd_nested_solve \
           srun -N ${N:-4} --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _solve ;;
_solve) solve_node ;;
all) for st in train solve; do
         for t in $(seq 60); do   # a refused submission (per-user job limit) is retried every 5 min
             bash "$0" $st > $NV/logs/all_$st.out 2>&1; grep -q "salloc: error" $NV/logs/all_$st.out || break; sleep 300
         done
         echo "[nested] $st done $(date)"; grep "^node" $NV/logs/all_$st.out
     done; echo "[nested] ALL DONE $(date)" ;;
*) sed -n 2,9p "$0"; exit 1 ;;
esac
