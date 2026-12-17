#!/bin/bash
# 2026-11-09 (user): the size-offset fix, one flow.  mx4 s7's bulk + shear copied to R = bw32mxso_bdg2w_s7; train_chain.sh
# retrains ONLY the centroid stage (production recipe + SO=1 -> --sx-size-offset 1, all gates) on one shared GPU.  Then a
# minimal paired solve: the first NT rows of `fixed`, new flow and mx4 s7 side by side (2 shared GPUs, same seed and draws),
# windows full90k and floor 2.6 (seed 0).  Pre-agreed reading: FINAL_VALIDATION_RESULTS.md "Size-offset retrain".
# 2026-11-10 (user): ceiling test of a perfect shear-stage noise-G fix, DIAGNOSTIC (the oracle needs twins).  Same solve,
#   no training: R=afgraft_twin (tag so) vs SRC=afgraft_ctrl (tag mx), NO_CHAIN=1 OUTDIR=twinsolve; both are the local at-flow
#   centroid with a shear stage grafted in (dev/j0b_local/chain, dev/graft_shear.py), read so - mx as twin - ctrl.
#   PRE-AGREED READING: a deployable fix is worth pursuing now if |m1 twin - ctrl| (full90k) >= 0.2e-3 at >= 2 sigma, OR the
#   floor-2.6 shift shrinks in magnitude by >= 0.1e-3 at >= 2 sigma.  Neither -> the shear stage can wait.
# Usage (login node, ~/git_repos/bfd_cnf_cl):  nohup setsid bash dev/nersc/sofix.sh train|solve > $SCRATCH/bfd_cnf_desv/sofix/<mode>.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/${OUTDIR:-sofix}; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS BFD_ADAPTER_SI
SRC=${SRC:-bw32mx_bdg2w_s7}; R=${R:-bw32mxso_bdg2w_s7}; FIX=${FIX:-SO=1};   # 2026-11-09: R/FIX/OUTDIR for the spin0_tri run (R=bw32mxt_bdg2w_s7 FIX=TRI=1 OUTDIR=trifix)
 SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits; NT=${NT:-250000}
mkdir -p $O/logs $O/runs

alloc() {   # name gpus walltime command...: shared interactive, retried every 5 min while refused (up to 6 h)
    local nm=$1 ng=$2 wt=$3; shift 3
    for t in $(seq 72); do
        salloc -A m5099_g -C gpu -q shared_interactive -N 1 --gpus $ng -c $((32 * ng)) -t $wt -J bfd_sofix_$nm "$@" > $O/logs/salloc_$nm.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$nm.out || return; sleep 300
    done
}

one_solve() {   # gpu tag flow: PQR on the first NT rows (full90k sd0), then floor 2.6 from the saved PQR
    local g=$1 tag=$2 fl=$3 out=$O/runs/$2
    mkdir -p $out
    BF=(--pop bulgedisc_g2w_1m_desv_fixed --data-dir $D --flow $fl --samples 8192 --alpha 0.5 --chunk 4096
        --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
        --window-jacobian full --window-taper 0.05 150 --deconvolve-templates --deconvolve-sigmax
        --train-data $D/moments_bulgedisc_g2_bdg2w.fits --template-cut 1200 1.5 --n-targets $NT --sel-cache $B/sel_cache --seed 0)
    CUDA_VISIBLE_DEVICES=$g python -u bias.py "${BF[@]}" --save-pqr $out/pqr.npz --window-size 2.2 3.5 --window-flux 2200 90000 \
        > $out/solve_full90k_sd0.log 2>&1 || { echo "$tag full90k FAILED"; return 1; }
    CUDA_VISIBLE_DEVICES=$g python -u bias.py "${BF[@]}" --load-pqr $out/pqr.npz --window-size 2.6 3.5 --window-flux 2200 90000 \
        > $out/solve_floor26_sd0.log 2>&1 || { echo "$tag floor26 FAILED"; return 1; }
    echo "$tag SOLVED $(date)"
}

sn_solves() {   # gpu tag flow: 2026-11-11 S/N-bin re-solves of the saved PQR (sofix_ana.py SN=1); Mf edges as ch3x.sh
    local g=$1 tag=$2 fl=$3 out=$O/runs/$2 k nm lo hi
    BF=(--pop bulgedisc_g2w_1m_desv_fixed --data-dir $D --flow $fl --samples 8192 --alpha 0.5 --chunk 4096
        --no-zero-arm --support --floor-eps 0 --prefilter-pad 0.3 --prefilter-sample 0 --g 0.02 --window-fd 0.005
        --window-jacobian full --window-taper 0.05 150 --deconvolve-templates --deconvolve-sigmax
        --train-data $D/moments_bulgedisc_g2_bdg2w.fits --template-cut 1200 1.5 --n-targets $NT --sel-cache $B/sel_cache --seed 0)
    for k in sn1:2200:4704 sn2:4704:14111 sn3:14111:90000; do IFS=: read -r nm lo hi <<< "$k"
        CUDA_VISIBLE_DEVICES=$g python -u bias.py "${BF[@]}" --load-pqr $out/pqr.npz --window-size 2.2 3.5 --window-flux $lo $hi \
            > $out/solve_${nm}_sd0.log 2>&1 || { echo "$tag $nm FAILED"; return 1; }
    done
    echo "$tag SN SOLVED $(date)"
}

case $1 in
_sn) unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
   export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
   cd $REPO
   sn_solves 0 so $F/centroid_n15c_$R.eqx & sleep 30
   sn_solves 1 mx $F/centroid_n15c_$SRC.eqx & wait ;;
sn) echo "[sofix] sn start $(date)"   # usage: R=afgraft_twin SRC=afgraft_ctrl NO_CHAIN=1 OUTDIR=twinsolve NT=250000 bash dev/nersc/sofix.sh sn
   alloc sn 2 01:00:00 srun -n 1 --gpus 2 -c 64 bash "$0" _sn
   grep -h "SOLVED\|FAILED" $O/logs/salloc_sn.out
   cd $REPO && SN=1 SOFIX_O=$O JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python dev/sofix_ana.py > $O/ana_sn.log 2>&1; tail -25 $O/ana_sn.log
   echo "[sofix] SN DONE $(date)" ;;
_train) unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
   env SEED=7 TPOP=bulgedisc_g2 DT=bdg2w CT=tn15c R=$R SX=$SX $FIX bash $REPO/dev/nersc/train_chain.sh >> $O/logs/train_$R.out 2>&1 ;;
_solve) unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
   export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
   cd $REPO
   one_solve 0 so $F/centroid_n15c_$R.eqx & sleep 30
   one_solve 1 mx $F/centroid_n15c_$SRC.eqx & wait ;;
train) echo "[sofix] train start $(date)"
   for st in bulk_base bulk shear; do for e in eqx eqx.json; do
       [ -f $F/${st}_$R.$e ] || cp -p $F/${st}_$SRC.$e $F/${st}_$R.$e || { echo "[sofix] no $F/${st}_$SRC.$e"; exit 1; }
   done; done
   grep -q 'TRI:+--sx-spin0-tri' $REPO/dev/nersc/train_chain.sh && grep -q '"--sx-spin0-tri"' $REPO/bulk.py \
       && grep -q "net_t0" $REPO/models/bijections.py || { echo "[sofix] REPO lacks the size-offset / spin0_tri code FAILED"; exit 1; }
   tail -n 1 $O/logs/train_$R.out 2>/dev/null | grep -q "CHAIN DONE" \
       || alloc train 1 04:00:00 srun -n 1 --gpus 1 -c 32 bash "$0" _train
   grep -h "centroid:\|FAILED\|reported\|CHAIN DONE" $O/logs/train_$R.out | cut -c1-300
   echo "[sofix] TRAIN DONE $(date)" ;;
solve) echo "[sofix] solve start $(date)"
   if [ -n "$GATE_OVERRIDE" ] && [ -f $F/centroid_n15c_$R.failed ]; then   # 2026-11-09: user-approved diagnostic solve of a gate-failed flow
       cp -p $F/centroid_n15c_$R.failed $F/centroid_n15c_$R.eqx && cp -p $F/centroid_n15c_$R.failed.json $F/centroid_n15c_$R.eqx.json
       echo "[sofix] GATE OVERRIDE: solving the gate-failed $R (diagnostic only)"
   else
       [ -n "$NO_CHAIN" ] || tail -n 1 $O/logs/train_$R.out | grep -q "CHAIN DONE" || { echo "[sofix] chain not done FAILED"; exit 1; }
   fi
   alloc solve 2 04:00:00 srun -n 1 --gpus 2 -c 64 bash "$0" _solve
   grep -h "SOLVED\|FAILED" $O/logs/salloc_solve.out
   cd $REPO && SOFIX_O=$O JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python dev/sofix_ana.py > $O/ana.log 2>&1; tail -20 $O/ana.log
   echo "[sofix] SOLVE DONE $(date)" ;;
esac
