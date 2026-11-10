#!/bin/bash
# 2026-11-08: does the s9 centroid flow's drift of the mean shear response with Delta Sigma_X (dissertation fig 3.3:
# flow - copies -0.17 -> -0.66 -> +1.10e-3 over sizes 1/1.5 -> 1 -> 1.5, against <= 0.25 for s7 and s10) go away with
# (mix) --mixed-batch, (mdd) --resp-mdd-weight 10, (both) both?  Centroid stage ONLY, from the frozen clfix4 shear stage
# shear_bw32cl_bdg2w21_s9, same seed (9, so the same Sigma_X cloud), otherwise exactly clfix4's centroid command
# (train_chain.sh defaults: CV, G2=1, O2=1, --noise-g, --copy-label-corr from the set's own copylabelcorr file).
# Flows: $F/centroid_n15c_s9fix<v>_bdg2w21_s9.eqx.  Gates as train_chain.sh (tail gate fails; e-resp reported; Sigma_X scan fails).
# Allocation: shared_interactive (2-job pool): one 2-GPU job (mix, mdd) and one 1-GPU job (both); ~0.75 node-h.
# PRE-AGREED (2026-11-08, before any result): on fig 3.3's grid (dev/resp_vs_sigmax.py, NG=500000 ELL=1, run locally),
#   a variant FIXES the drift if its flow - copies stays within +-0.3e-3 of its own size-1 value at all 7 sizes
#   (s7 stays within 0.25, s10 within 0.15; the original s9 spans 1.8).  Also reported: the size-1 value and the gates.
# Usage (login node, from ~/git_repos/bfd_cnf_cl): nohup setsid bash dev/nersc/s9fix.sh > $SCRATCH/bfd_cnf_desv/s9fix/all.out 2>&1 &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/s9fix; export REPO=${REPO:-~/git_repos/bfd_cnf_cl}
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
T=bdg2w21; S=9; R0=bw32cl_${T}_s$S
mkdir -p $O
task() {   # one variant on one GPU
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    cd $REPO; export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
    export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
    local v=$1 extra r M C NG CLCF SX cf cl
    case $v in mix) extra="--mixed-batch" ;; mdd) extra="--resp-mdd-weight 10" ;; both) extra="--mixed-batch --resp-mdd-weight 10" ;; esac
    r=s9fix${v}_${T}_s$S; M=$D/moments_bulgedisc_g2_$T.fits; C=$D/copies_bulgedisc_g2_${T}_tn15c.fits
    NG=$D/noiseG_bulgedisc_g2_$T.npz; CLCF=$D/copylabelcorr_bulgedisc_g2_${T}_tn15c.npz
    SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits; cf=$F/centroid_n15c_$r.eqx; cl=$O/centroid_n15c_$r.log
    fail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; echo "$v $r: $1 FAILED $(date)"; }
    [ -f $cf ] && { echo "$v $r: exists"; return; }
    echo "$v $r: start on $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-?} $(date)"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 400 --aniso-max 0.10 --scale-margin 1.5 --copies $C --train-data $M \
        --template-cut 1200 1.5 --init $F/shear_$R0.eqx --flow $cf --steps 200000 --batch 8192 --seed $S \
        --g-resp-weight 1.0 --g-resp-grid --adapter --noise-g $NG --g-resp-cv $NG --g-resp2-weight 1 --adapter-order2 1 \
        --copy-label-corr $CLCF $extra > $cl 2>&1 || { fail train; return; }
    grep -q -- "--copy-label-corr:" $cl || { fail "copy-label-corr not applied"; return; }
    python -u dev/tail_gate.py --kind centroid $cf --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $O/tail_gate.log \
        | grep -q PASS || { fail "tail gate"; return; }
    local er; er=$(awk '/ellipticity response/ {print $NF}' $cl | tail -1)
    python -u dev/eresp_scan.py $C $M $cf --template-cut 1200 1.5 2>&1 | grep -v -e Warning -e log_den > $O/eresp_scan_c_$r.log
    [ ${PIPESTATUS[0]} = 0 ] || { fail "Sigma_X scan gate"; return; }
    echo "$v $r: DONE e-resp $er; $(tail -1 $O/eresp_scan_c_$r.log); $(grep 'resp MDD \[final\]' $cl) $(date)"
}
case $1 in
_task) task $2 ;;
_two) srun -n 1 --gpus 1 -c 32 --exact bash "$0" _task mix & sleep 20
      srun -n 1 --gpus 1 -c 32 --exact bash "$0" _task mdd & wait ;;
*) [ -f $D/copylabelcorr_bulgedisc_g2_${T}_tn15c.npz ] && [ -f $F/shear_$R0.eqx ] || { echo "inputs missing FAILED"; exit 1; }
   grep -q "mixed-batch" $REPO/centroid.py && grep -q "resp-mdd-weight" $REPO/centroid.py || { echo "REPO lacks options FAILED"; exit 1; }
   alloc() {   # $1 = gpus, $2 = what to run; a refused submission (job limit) is retried every 5 min
       for t in $(seq 36); do
           salloc -A m5099_g -C gpu -q shared_interactive -N 1 --gpus $1 -c $((32 * $1)) -t 04:00:00 -J bfd_s9fix_$1 \
               bash -c "$2" > $O/salloc_$1.out 2>&1
           grep -q "salloc: error" $O/salloc_$1.out || break; sleep 300
       done; grep -v -e Warning $O/salloc_$1.out | grep -E "^(mix|mdd|both) |salloc: error"; }
   alloc 2 "bash $0 _two" & sleep 30
   alloc 1 "srun -n 1 --gpus 1 -c 32 bash $0 _task both" & wait
   echo "[s9fix] DONE $(date)" ;;
esac
