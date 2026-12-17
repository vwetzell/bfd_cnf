#!/bin/bash
# 2026-10-20: dev/desv_noiseless_bw32c.sh (bw32nc chain: bulk, shear, centroid + gates) on one Perlmutter GPU, seed SEED,
# r = bw32nc_s$SEED; flows to $SCRATCH/bfd_cnf_desv/flows, logs to $SCRATCH/bfd_cnf_desv/logs_$r.  Seed retrains of bw32nc.
# DT=<data tag> (default bdg2n) CT=<copies tag> (default des15c; tn15c for bdg2d) R=<flow name> SX=<Sigma_X targets>: another data set, e.g. the Harris-window test
#   (DT=bdg2h R=bwh_s6, with BFD_WEIGHT=harris BFD_POINT_SOURCE=3.976158 exported; srun passes them through).
# Usage (login node): SEED=7 nohup setsid bash dev/nersc/train_chain.sh > $SCRATCH/bfd_cnf_desv/train_s7.out 2>&1 &
#   allocates a shared interactive 1-GPU node itself (CONS overrides the constraint, T the walltime).
# 2026-10-23: shear and centroid get --noise-g (the Tweedie "template noise does not shear" term, validated 10-09),
#   G = NG (default this data set's own noiseG_<pop>_<DT>.npz).  Chains before this date ran without it.
# 2026-10-26: PURE=1 is FLOW_STRUCTURE_DERIVATION D5 (option B of section 12): pure template likelihood -- ONE bulk stage
#   (width 32, chart trained, no --jac-weight) and no --jac-weight in the shear stage; gates unchanged.  The tail penalty
#   stays (--tail-weight 1.0): it acts only on |e| past the data's max, where there are no templates (PROOF_MLE_UNBIASED
#   sec. 5 bound); without it the pure bulk piled 2.5e-5 at the E_MAX ceiling and failed the tail gate (bw32wgp_s6).
# 2026-10-26: NOCG=<any non-empty word, e.g. 1> drops --noise-g from the CENTROID stage only (section 12.12: the copy-mean
#   label's noise shear self-cancels, so the template-level term over-corrects it); shear keeps --noise-g.
# 2026-10-27: the centroid stage runs WITH CUDA graphs again: their OOM (2 GB of baked-in constants over 203 scales) went
#   with train_sigmax's `data` argument; 400-point anisotropic grid checked locally (5.9 vs 7.8 ms/step).
# 2026-10-29: MB=1 builds the bulk with the monotone spin-2 bend (bulk.py --mono-bend 1, FINAL_VALIDATION_RESULTS.md 5.10:
#   the free bend folded on 6 of 8 bulks); shear and centroid inherit it through the flow's net-size sidecar.
# 2026-10-26: G2=<weight> adds --g-resp2-weight (section 12.15: supervise the centroid stage's second-order g response).
# 2026-10-31 (RESULTS 5.17): S0T=<weight> adds bulk.py --spin0-tail-weight (no mass past twice the data's spin-0 chart
#   envelope: the base-corner runaway that failed fold-free bulks on non-finite draws); GLS=1 adds shear.py --deriv-gls
#   (deriv term as a Gaussian likelihood with a learned covariance: the shear stage's seed scatter); CV=1 adds
#   centroid.py --g-resp-cv NG (the g_resp control variate, 5.14); ERSOFT=1 reports the n=4000 e-resp gate without
#   failing on it (block A item 3: its +-3% band is tighter than its own sampling noise), the 40k Sigma_X scan still gates.
# 2026-11-01 (RESULTS 5.19): BJW=<weight> sets the second bulk stage's --jac-weight (default 5.0).  BJW=0 (with MB, S0T)
#   lets the monotone bend bend: |e| density chi2 21/28 vs 69, and on the exact truth the gls4 offset goes +1.81 -> -0.21.
# 2026-11-05 (RESULTS 5.21): the A2s2si recipe (local dev/j0b_local/scaleinv/run.sh).  Shear: GLS2=1 adds --deriv-gls2,
#   SPLIT=1 adds --shear-split 1 (R-only coefficients from their own net).  Centroid: O2=1 adds --adapter-order2 1 (the
#   adapter's decoupled second-order net; use with G2=1), SI=1 adds --sx-scale-inv 1 (centroid layers see flux and Sigma_X
#   only via nu = ln det(Sigma_X)^1/2 - 2 ln Mf: the exact scaling symmetry of centroid marginalisation).
# 2026-11-06 (RESULTS 5.21): the SETTLED recipe is the default (= local A2s2 + the net2 clip split, run as a2s2x4.sh): each
#   switch below applies when its variable is UNSET; set it empty (e.g. SPLIT=) to turn it off.  SI is WITHDRAWN (noisy
#   template labels break the Sigma_X scaling, 11-05): leave it unset.  Data defaults: the bdg2w template set, tn15c copies,
#   Sigma_X from the fixed targets.  The point-source chart constants of every current catalog are exported unless set.
# 2026-11-09 (FINAL_VALIDATION_RESULTS "Structural cause"): SO=1 adds --sx-size-offset 1 (an additive size shift in the
#   Sigma_X layer; without it the size map is a pure scaling about a fixed pivot).  Off unless set.
#   TRI=1|2 adds --sx-spin0-tri 1|2 (2: the shifts without the output-|e| input) (the three spin-0 shifts share one triangular structure; supersedes SO).  Off unless set.
# 2026-11-07 (user decision): NO point-source taper on the shear response -- E0 (shear.py --shear-edge0, default 2 = none;
#   0 = the old outer taper, 1 = e-independent terms only; models.shear.project_to_physics).  It lives in the flow's sidecar,
#   so flows trained before this date keep their taper; only new shear stages change.
# 2026-11-07 (clfix, FINAL_VALIDATION_RESULTS 5.21): the centroid copy-mean labels carry the template's sheared noise twice;
#   the centroid stage now gets BOTH --noise-g (moment part N_A; NOCG default OFF, superseding 10-26's 12.12) and
#   --copy-label-corr (recentring part N_rec; CLC=1, file CLCF built here by dev/copy_label_corr.py from the template set's
#   own copies and the image-free exact K, CLK).  Corner matched pair: m1 +13.8e-3 -> +1.7 +- 2.3e-3.
# 2026-11-09 night (FINAL_VALIDATION_RESULTS "Position-consistent response target"): AF=1 adds the centroid --resp-at-flow
#   (response labels converted to z at the flow's own copy mean).  Default off.
# 2026-11-08 (s9fix, FINAL_VALIDATION_RESULTS "s9 centroid response drift"): MIX=1 adds the centroid --mixed-batch (each
#   step spans many Sigma_X grid points instead of one): s9's response-vs-Sigma_X U-shape 1.76 -> 0.27e-3 (fig 3.3 test).
# 2026-11-08 (dissertation ch.3 "without the correction" control): SNG= drops the shear stage's --noise-g; with NOCG=1
#   (and CLC=) the centroid's control-variate path then carries no noise-G term either (--g-resp-cv none).  shear.py
#   requires the flag, so SNG= passes --noise-g none (its explicit 'no template-noise term').
: "${E0=2}" "${MB=1}" "${S0T=1.0}" "${BJW=0}" "${GLS=1}" "${GLS2=1}" "${SPLIT=1}" "${CV=1}" "${NOCG=}" "${CLC=1}" "${G2=1}" "${O2=1}" "${ERSOFT=1}" "${MIX=1}" "${SNG=1}"
export E0 MB S0T BJW GLS GLS2 SPLIT CV NOCG CLC G2 O2 ERSOFT MIX SNG
export BFD_POINT_SOURCE=${BFD_POINT_SOURCE:-3.901137} BFD_POINT_SOURCE_MC=${BFD_POINT_SOURCE_MC:-7.100407}
# The Python CLIs default to the same recipe (11-06), so every switch is passed EXPLICITLY on or off below (an empty
#   variable must still turn its flag off).  CV= is not an off switch: centroid.py requires --g-resp-cv to train.
onoff() { [ -n "$1" ] && echo "--$2" || echo "--no-$2"; }
if [ -z "$SLURM_JOB_ID" ]; then
    salloc -A m5099_g -C "${CONS:-gpu}" -q shared_interactive -N 1 --gpus 1 -c 32 -t ${T:-04:00:00} -J bfd_chain_s$SEED \
        srun -N 1 -n 1 --gpus 1 -c 32 env SEED=$SEED bash "$0"
    echo "CHAIN WRAPPER EXIT $? $(date)"; exit
fi
cd ${REPO:-~/git_repos/bfd_cnf}   # REPO: another checkout (the final validation runs from ~/git_repos/bfd_cnf_final)
export PATH=~/.conda/envs/bfd_cnf/bin:$PATH
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache
# 2026-10-27: CUDA graphs run independent kernels concurrently (scheduling only, no arithmetic change): the steps are
#   thousands of ~3 us kernels, so this is -12..-25% per step.  CB=0 restores XLA's defaults.
[ "${CB:-1}" = 1 ] && export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; SM=1.5; CUT="--template-cut 1200 1.5"; s=$SEED
POP=${TPOP:-bulgedisc_g2}; DT=${DT:-bdg2w}   # TPOP: template population (bulgedisc_g2m10 for m10v)
r=${R:-bw32o2_${DT}_s$s}; L=$B/logs_$r; mkdir -p $L
M=$D/moments_${POP}_$DT.fits; C=$D/copies_${POP}_${DT}_${CT:-tn15c}.fits; SX=${SX:-$D/targets_bdg2w_g0_1m_desv_fixed.fits}
echo "recipe $r: E0=$E0 MB=$MB S0T=$S0T BJW=$BJW GLS=$GLS GLS2=$GLS2 SPLIT=$SPLIT CV=$CV NOCG=$NOCG CLC=$CLC G2=$G2 O2=$O2 ERSOFT=$ERSOFT MIX=$MIX SNG=$SNG" \
     "SI=${SI-} PURE=${PURE-} BFD_POINT_SOURCE=$BFD_POINT_SOURCE/$BFD_POINT_SOURCE_MC M=$M C=$C SX=$SX"
NG=${NG:-$D/noiseG_${POP}_$DT.npz}; [ -f $NG ] || { echo "no noise G $NG FAILED"; exit 1; }
SNGF=none; [ -n "$SNG" ] && SNGF=$NG
CGF="--noise-g $NG"; CVG=$NG; [ -n "$NOCG" ] && { CGF=; CVG=none; }
CLK=${CLK:-$D/copy_label_K_exact.npz}; CLCF=${CLCF:-$D/copylabelcorr_${POP}_${DT}_${CT:-tn15c}.npz}
[ -n "$CLC" ] && { [ -n "$NOCG" ] && { echo "CLC needs the centroid --noise-g (unset NOCG) FAILED"; exit 1; }
                   [ -f $CLK ] || { echo "no exact K $CLK FAILED"; exit 1; }; }
cf=$F/centroid_n15c_$r.eqx; cl=$L/centroid_n15c_$r.log
gate() { python -u dev/tail_gate.py --kind $1 $2 --data $M --sx-from $SX 2>&1 | grep "tail gate" | tee -a $L/tail_gate.log | grep -q PASS; }
die() { echo "$1 FAILED $(date)"; exit 1; }
nvidia-smi -L; echo "=== bulk $r $(date)"
if [ -n "$PURE" ]; then
JW="--jac-weight 0"
[ -f $F/bulk_$r.eqx ] || { python -u bulk.py train --data $M --flow $F/bulk_$r.eqx $CUT --converge --batch 16384 --lr 3e-3 \
    --tail-weight 1.0 --ema 0.9995 --seed $s --bulk-width 32 --mono-bend ${MB:-0} --fold-weight ${FW:-0} --fold-noise ${FN:-0} --spin0-tail-weight ${S0T:-0} > $L/bulk_$r.log 2>&1 && gate bulk $F/bulk_$r.eqx; } || die bulk_$r
echo "$r bulk (pure): $(grep -h 'CONVERGED\|kept rows\|net sizes' $L/bulk_$r.log | tr '\n' ' ') $(date)"
else
JW="--jac-weight 5.0"
[ -f $F/bulk_base_$r.eqx ] || python -u bulk.py train --data $M --flow $F/bulk_base_$r.eqx --converge $CUT \
    --batch 16384 --lr 3e-3 --tail-weight 1.0 --ema 0.9995 --seed $s --mono-bend ${MB:-0} --fold-weight ${FW:-0} --fold-noise ${FN:-0} --spin0-tail-weight ${S0T:-0} \
    > $L/bulk_base_$r.log 2>&1 || die bulk_base_$r
gate bulk $F/bulk_base_$r.eqx || echo "bulk_base_$r tail gate FAIL (chart constants only; continuing as x6r)"
[ -f $F/bulk_$r.eqx ] || { python -u bulk.py train --data $M --flow $F/bulk_$r.eqx --chart-from $F/bulk_base_$r.eqx $CUT \
    --jac-weight ${BJW:-5.0} --tail-weight 1.0 --converge --batch 16384 --lr 3e-3 --ema 0.9995 --seed $s --bulk-width 32 \
    --mono-bend ${MB:-0} --fold-weight ${FW:-0} --fold-noise ${FN:-0} --spin0-tail-weight ${S0T:-0} > $L/bulk_$r.log 2>&1 && gate bulk $F/bulk_$r.eqx; } || die bulk_$r
echo "$r bulk: $(grep -h 'CONVERGED\|kept rows\|net sizes' $L/bulk_base_$r.log $L/bulk_$r.log | tr '\n' ' ') $(date)"
fi
[ -f $F/shear_$r.eqx ] || { python -u shear.py train --data $M --flow $F/shear_$r.eqx --init $F/bulk_$r.eqx $CUT $JW \
    --deriv-weight 1e4 --noise-g $SNGF $(onoff "$GLS" deriv-gls) $(onoff "$GLS2" deriv-gls2) --shear-split ${SPLIT:-0} --shear-edge0 ${E0:-0} --converge --batch 16384 --lr 6e-3 --ema 0.9995 --seed $s > $L/shear_$r.log 2>&1 \
    && gate shear $F/shear_$r.eqx; } || die shear_$r
echo "$r shear: $(grep -h 'CONVERGED\|^val nll\|net sizes' $L/shear_$r.log | tr '\n' ' ') $(date)"
cfail() { mv -f $cf ${cf%.eqx}.failed 2>/dev/null; mv -f $cf.json ${cf%.eqx}.failed.json 2>/dev/null; die "centroid_n15c_$r $1"; }
if [ ! -f $cf ]; then
    [ -z "$CLC" ] || [ -f $CLCF ] || { python -u dev/copy_label_corr.py build $CLK $M $C $SX $CLCF 2>&1 | grep -v Warning \
        > $L/copy_label_corr_$r.log; grep -q "BUILD DONE" $L/copy_label_corr_$r.log; } || die "copy_label_corr build ($CLCF)"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python -u centroid.py train-sigmax \
        --multi-scale --anisotropic --n-aniso 400 --aniso-max 0.10 --scale-margin $SM --copies $C --train-data $M $CUT \
        --init $F/shear_$r.eqx --flow $cf --steps 200000 --batch 8192 --seed $s \
        --g-resp-weight 1.0 --g-resp-grid --adapter $CGF ${CV:+--g-resp-cv $CVG} --g-resp2-weight ${G2:-0} \
        --adapter-order2 ${O2:-0} ${SI:+--sx-scale-inv 1} ${SO:+--sx-size-offset 1} ${TRI:+--sx-spin0-tri $TRI} ${CLC:+--copy-label-corr $CLCF} ${MIX:+--mixed-batch} ${AF:+--resp-at-flow} > $cl 2>&1 || cfail train
    [ -z "$CLC" ] || grep -q -- "--copy-label-corr:" $cl || cfail "copy-label-corr not applied"
    gate centroid $cf || cfail "tail gate"
    er=$(awk '/ellipticity response/ {print $NF}' $cl | tail -1)
    awk -v x="$er" 'BEGIN {exit !(x > 0.97 && x < 1.03)}' || { [ -n "$ERSOFT" ] && echo "e-response gate (ratio $er) outside 0.97-1.03: reported, not failed (ERSOFT)"; } \
        || cfail "e-response gate (ratio $er)"
    python -u dev/eresp_scan.py $C $M $cf $CUT 2>&1 | grep -v -e Warning -e log_den > $L/eresp_scan_c_$r.log
    [ ${PIPESTATUS[0]} = 0 ] || cfail "Sigma_X scan gate"   # 10-31: the pipe's status was grep's, so a FAIL never stopped a chain
    echo "$r centroid: e-resp $er; $(tail -1 $L/eresp_scan_c_$r.log); $(grep -h 'net sizes' $cl) $(date)"
fi
echo "=== CHAIN DONE $r $(date)"
