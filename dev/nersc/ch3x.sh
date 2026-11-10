#!/bin/bash
# 2026-11-08 (user-approved plan: fill dissertation chapter 3): the runs beside mx4 (DES-depth mix flows, dev/nersc/mx4.sh).
#   n  HIGH-S/N templates, K = 1: full chain on bdg2nw (template noise 0.093, des15c copies), current recipe (MIX=1),
#      R = bw32mxn_bdg2nw_s7.  Pops fixed fixeds4 fixeds7 fixeds7g05 psfy6; S/N-bin solves (S/N = Mf / 235.18:
#      9-20, 20-60, 60-380 -> Mf 2200-4704-14111-90000) on fixed / fixeds4 / fixeds7, selection seeds 0-3.
#   x  the same flow WITHOUT the centroid stage (bias.py --no-centroid on shear_bw32mxn_bdg2nw_s7.eqx), psfy6 only:
#      the PSF-leakage slope without centroid marginalisation.
#   u  DES depth WITHOUT the template-noise corrections: bdg2w s7, bulks = clfix4's bw32cl, shear (SNG=) and centroid
#      (NOCG=1 CLC= -> --g-resp-cv none) retrained, R = bw32mxu_bdg2w_s7; pop fixed (paired with mx4's bw32mx s7).
#   taper  RESOLVE of mx4's fixed runs at --window-taper 0.025 75, full90k sd0-3 (step widths halved).
# Gates as train_chain.sh (CHAIN DONE).  Results: dev/final_analysis_ch3.py.  Rule for the chapter's sentences (pre-agreed):
#   PASS iff |m1(g->0)| + 2 sigma <= 1e-3 (full90k).
# Usage (login node, from ~/git_repos/bfd_cnf_cl; the user's OK = the approved plan):
#   nohup setsid bash dev/nersc/ch3x.sh train > $SCRATCH/bfd_cnf_desv/ch3x/train.out 2>&1 < /dev/null &
#   nohup setsid bash dev/nersc/ch3x.sh solve > $SCRATCH/bfd_cnf_desv/ch3x/solve.out 2>&1 < /dev/null &
#   nohup setsid bash dev/nersc/ch3x.sh taper > $SCRATCH/bfd_cnf_desv/ch3x/taper.out 2>&1 < /dev/null &
B=$SCRATCH/bfd_cnf_desv; D=$B/data; F=$B/flows; O=$B/ch3x; export REPO=~/git_repos/bfd_cnf_cl
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407 MIX=1; unset BFD_WEIGHT BFD_KDERIVS
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits
RN=bw32mxn_bdg2nw_s7; RU=bw32mxu_bdg2w_s7; RX=bw32mxn_nocen_bdg2nw_s7; SRC=bw32cl_bdg2w_s7
SNB=(sn1:2200:4704 sn2:4704:14111 sn3:14111:90000)
state() { tail -n 1 $O/logs/train_$1.out 2>/dev/null; }
mkdir -p $O/logs $O/claims $O/runs

chain() {   # one chain on one GPU (an srun step)
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    case $1 in
    n) env SEED=7 TPOP=bulgedisc_g2 DT=bdg2nw CT=des15c R=$RN SX=$SX bash $REPO/dev/nersc/train_chain.sh >> $O/logs/train_$RN.out 2>&1 ;;
    u) env SEED=7 TPOP=bulgedisc_g2 DT=bdg2w CT=tn15c R=$RU SX=$SX SNG= NOCG=1 CLC= \
           bash $REPO/dev/nersc/train_chain.sh >> $O/logs/train_$RU.out 2>&1 ;;
    esac
}

solve_flow() {   # inside a 1-node allocation; env TAG FLOWF TDS XTRA SN, RUN_POPS = the pops of this allocation
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
    cd $REPO
    local p out sv k n
    for p in $RUN_POPS; do
        [ -f $O/claims/${TAG}__$p.done ] && continue
        echo "$TAG $p start $(date)"; out=$O/runs/$TAG/$p; rm -rf $out; mkdir -p $out
        sv="$(for x in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $x $x; done)"
        if [ -n "$SN" ] && [[ $p != *g05 && $p != psfy6 ]]; then
            for k in "${SNB[@]}"; do IFS=: read -r nm lo hi <<< "$k"
                sv+="$(for x in 0 1 2 3; do printf '%s_sd%d:%d:2.2:3.5:%s:%s ' $nm $x $x $lo $hi; done)"; done
        fi
        n=$((6 + $(wc -w <<< "$sv")))
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$FLOWF NOISEG= TD=$D/moments_bulgedisc_g2_$TDS.fits EXTRA="$XTRA" SOLVES="$sv"
          [[ $p == *g05 ]] && EXTRA+=" --g 0.05"
          bash $REPO/dev/nersc/full1m.sbatch ) > $O/logs/${TAG}__$p.out 2>&1
        if grep -q "FULL1M DONE" $O/logs/${TAG}__$p.out && [ $(cat $out/solve_*.log | grep -c "windowed, corrected:") = $n ]; then
            touch $O/claims/${TAG}__$p.done; echo "$TAG $p SOLVED $(date)"
        else
            echo "$TAG $p SOLVE FAILED $(date)"
        fi
    done
}

taper_node() {   # RESOLVE of mx4's fixed runs with the smooth-step widths halved, 4 flows in turn
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
    export PATH=~/.conda/envs/bfd_cnf/bin:$PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none
    cd $REPO
    local r t
    for r in bw32mx_bdg2w_s7 bw32mx_bdg2w20_s8 bw32mx_bdg2w21_s9 bw32mx_bdg2w22_s10; do
        [ -f $O/claims/taper_$r.done ] && continue
        t=${r#bw32mx_}; t=${t%_s*}
        ( export RESOLVE=1 POP=bulgedisc_g2w_1m_desv_fixed R=$B/mx4/runs/$r/fixed FLOW=$F/centroid_n15c_$r.eqx NOISEG= \
                 TD=$D/moments_bulgedisc_g2_$t.fits EXTRA="--window-taper 0.025 75" \
                 SOLVES="$(for x in 0 1 2 3; do printf 'half_sd%d:%d:2.2:3.5:2200:90000 ' $x $x; done)"
          bash $REPO/dev/nersc/full1m.sbatch ) > $O/logs/taper_$r.out 2>&1
        [ $(cat $B/mx4/runs/$r/fixed/solve_half_sd*.log 2>/dev/null | grep -c "windowed, corrected:") = 4 ] \
            && { touch $O/claims/taper_$r.done; echo "taper $r SOLVED $(date)"; } || echo "taper $r FAILED $(date)"
    done
}

alloc() {   # name qos nodes/gpus walltime command...: allocation retried every 5 min while refused (up to 6 h)
    local nm=$1 q=$2 res=$3 wt=$4; shift 4
    for t in $(seq 72); do
        salloc -A m5099_g -C gpu -q $q $res -t $wt -J bfd_ch3x_$nm "$@" > $O/logs/salloc_$nm.out 2>&1
        grep -q "salloc: error" $O/logs/salloc_$nm.out || return; sleep 300
    done
}

flow_loop() {   # TAG FLOWF TDS XTRA SN, then the pop groups (one 4-h interactive node each)
    export TAG=$1 FLOWF=$2 TDS=$3 XTRA=$4 SN=$5; shift 5
    local grp
    for grp in "$@"; do
        export RUN_POPS="$grp"
        alloc ${TAG}_${grp%% *} interactive "-N 1 --gpus-per-node 4" 04:00:00 \
            srun -N 1 -n 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _solve
        grep -h "SOLVED\|FAILED" $O/logs/salloc_${TAG}_${grp%% *}.out
    done
}

preflight() {
    local ok=1 f
    for f in $D/moments_bulgedisc_g2_bdg2nw.fits $D/copies_bulgedisc_g2_bdg2nw_des15c.fits $D/noiseG_bulgedisc_g2_bdg2nw.npz \
             $D/copy_label_K_exact.npz $D/moments_bulgedisc_g2_bdg2w.fits $D/copies_bulgedisc_g2_bdg2w_tn15c.fits \
             $D/noiseG_bulgedisc_g2_bdg2w.npz $F/bulk_base_$SRC.eqx $F/bulk_$SRC.eqx; do
        [ -f $f ] || { echo "MISSING $f"; ok=0; }
    done
    for p in fixed fixeds4 fixeds7 psfy6; do ls $D/targets_bdg2w_*_1m_desv_$p.fits > /dev/null 2>&1 || { echo "MISSING targets $p"; ok=0; }; done
    grep -q '"${SNG=1}"' $REPO/dev/nersc/train_chain.sh && grep -q 'CVG=none' $REPO/dev/nersc/train_chain.sh \
        && grep -q '"${MIX=1}"' $REPO/dev/nersc/train_chain.sh && grep -q -- "--mixed-batch" $REPO/centroid.py \
        && grep -q '"--centroid"' $REPO/bias.py && grep -q '"--window-taper"' $REPO/bias.py \
        || { echo "REPO $REPO is not the ch3x tree"; ok=0; }
    ( cd $REPO && JAX_PLATFORMS=cpu ~/.conda/envs/bfd_cnf/bin/python -c "import bias; assert all('bulgedisc_g2w_1m_desv_' + p in bias.CATALOGS for p in 'fixed fixeds4 fixeds7 fixeds7g05 psfy6'.split())" ) \
        || { echo "bias.py population table incomplete"; ok=0; }
    [ $ok = 1 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; return 1; }
}

case $1 in
_chain) chain $2 ;;
_some) shift; for k in "$@"; do srun -n 1 --gpus 1 -c 32 --exact bash "$0" _chain $k & sleep 20; done; wait ;;
_solve) solve_flow ;;
_taper) taper_node ;;
preflight) preflight ;;
train) echo "[ch3x] train start $(date)"; preflight || exit 1
   for e in eqx eqx.json; do for st in bulk_base bulk; do
       [ -f $F/${st}_$RU.$e ] || cp -p $F/${st}_$SRC.$e $F/${st}_$RU.$e || { echo "[ch3x] no $F/${st}_$SRC.$e"; exit 1; }
   done; done
   w=; state $RN | grep -q "CHAIN DONE" || w="$w n"; state $RU | grep -q "CHAIN DONE" || w="$w u"; nw=$(echo $w | wc -w)
   [ $nw = 0 ] || alloc train shared_interactive "-N 1 --gpus $nw -c $((32 * nw))" 04:00:00 bash "$0" _some $w
   for r in $RN $RU; do echo "  $r: $(state $r)"
       grep -h " bulk:\| shear:\| centroid:\|FAILED\|reported" $O/logs/train_$r.out | cut -c1-260 | sed 's/^/    /'; done
   echo "[ch3x] TRAIN DONE $(date)" ;;
solve) echo "[ch3x] solve start $(date)"; preflight || exit 1
   state $RN | grep -q "CHAIN DONE" && state $RU | grep -q "CHAIN DONE" || { echo "[ch3x] chains not done FAILED"; exit 1; }
   flow_loop $RN $F/centroid_n15c_$RN.eqx bdg2nw "" 1 "fixed fixeds4" "fixeds7 fixeds7g05" "psfy6" &
   sleep 60; flow_loop $RX $F/shear_$RN.eqx bdg2nw "--no-centroid" "" "psfy6" &
   sleep 60; flow_loop $RU $F/centroid_n15c_$RU.eqx bdg2w "" "" "fixed" &
   wait
   echo "[ch3x] $(ls $O/claims/*__*.done 2>/dev/null | wc -l)/8 solved"; echo "[ch3x] SOLVE DONE $(date)" ;;
solve_rx) echo "[ch3x] solve_rx start $(date)"   # rerun of the no-centroid psfy6 solve after the bias.py sigma_x=None fix
   flow_loop $RX $F/shear_$RN.eqx bdg2nw "--no-centroid" "" "psfy6"; echo "[ch3x] SOLVE_RX DONE $(date)" ;;
taper) echo "[ch3x] taper start $(date)"
   alloc taper interactive "-N 1 --gpus-per-node 4" 02:00:00 srun -N 1 -n 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _taper
   grep -h "SOLVED\|FAILED" $O/logs/salloc_taper.out; echo "[ch3x] TAPER DONE $(date)" ;;
esac
