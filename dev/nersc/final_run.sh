#!/bin/bash
# 2026-10-27: FINAL_VALIDATION_PLAN.md block A on INTERACTIVE allocations (both interactive slots; limits: 4 h, 4 nodes
# per job, 2 jobs).  Code runs from the frozen checkout ~/git_repos/bfd_cnf_final, never ~/git_repos/bfd_cnf.
#   K = 4 flows, flow k on template set k (bdg2w + 3 new independent 500k sets, render seeds 20-22), wgd recipe
#     (G2=1 NOCG=1, tn15c copies), training seed 6+k, every gate in train_chain.sh;
#   targets: real desv_fixed realisations seeds 3-10 (g1 +-0.02), plus seeds 7, 8 at g2 +-0.02 and g1 +-0.05;
#   solves: every flow x every population through full1m.sbatch (shards, merge, full90k sd0-15, sel20k, cv6win),
#     --deconvolve-sigmax, no --template-noise-g, selection terms shared per flow through the sel cache.
# Accounts: GACC (default des_g) for GPU, CACC (default des) for CPU (10-27: m5099_g had too few node-hours left).
# Subcommands (run from a login node, inside tmux; each holds its allocation until its work is done):
#   render         CPU, 4 nodes, ~1 h: nodes 0-2 render template sets 2-4 (dev/nersc/render_set.sbatch), node 3 the targets
#   train K...     GPU chains for flows K (1-4), one per GPU: <= 2 flows on shared_interactive, else one interactive node
#   solve          GPU, N (4) nodes, T (04:00:00): each node takes queue items until none fit before the allocation ends
#   status         what exists / is done / failed / claimed
# Schedule: `all` (the conductor) runs render | train 1, then train 2 3 4, and solve allocations in both slots until done.
#   A killed item is re-run by the next `solve`; a FAILED one never automatically.  Flows count once CHAIN DONE.
B=$SCRATCH/bfd_cnf_desv; D=$B/data; FV=${FV:-$B/final}; export REPO=${REPO:-~/git_repos/bfd_cnf_final}   # final4.sh overrides
# Chart constants of the 10-21 bfd window, for EVERY stage (training, gates, solves): the 10-27 first attempt trained four
# chains on bias.py's old default 3.692575 and solved at 3.901137 -- R_s 2.7 instead of 0.1.
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
SETS=(bdg2w bdg2w20 bdg2w21 bdg2w22)                   # flow k <- ${SETS[k-1]}; render seed = the tag's number (bdg2w: 0)
POPS=(fixed fixeds4 fixeds5 fixeds6 fixeds7 fixeds8 fixeds9 fixeds10 fixeds7g2 fixeds8g2 fixeds7g05 fixeds8g05)
SX=$D/targets_bdg2w_g0_1m_desv_fixed.fits             # Sigma_X targets for the tail gates (wgd's)
fname() { echo ${PFX:-bw32wgd}_${SETS[$1-1]}_s$((6 + $1)); }    # flow k's run name
mkdir -p $FV/logs $FV/claims $FV/runs

nopmi() {   # this step's PMI env makes every process that imports bfd (mpi4py, bfd/integrate.py) try to join the 4-rank
    # srun step in MPI_Init: the 10-27 render hung there.  Without it MPI starts as a singleton, as under sbatch.
    unset $(compgen -e | grep -E '^(PMI_|PMIX_|PALS_)')
}

render_node() {   # one per CPU node (SLURM_NODEID 0-3)
    nopmi
    if [ $SLURM_NODEID -lt 3 ]; then
        local t=${SETS[$SLURM_NODEID + 1]}
        SEED=${t#bdg2w} TAG=$t bash $REPO/dev/nersc/render_set.sbatch > $FV/logs/render_$t.log 2>&1
        echo "set $t: $(tail -1 $FV/logs/render_$t.log)"; return
    fi
    # targets: render_set.sbatch's environment (node-local copy of the env, bfd and imsims; see there why)
    local E=/tmp/bfd_env; mkdir -p $E /tmp/bfd_py
    tar -xf $B/bfd_env_cpu.tar -C $E && rsync -a $B/bfd_pkg/bfd ~/git_repos/bfd_cnf_imsims/imsims /tmp/bfd_py/ \
        || { echo "env copy FAILED"; return 1; }
    export PATH=$E/bin:$PATH PYTHONPATH=/tmp/bfd_py OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
    unset BFD_WEIGHT BFD_KDERIVS; export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407
    python -c "import bfd, numpy as np; assert np.allclose(bfd.KBlackmanHarris.coeffs, [0.34, 0.4825, 0.16, 0.0175])" \
        || { echo "bfd window is not the 10-21 one FAILED"; return 1; }
    local k arm g1 g2 f   # dev/desv_bdg2w_realseeds.sh's FIXED recipe; the arms of one seed share galaxies and noise
    for spec in 7:g0:0:0 7:g1p02:0.02:0 7:g1m02:-0.02:0 8:g0:0:0 8:g1p02:0.02:0 8:g1m02:-0.02:0 \
                9:g0:0:0 9:g1p02:0.02:0 9:g1m02:-0.02:0 10:g0:0:0 10:g1p02:0.02:0 10:g1m02:-0.02:0 \
                7:g2p02:0:0.02 7:g2m02:0:-0.02 8:g2p02:0:0.02 8:g2m02:0:-0.02 \
                7:g1p05:0.05:0 7:g1m05:-0.05:0 8:g1p05:0.05:0 8:g1m05:-0.05:0; do
        IFS=: read -r k arm g1 g2 <<< "$spec"; f=$D/targets_bdg2w_${arm}_1m_desv_fixeds$k.fits
        [ -f $f ] && continue
        python -u -m imsims.sim --n 1000000 --seed $k --pop bulgedisc_g2 --noise-sigma 2.289 --psf-e1 0 --psf-e2 0 \
            --psf-sigma 0.40 --obs-sd 0 0 0 0 --add-noise --g1 $g1 --g2 $g2 --nproc 256 --out ${f%.fits}_tmp.fits 2>&1 \
            | grep -v Warning >> $FV/logs/targets.log && mv ${f%.fits}_tmp.fits $f || { echo "targets $arm s$k FAILED"; return 1; }
        echo "targets $arm s$k $(date)" >> $FV/logs/targets.log
    done
    echo "TARGETS DONE $(date)"
}

train_node() {   # flows "$@", one per visible GPU
    nopmi
    local i=0 k t r pids=()
    for k in "$@"; do
        t=${SETS[$k-1]}; r=$(fname $k)
        for f in moments_bulgedisc_g2_$t.fits copies_bulgedisc_g2_${t}_tn15c.fits; do
            [ -f $D/$f ] || { echo "flow $k: no $f FAILED"; continue 2; }
        done   # no noise G yet: render_set's step 3 + pre-flight here
        [ -f $D/noiseG_bulgedisc_g2_$t.npz ] || NP=128 SEED=${t#bdg2w} TAG=$t bash $REPO/dev/nersc/render_set.sbatch \
            > $FV/logs/render2_$t.log 2>&1 || { echo "flow $k: noise G FAILED"; continue; }
        CUDA_VISIBLE_DEVICES=$i G2=1 NOCG=1 SEED=$((6 + k)) TPOP=bulgedisc_g2 DT=$t CT=tn15c R=$r SX=$SX \
            bash $REPO/dev/nersc/train_chain.sh > $FV/logs/train_$r.out 2>&1 &
        pids+=($!); i=$((i + 1)); sleep 30
    done
    wait "${pids[@]}"
    for k in "$@"; do echo "flow $k: $(tail -1 $FV/logs/train_$(fname $k).out)"; done
}

items() {   # population-major, so concurrent nodes work on different flows (no waiting on one flow's selection cache)
    local p k; for p in "${POPS[@]}"; do for k in 1 2 3 4; do echo $k:$p; done; done
}

runnable() {   # item flow k, population p: not done or failed, flow trained, targets rendered
    local k=$1 p=$2 it=$(fname $1)__$2 arm=g1p02 base
    [ -f $FV/claims/$it.done ] || [ -f $FV/claims/$it.failed ] && return 1
    grep -qs "CHAIN DONE" $FV/logs/train_$(fname $k).out || return 1
    [[ $p == *g2 ]] && arm=g2p02; [[ $p == *g05 ]] && arm=g1p05
    base=${p%g2}; base=${base%g05}; [ -f $D/targets_bdg2w_${arm}_1m_desv_$base.fits ]
}

solve_node() {
    nopmi
    local end k p r it out
    end=$(date -d "$(scontrol show job $SLURM_JOB_ID | grep -oP 'EndTime=\K\S+')" +%s)
    if [ $SLURM_NODEID = 0 ]; then   # claims left by dead allocations, cleared once, before any node of this one claims
        for c in $FV/claims/*/; do
            [ -f $c/job ] && ! squeue -h -j $(cat $c/job) 2>/dev/null | grep -q . && rm -rf $c && echo "stale claim ${c%/} cleared"
        done
        touch $FV/claims/.clean_$SLURM_JOB_ID
    fi
    until [ -f $FV/claims/.clean_$SLURM_JOB_ID ]; do sleep 5; done
    for it in $(items); do
        IFS=: read -r k p <<< "$it"; r=$(fname $k); it=${r}__$p
        runnable $k $p || continue
        [ $(( $(date +%s) + ${ITEM_MIN:-45} * 60 )) -lt $end ] || { echo "node $SLURM_NODEID: no time left for $it"; break; }
        mkdir $FV/claims/$it 2>/dev/null || continue                              # another node has it
        [ -f $FV/claims/$it.done ] || [ -f $FV/claims/$it.failed ] && { rmdir $FV/claims/$it; continue; }   # it just finished
        echo $SLURM_JOB_ID > $FV/claims/$it/job; echo "node $SLURM_NODEID ($(hostname)): $it $(date)"
        out=$FV/runs/$r/$p; rm -rf $out; mkdir -p $out
        ( export POP=bulgedisc_g2w_1m_desv_$p R=$out FLOW=$B/flows/centroid_n15c_$r.eqx NOISEG= \
                 TD=$D/moments_bulgedisc_g2_${SETS[$k-1]}.fits EXTRA=--deconvolve-sigmax
          [[ $p == *g05 ]] && EXTRA+=" --g 0.05"
          [[ $p == *g2 ]] && export BFD_G_AXIS=2
          export JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES=none   # XLA's autotune cache on Lustre hung compiles (10-28)
          export SOLVES="$(for s in $(seq 4 15); do printf 'full90k_sd%d:%d:2.2:3.5:2200:90000 ' $s $s; done)"
          export PATH=~/.conda/envs/bfd_cnf/bin:$PATH BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407
          unset BFD_WEIGHT BFD_KDERIVS
          bash $REPO/dev/nersc/full1m.sbatch ) > $FV/logs/$it.out 2>&1
        if grep -q "FULL1M DONE" $FV/logs/$it.out && [ $(cat $out/solve_*.log | grep -c "windowed, corrected:") = 18 ]; then
            touch $FV/claims/$it.done
        else
            touch $FV/claims/$it.failed; echo "node $SLURM_NODEID: $it FAILED (see $FV/logs/$it.out)"
        fi
        rm -rf $FV/claims/$it
    done
    echo "node $SLURM_NODEID done $(date)"
}

status() {
    local k t f p n=0 d=0 x=0
    for t in "${SETS[@]}"; do
        printf '%-8s' $t; for f in moments_bulgedisc_g2_$t.fits copies_bulgedisc_g2_${t}_tn15c.fits noiseG_bulgedisc_g2_$t.npz; do
            [ -f $D/$f ] && printf ' %s' ${f%%_*} || printf ' (no %s)' ${f%%_*}; done; echo
    done
    echo "targets: $(ls $D | grep -cE 'targets_bdg2w_g(0|1p02|1m02|2p02|2m02|1p05|1m05)_1m_desv_fixeds(7|8|9|10)\.fits') of 20 new files"
    for k in 1 2 3 4; do f=$B/flows/centroid_n15c_$(fname $k).eqx; echo "flow $k $(fname $k): $([ -f $f ] && echo trained || echo -)"; done
    for it in $(items); do IFS=: read -r k p <<< "$it"; it=$(fname $k)__$p; n=$((n + 1))
        [ -f $FV/claims/$it.done ] && d=$((d + 1)); [ -f $FV/claims/$it.failed ] && { x=$((x + 1)); echo "FAILED $it"; }
        [ -d $FV/claims/$it ] && echo "running $it (job $(cat $FV/claims/$it/job))"; done
    echo "solves: $d done, $x failed, of $n"
}

ready() {   # runnable solve items nobody has claimed
    local k p it n=0
    for it in $(items); do IFS=: read -r k p <<< "$it"
        [ -d $FV/claims/$(fname $k)__$p ] || ! runnable $k $p || n=$((n + 1)); done
    echo $n
}

run() {   # bash $0 "$@" in the foreground; a refused submission (per-user job limit) is retried every 5 min
    local o=$FV/logs/all_$1_$(date +%s).out
    for t in $(seq 100); do
        bash "$0" "$@" > $o 2>&1; grep -q "salloc: error" $o || return 0
        echo "[all] $* refused: $(grep -m1 'salloc: error' $o); retry in 5 min $(date)"; sleep 300
    done
}

loop() {   # $1: label; one solve allocation after another while work can still appear
    local n
    while :; do
        n=$(ready)
        if [ $n = 0 ]; then
            kill -0 $p1 2>/dev/null || kill -0 $p2 2>/dev/null || [ -n "$(ls -d $FV/claims/*/ 2>/dev/null)" ] \
                || squeue -h -u $USER -o %j | grep -q bfd_final_train || break   # also chains run outside `all`
            sleep 300; continue
        fi
        export N=$((n < 4 ? n : 4)); echo "[all] solve $1: $n items ready, N=$N $(date)"; run solve
        [ $(ready) -lt $n ] || { echo "[all] solve $1: allocation finished no item; wait 5 min $(date)"; sleep 300; }
    done
    echo "[all] solve loop $1 done $(date)"
}

all() {   # the whole schedule in the header, unattended
    echo "[all] start $(date)"
    if [ $(status | grep -c "(no ") = 0 ] && status | grep -q "targets: 20 of 20"; then   # everything rendered already
        # one chain per node: 3-4 chains sharing a node ran ~5x slower each (10-28, GPUs at 99%), so a node each
        ( run trainsep ${FLOWS:-1 2 3 4}; echo "[all] train ${FLOWS:-1 2 3 4} done $(date)" ) & p1=$!; p2=$p1
    else
    ( run render; echo "[all] render done $(date)"; run train 2 3 4; echo "[all] train 2 3 4 done $(date)" ) & p1=$!
    ( run train 1; echo "[all] train 1 done $(date)" ) & p2=$!
    fi
    until [ $(ready) -gt 0 ] || ! kill -0 $p2 2>/dev/null; do sleep 120; done   # the first flow done (any)
    loop A & la=$!
    wait $p1; loop B & lb=$!
    wait $p2 $la $lb
    status; echo "[all] FINAL RUN DONE $(date)"
}

case $1 in
render) salloc -A ${CACC:-des} -C cpu -q interactive -N 4 -t ${T:-02:00:00} -J bfd_final_render \
            srun -N 4 --ntasks-per-node 1 -c 256 --cpu-bind=none bash "$0" _render ;;
_render) render_node ;;
train)  shift; [ $# -ge 1 ] || { echo "usage: $0 train K..."; exit 1; }
        if [ $# -le 2 ]; then q=(-q shared_interactive); g=(--gpus $# -c $((32 * $#)));
        else q=(-q interactive); g=(--gpus-per-node 4 -c 128); fi
        salloc -A ${GACC:-des_g} -C gpu "${q[@]}" "${g[@]}" -N 1 -t ${T:-04:00:00} -J bfd_final_train \
            srun -N 1 -n 1 "${g[@]}" --cpu-bind=none bash "$0" _train "$@" ;;
_train) shift; train_node "$@" ;;
trainsep) shift; salloc -A ${GACC:-des_g} -C gpu -q interactive -N $# --gpus-per-node 4 -t ${T:-03:00:00} -J bfd_final_train \
            srun -N $# --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _trainsep "$@" ;;
_trainsep) shift; k=("$@"); train_node ${k[$SLURM_NODEID]} ;;
solve)  salloc -A ${GACC:-des_g} -C "gpu&hbm40g" -q interactive -N ${N:-4} --gpus-per-node 4 -t ${T:-04:00:00} -J bfd_final_solve \
            srun -N ${N:-4} --ntasks-per-node 1 --gpus-per-node 4 -c 128 --cpu-bind=none bash "$0" _solve ;;
_solve) solve_node ;;
status) status ;;
all)    all ;;   # nohup setsid bash dev/nersc/final_run.sh all > $SCRATCH/bfd_cnf_desv/final/all.out 2>&1 < /dev/null &
solveall) loop A & sleep 120; loop B & wait; status; echo "[solveall] DONE $(date)" ;;   # final4.sh: both slots, no training
*) sed -n 2,20p "$0"; exit 1 ;;
esac
###############
echo "FINAL_RUN $1 EXIT $? $(date)"
