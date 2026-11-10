#!/bin/bash
# 2026-10-16: run dev/nersc/full1m.sbatch on an INTERACTIVE-QOS GPU node (starts faster than regular);
# the allocation ends when the script does.  If the regular-queue copy REGJOB already started, do nothing;
# otherwise cancel it first so the work never runs twice.
# REGJOB may be ""; env (RESOLVE, R, T) passes through to the node; CONS overrides the node constraint (e.g. gpu).
# Usage (login node):  nohup setsid bash dev/nersc/full1m_interactive.sh REGJOB > $SCRATCH/bfd_cnf_desv/full1m_interactive.out 2>&1 &
cd ~/git_repos/bfd_cnf
REG=$1
salloc -A m5099_g -C "${CONS:-gpu&hbm40g}" -q interactive -N 1 --gpus-per-node 4 -t ${T:-01:30:00} -J bfd_full1m_int \
    srun -N 1 -n 1 --gpus-per-node 4 bash -c "
        st=\$(sacct -j $REG -X -n -o State | head -1 | tr -d ' ')
        if [ -n '$REG' ] && [ \"\$st\" != PENDING ]; then echo \"regular job $REG is \$st -- not running here\"; exit 0; fi
        [ -n '$REG' ] && scancel $REG && echo \"cancelled pending regular job $REG\"
        bash dev/nersc/full1m.sbatch"
echo "INTERACTIVE WRAPPER EXIT $? $(date)"
