# 2026-10-31: bulk.py --spin0-tail-weight local test.  final4's fold-free bdg2w s7 bulk failed the tail gate on 6
# non-finite draws (a base corner run to |u| ~ 1e4 by the spin-0 affine layers, RESULTS 5.12 / 5.17); retrain its
# second bulk stage from the same frozen chart stage (bulk_base_bw32wgdn_bdg2w_s7, md5 4a9e88a9) with the train_chain.sh
# recipe + --spin0-tail-weight 1.0, then the tail gate and the runaway count.  Reference (final4, no penalty): CONVERGED
# 50000, final val 31.987131, val nll 43.4918 (kept rows), selected 0.7233 vs 0.7265, nonfinite 6, 181 draws past |u| 50.
#   nohup zsh dev/s0tail_local.sh > flows/s0tail/run.out 2>&1 &
cd ${0:A:h}/..
export BFD_POINT_SOURCE=3.901137 BFD_POINT_SOURCE_MC=7.100407; unset BFD_WEIGHT BFD_KDERIVS
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="--xla_gpu_graph_enable_concurrent_region=true --xla_gpu_command_buffer_scheduling_mode=CONCURRENT"
O=flows/s0tail; M=../bfd_cnf_imsims/data/moments_bulgedisc_g2_bdg2w.fits; F=$O/bulk_bw32wgdt_bdg2w_s7.eqx
[ -f $F ] || python -u bulk.py train --data $M --flow $F --chart-from $O/bulk_base_bw32wgdn_bdg2w_s7.eqx \
    --template-cut 1200 1.5 --jac-weight 5.0 --tail-weight 1.0 --spin0-tail-weight 1.0 --converge --batch 16384 \
    --lr 3e-3 --ema 0.9995 --seed 7 --bulk-width 32 --mono-bend 1 > $O/bulk.log 2>&1 || { echo "bulk FAILED $(date)"; exit 1; }
grep -h "CONVERGED\|kept rows" $O/bulk.log
python -u dev/tail_gate.py --kind bulk $F --data $M --sx-from ../bfd_cnf_imsims/data/targets_bdg2w_g0_1m_desv_fixed.fits 2>&1 | grep "tail gate"
echo "=== S0TAIL DONE $(date)"
