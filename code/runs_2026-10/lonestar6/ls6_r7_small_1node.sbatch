#!/bin/bash
#SBATCH -J nnopp-r7-small-1n
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 01:10:00
#SBATCH --no-requeue
# Ceiling: 1 node x 1.17 h x 3 SU/node-hour = 3.5 SU.
# W-small Megatron Core with the fixed optimizer hand-off at 1 and 3 GPUs, and the as-recorded harness (optimizer
# skipped every parameter) at the same scales, three runs each, to measure the throughput bias. Retention at a
# second job length: DDP and FSDP2 at 1 and 3 GPUs with 1,000 measured steps instead of 200.
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
for R in r01 r02 r03; do
  for WS in 1 3; do
    torch_1n megatron ext_megatron_ls6_fix_$WS $R $WS
    HARNESS=nnopp_ext_bench_asrecorded.py torch_1n megatron ext_megatron_ls6_asrec_$WS $R $WS
    torch_1n ddp   ext_ddp_ls6_long_$WS   $R $WS --measured-steps 1000
    torch_1n fsdp2 ext_fsdp2_ls6_long_$WS $R $WS --measured-steps 1000
  done
done
# W-large Megatron Core at 2 sequences per GPU (it runs out of memory at 4, job 3533176), five runs per scale
for R in r01 r02 r03 r04 r05; do
  for WS in 1 3; do NNOPP_SIZE=large torch_1n megatron ext_large_megatron_ls6_mb2_$WS $R $WS --micro-batch-size 2; done
done
echo "SUMMARIES $(find "$LAD" \( -path '*_fix_*' -o -path '*_asrec_*' -o -path '*_long_*' \) -name summary_metrics.json | wc -l)"
