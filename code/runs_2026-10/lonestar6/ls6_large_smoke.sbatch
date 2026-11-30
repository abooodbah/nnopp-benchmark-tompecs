#!/bin/bash
#SBATCH -J nnopp-large-smoke
#SBATCH -o /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.out
#SBATCH -e /scratch/08447/<user>/nnopp-ext-ls6/ext/%x.%j.err
#SBATCH -A <account>
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=42
#SBATCH -t 00:12:00
#SBATCH --no-requeue
# Ceiling: 1 node x 12 min x 3 SU/node-hour = 0.6 SU.
# W-large smoke (0.69B parameters): step time and peak memory per method at 1 and 3 GPUs, 20 measured steps,
# to size the W-large ladder (a compute-bound workload).
source /scratch/08447/<user>/nnopp-ext-ls6/ext/ls6_common.sh
export NNOPP_SIZE=large
LAD=$EXT/smoke_large
for WS in 1 3; do
  torch_1n ddp      large_smoke_ddp_$WS      r01 $WS --measured-steps 20 --micro-batch-size 4
  torch_1n fsdp2    large_smoke_fsdp2_$WS    r01 $WS --measured-steps 20 --micro-batch-size 4
  torch_1n megatron large_smoke_megatron_$WS r01 $WS --measured-steps 20 --micro-batch-size 4
  torch_1n tp       large_smoke_tp_$WS       r01 $WS --measured-steps 20 --micro-batch-size 1
done
for f in $(find "$LAD" -name summary_metrics.json); do
  python3 -c "import json,sys;d=json.load(open('$f'));print(d['config_id'],round(d['step_time_ms_mean'],1),'ms',round(d['max_memory_bytes']/2**30,1),'GiB',round((d.get('cluster_steps_w') or 0),0),'W')"
done
echo "FAILURES $(find "$LAD" -name failure_report.json | wc -l)"
