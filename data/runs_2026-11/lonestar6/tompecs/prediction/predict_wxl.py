"""Step 1 of experiment_plan_tompecs_2026-11-19.md: predict W-xl FSDP2 three-GPU efficiency on one Lonestar6 A100 node
with the bandwidth model of Section V-G, before any GPU run of this plan. Inputs are W-large one-GPU records and the
all-reduce probe bandwidths of job 3533459 only. No W-xl measurement is read."""
import json, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "runs_2026-10" / "results" / "lonestar6"
V, T, MLP, P = 8192, 1024, 4, 3


def params(d, L):  # TinyTransformerLM: embedding, L blocks (MultiheadAttention + 2-layer MLP + 2 LayerNorm), norm, head
    block = (3 * d * d + 3 * d) + (d * d + d) + (d * MLP * d + MLP * d) + (MLP * d * d + d) + 4 * d
    return V * d + L * block + 2 * d + d * V + V


def flop_per_token(d, L):  # round7.json item 8: F = 6 N_matmul + 12 L T d
    return 6 * (L * 12 * d * d + d * V) + 12 * L * T * d


def tok_s_1gpu(cfg):
    vals = []
    for r in sorted((RES / cfg).iterdir()):
        s = json.loads((r / "summary_metrics.json").read_text(encoding="utf-8"))
        vals.append(s["throughput_tokens_per_s_mean"])
    return vals


LG, XL = (1536, 24), (2560, 32)
N_lg, N_xl = params(*LG), params(*XL)
assert N_lg == 705_133_568, N_lg  # the paper's W-large count
F_lg, F_xl = flop_per_token(*LG), flop_per_token(*XL)
fs = tok_s_1gpu("ext_large30_fsdp2_ls6_1")
dd = tok_s_1gpu("ext_large30_ddp_ls6_1")
rate_fs = statistics.mean(fs) * F_lg  # achieved model FLOP/s of one A100, FSDP2 on W-large
rate_dd = statistics.mean(dd) * F_lg
tok_step_gpu = 1 * T  # W-xl: micro-batch 1 sequence of 1024 tokens per GPU per step
t_comp = tok_step_gpu * F_xl / rate_fs
t_comp_ddp = tok_step_gpu * F_xl / rate_dd
# FSDP2 (reshard after forward, bf16 parameters, fp32 gradient reduction): per step every GPU joins one all-gather of
# the bf16 parameters in the forward pass, one again in the backward pass, and one reduce-scatter of fp32 gradients.
# Each sends (P-1)/P of the full tensor from every GPU, at the bus bandwidth the all-reduce probe measured.
sent = (2 + 2 + 4) * N_xl * (P - 1) / P
BW = {"default": (0.9e9, 1.9e9), "SYS": (11.8e9, 14.9e9)}
out = dict(inputs=dict(
    W_large_params=N_lg, W_xl_params=N_xl, flop_per_token_W_large=F_lg, flop_per_token_W_xl=F_xl,
    flop_ratio=F_xl / F_lg, W_large_FSDP2_1gpu_tok_s_runs=fs, W_large_DDP_1gpu_tok_s_runs=dd,
    achieved_TFLOPs_FSDP2_1gpu=rate_fs / 1e12, tokens_per_gpu_per_step_W_xl=tok_step_gpu,
    t_compute_s=t_comp, t_compute_s_if_DDP_rate=t_comp_ddp,
    bytes_sent_per_gpu_per_step=sent, bus_bandwidth_Bps=BW), predictions={})
for k, (lo, hi) in BW.items():
    ex = (sent / hi, sent / lo)
    out["predictions"][k] = dict(
        t_exchange_s=list(ex),
        E_no_overlap=[t_comp / (t_comp + ex[1]), t_comp / (t_comp + ex[0])],
        E_full_overlap=[t_comp / max(t_comp, ex[1]), t_comp / max(t_comp, ex[0])],
        step_s_no_overlap=[t_comp + ex[0], t_comp + ex[1]],
        step_s_full_overlap=[max(t_comp, ex[0]), max(t_comp, ex[1])],
        tok_s_3gpu_no_overlap=[P * tok_step_gpu / (t_comp + ex[1]), P * tok_step_gpu / (t_comp + ex[0])])
d, s = out["predictions"]["default"], out["predictions"]["SYS"]
out["predictions"]["default_over_SYS_step_time_no_overlap"] = [d["step_s_no_overlap"][0] / s["step_s_no_overlap"][1],
                                                              d["step_s_no_overlap"][1] / s["step_s_no_overlap"][0]]
json.dump(out, sys.stdout, indent=1)
