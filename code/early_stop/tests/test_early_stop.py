"""Tests for the early stop.

Run from the repository root:

    python -m pytest code/early_stop/tests -p no:cacheprovider

The tests that read run records or need torch are skipped when the records or torch are absent.
"""
import csv
import glob
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(CODE)
sys.path.insert(0, os.path.dirname(HERE))
import nnopp_early_stop as es  # noqa: E402

# the eight configurations of the first Megatron Core runs, whose weights never changed
FROZEN_CONFIGS = {
    "stampede3": ["ext_megatron_1node_scale_1", "ext_megatron_1node_scale_2", "ext_megatron_1node_scale_4",
                  "ext_megatron_2node_scale_8"],
    "lonestar6": ["ext_megatron_ls6_1node", "ext_megatron_ls6_4node", "ext_megatron_ls6_asrec_1",
                  "ext_megatron_ls6_asrec_3"],
}


# ==== the rule
def test_frozen_probe_is_stopped():
    assert es.decide(9.117262840270996, 9.117262840270996) == es.UNCHANGED
    # a difference of one float32 step at this magnitude is still "unchanged"
    assert es.decide(9.117262840270996, 9.117262840270996 + 9.5e-7) == es.UNCHANGED
    # gradients of zero with weight decay only (CPU run of the W-small model, five updates): change 6.559e-06.
    # The weights moved, so the default lets the run continue; EPS = 1e-4 stops it.
    assert es.decide(9.182731628417969, 9.182700157165527, change=6.559e-06) == es.CONTINUE
    assert es.decide(9.182731628417969, 9.182700157165527, eps=1e-4, change=6.559e-06) == es.UNCHANGED


def test_valid_probe_passes_in_both_directions():
    assert es.decide(9.1759, 9.3378) == es.CONTINUE   # a valid short run can sit above its start
    assert es.decide(9.1759, 9.0763) == es.CONTINUE
    assert es.decide(9.0, 9.0 * (1 + 2e-6)) == es.CONTINUE
    # one update of the W-small model on CPU: change 3.452e-02, the smallest over one to five updates
    assert es.decide(9.182731628417969, 9.188102722167969, change=3.452e-02) == es.CONTINUE


def test_not_finite_is_stopped():
    for bad in (float("nan"), float("inf"), float("-inf"), None):
        assert es.decide(9.17, bad) == es.NOT_FINITE
        assert es.decide(bad, 9.17) == es.NOT_FINITE


def test_blow_up_is_stopped():
    assert es.decide(9.17, 18.34) == es.BLOW_UP
    assert es.decide(9.17, 18.33) == es.CONTINUE


def test_per_token_change_decides_when_given():
    # the mean came back to its start, but the tokens moved: the run trained
    assert es.decide(9.17, 9.17, change=3e-3) == es.CONTINUE
    # no token moved
    assert es.decide(9.17, 9.17, change=0.0) == es.UNCHANGED
    assert es.decide(9.17, 9.17, change=float("nan")) == es.NOT_FINITE


def test_check_raises_and_records(tmp_path):
    e = es.EarlyStop(env={})
    e.before(9.117262840270996)
    with pytest.raises(es.EarlyStopped) as err:
        e.check(9.117262840270996, step=5)
    assert "unchanged" in str(err.value)
    rec = e.write(tmp_path / "early_stop.json")
    back = json.loads((tmp_path / "early_stop.json").read_text(encoding="utf-8"))
    assert back == rec
    assert rec["stop"] is True and rec["reason"] == "unchanged" and rec["step"] == 5
    assert rec["probe_loss_before"] == rec["probe_loss_after"] == 9.117262840270996


def test_check_continues_and_final_verdict(tmp_path):
    e = es.EarlyStop(env={})
    e.before(9.1759)
    assert e.check(9.3378, step=5) == es.CONTINUE
    assert e.final(9.0763) == es.CONTINUE
    rec = e.record()
    assert rec["stop"] is False and rec["reason"] == "continue" and rec["final_verdict"] == "continue"
    assert e.final(float("nan")) == es.NOT_FINITE
    json.loads(json.dumps(e.write(tmp_path / "r.json")))  # NaN is written as text, so the file is valid JSON


def test_no_warm_up_means_no_decision():
    e = es.EarlyStop(env={})
    e.before(9.17)
    assert e.check(9.17, step=0) is None
    rec = e.record()
    assert rec["checked"] is False and rec["stop"] is False and rec["not_checked_reason"] == "no warm-up step"


def test_ranks_agree_on_the_most_severe_code():
    e = es.EarlyStop(env={})
    e.before(9.17)
    with pytest.raises(es.EarlyStopped):
        e.check(9.30, step=5, agree=lambda code: max(code, es.NOT_FINITE))  # another rank saw a NaN
    assert e.record()["reason"] == "not finite" and e.record()["reason_this_rank"] == "continue"


def test_thresholds_from_environment():
    e = es.EarlyStop(env={"NNOPP_EARLY_STOP_EPS": "1e-3", "NNOPP_EARLY_STOP_GAMMA": "1.5"})
    assert (e.eps, e.gamma) == (1e-3, 1.5)
    assert (es.EarlyStop(env={}).eps, es.EarlyStop(env={}).gamma) == (1e-6, 2.0)


# ==== the flag
def test_flag_is_off_unless_exactly_one():
    assert es.enabled({}) is False
    for v in ("0", "", "true", "yes", "on", " 1"):
        assert es.enabled({"NNOPP_EARLY_STOP": v}) is False
    assert es.enabled({"NNOPP_EARLY_STOP": "1"}) is True


# ==== stored records
def step_files():
    return sorted(glob.glob(os.path.join(REPO, "data", "runs_2026-11", "**", "steps_*.csv"), recursive=True))


def test_stored_valid_series_pass():
    """Every per-step loss series in the repository passes the finite and blow-up tests against its first loss."""
    files = step_files()
    if not files:
        pytest.skip("no step files in this checkout")
    worst, n = 0.0, 0
    for p in files:
        ls = [float(r["loss"]) for r in csv.DictReader(open(p, newline="")) if r.get("loss") not in ("", None)]
        if len(ls) < 2:
            continue
        n += 1
        assert es.series_verdict(ls) == es.CONTINUE, p
        worst = max(worst, max(ls) / ls[0])
    assert n > 0 and worst < es.GAMMA_DEFAULT
    # the measured margin: the largest loss over the first loss on record is about 1.09
    assert worst < 1.2


def test_a_valid_short_run_ends_above_its_first_loss():
    """The 18-step one-GPU data-parallel run of 2026-11-22: a 'loss must fall' rule would stop it; this rule does not."""
    p = os.path.join(REPO, "data", "runs_2026-11", "lonestar6", "usefulness", "gpu", "steps",
                     "steps_c_large_ddp_1g_default_r01.csv")
    if not os.path.exists(p):
        pytest.skip("record not in this checkout")
    ls = [float(r["loss"]) for r in csv.DictReader(open(p, newline=""))]
    assert ls[-1] > ls[0]
    assert es.series_verdict(ls) == es.CONTINUE
    assert es.decide(ls[0], ls[-1]) == es.CONTINUE


def test_frozen_runs_on_record():
    """The 24 first Megatron Core runs: rank 0 draws the same batches at every scale, and their final losses are
    identical to the last stored digit at every scale of a platform. Equal loss on an equal batch is what the
    'unchanged' test stops."""
    total = 0
    for cluster, configs in FROZEN_CONFIGS.items():
        finals = []
        for cfg in configs:
            for p in glob.glob(os.path.join(REPO, "data", "runs_2026-10", cluster, cfg, "*", "summary_metrics.json")):
                s = json.load(open(p, encoding="utf-8"))
                finals.append(float(s["loss_final"]))
                assert len(s["step_time_ms"]) == 200  # the run was not ended early
        if not finals:
            pytest.skip("October run records not in this checkout")
        total += len(finals)
        assert len(set(finals)) == 1
        for a in finals:
            for b in finals:
                assert es.decide(a, b) == es.UNCHANGED
    assert total == 24


# ==== the model on CPU
torch = pytest.importorskip("torch")


def load_model_code():
    sys.path.insert(0, os.path.join(CODE, "runs_2026-11", "lonestar6", "orig"))
    import h100_anchor_bench as hb
    return hb


def small_run(mode, with_probe, warm=3, steps=4):
    """The step of the harnesses on CPU with a small model. mode: train, frozen (no gradient reaches the optimizer),
    nan (a weight becomes NaN during the warm-up)."""
    hb = load_model_code()
    V, H, L, NH, MLP, SEQ, B, seed = 256, 32, 2, 4, 4, 16, 4, 17
    dev = torch.device("cpu")
    torch.manual_seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    model = hb.TinyTransformerLM(V, H, L, NH, MLP).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    stopper, losses, stopped = None, [], None
    if with_probe:
        stopper = es.EarlyStop(env={})
        pgen = torch.Generator(device=dev)
        pgen.manual_seed(seed + 1_000_003)
        px, py = hb.synthetic_batch(B, SEQ, V, dev, pgen)

        def probe():  # loss of every token of the probe batch
            with torch.no_grad():
                return torch.nn.functional.cross_entropy(model(px).float().view(-1, V), py.view(-1), reduction="none")

        v0 = probe()
        stopper.before(float(v0.mean().item()))

    def step(i):
        x, y = hb.synthetic_batch(B, SEQ, V, dev, gen)
        opt.zero_grad(set_to_none=True)
        loss = hb.loss_fn(model(x), y, V)
        loss.backward()
        if mode == "frozen":
            for p in model.parameters():
                p.grad = None
        opt.step()
        if mode == "nan" and i == 1:
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
        losses.append(float(loss.item()))

    try:
        for i in range(warm):
            step(i)
        if stopper is not None:
            vw = probe()
            stopper.check(float(vw.mean().item()), step=warm,
                          change=float(((vw - v0).abs().mean() / v0.abs().mean()).item()),
                          tokens=v0.numel(), agree=es.torch_agree(dev))
        for i in range(warm, warm + steps):
            step(i)
        if stopper is not None:
            stopper.final(losses[-1])
    except es.EarlyStopped as e:
        stopped = str(e)
    return losses, stopper, stopped


def test_training_run_continues_and_probe_changes_nothing():
    with_probe, stopper, stopped = small_run("train", True)
    without, _, _ = small_run("train", False)
    assert stopped is None
    assert with_probe == without          # bit for bit: the probe has its own random stream and takes no gradient
    assert len(with_probe) == 7
    rec = stopper.record()
    assert rec["stop"] is False and rec["final_verdict"] == "continue"
    assert rec["change"] > 1000 * es.EPS_DEFAULT and rec["probe_tokens"] == 64


def test_frozen_run_is_stopped_after_the_warm_up():
    losses, stopper, stopped = small_run("frozen", True)
    assert stopped is not None and "unchanged" in stopped
    assert len(losses) == 3               # the warm-up steps ran; no later step did
    rec = stopper.record()
    assert rec["stop"] is True and rec["step"] == 3
    assert rec["probe_loss_before"] == rec["probe_loss_after"] and rec["change"] == 0.0
    # the frozen run's training loss still moves from step to step, because each step draws a fresh batch
    assert len(set(losses)) == 3


def test_nan_run_is_stopped_after_the_warm_up():
    losses, stopper, stopped = small_run("nan", True)
    assert stopped is not None and "not finite" in stopped
    assert len(losses) == 3
    assert math.isnan(stopper.record()["probe_loss_after"])


def test_agree_without_a_process_group_returns_the_code():
    assert es.torch_agree(None)(es.UNCHANGED) == es.UNCHANGED
