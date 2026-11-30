"""Early stop for GPU training runs of the NNoPP benchmark.

It was added after the runs behind the paper and is not called by any script in this repository.

Rule. One probe batch is drawn once from its own random stream. The loss of each of its tokens is computed twice
with no gradient: before the first update, and after the warm-up steps and before the first timed step. Let l0 and
lw be the two mean losses, and let

    c = mean_i |l_i(after) - l_i(before)| / mean_i |l_i(before)|

be the mean change of the per-token loss, relative to its starting size. The run continues only if

    lw is finite,   c > EPS,   and   lw < GAMMA * l0.

EPS = 1e-6 and GAMMA = 2 are the defaults at every scale, workload and method. EPS is a rounding allowance of about
eight float32 steps, so the test reads: the loss of no token moved. The test compares one batch with
itself, so the batch size, the number of processors and the sampling noise of fresh batches cancel. c is zero only
if no token loss moved; a mean that rises and returns to its start cannot hide a change.

  not finite : the loss is NaN or infinite.
  unchanged  : training did not change the loss of a fixed batch, so the weights that produce it did not move.
  blow-up    : the loss is at least GAMMA times its starting value.

After the run the final loss gets the same finite and blow-up tests against l0. That is a verdict in the record;
nothing is left to stop at that point.

This file needs only the standard library. `torch_agree` imports torch when it is called.
"""
import json
import math
import os

ENV_FLAG = "NNOPP_EARLY_STOP"
ENV_EPS = "NNOPP_EARLY_STOP_EPS"
ENV_GAMMA = "NNOPP_EARLY_STOP_GAMMA"
EPS_DEFAULT = 1e-6
GAMMA_DEFAULT = 2.0

# decision codes; a larger code is the more severe one, so ranks can agree by taking the maximum
CONTINUE, UNCHANGED, BLOW_UP, NOT_FINITE = 0, 1, 2, 3
REASON = {CONTINUE: "continue", UNCHANGED: "unchanged", BLOW_UP: "blow-up", NOT_FINITE: "not finite"}


class EarlyStopped(RuntimeError):
    """Raised by EarlyStop.check when the run must end before its timed steps."""


def enabled(env=None):
    """True only when NNOPP_EARLY_STOP is exactly "1"."""
    return (os.environ if env is None else env).get(ENV_FLAG) == "1"


def decide(l0, lw, eps=EPS_DEFAULT, gamma=GAMMA_DEFAULT, change=None):
    """Decision code for the probe loss before (l0) and after (lw) the warm-up.

    `change` is c, the mean change of the per-token loss relative to its starting size. Without it the change of the
    mean, |lw - l0| / |l0|, is used; that is a weaker test, because a mean can move far less than its tokens do."""
    if l0 is None or lw is None or not math.isfinite(l0) or not math.isfinite(lw):
        return NOT_FINITE
    if change is None:
        change = abs(lw - l0) / abs(l0) if l0 != 0 else abs(lw - l0)
    if not math.isfinite(change):
        return NOT_FINITE
    if change <= eps:
        return UNCHANGED
    if lw >= gamma * l0:
        return BLOW_UP
    return CONTINUE


def series_verdict(losses, gamma=GAMMA_DEFAULT, start=None):
    """Finite and blow-up tests on logged losses against `start` (the first logged loss when start is None)."""
    vals = [x for x in losses if x is not None]
    if not vals or any(not math.isfinite(x) for x in vals):
        return NOT_FINITE
    ref = vals[0] if start is None else start
    if not math.isfinite(ref):
        return NOT_FINITE
    return BLOW_UP if max(vals) >= gamma * ref else CONTINUE


def torch_agree(device=None):
    """Return a function that turns one rank's code into the maximum over all ranks (one small all-reduce).

    Every rank must stop or continue together, or the next collective would wait for a rank that left. Without an
    initialized process group the code is returned as it is."""
    def agree(code):
        import torch
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return int(code)
        t = torch.tensor([int(code)], dtype=torch.int64)
        if device is not None and dist.get_backend() != "gloo":
            t = t.to(device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return int(t.item())
    return agree


class EarlyStop:
    """Holds the two probe losses, the decision and the record of one run."""

    def __init__(self, eps=None, gamma=None, env=None):
        env = os.environ if env is None else env
        self.eps = float(env.get(ENV_EPS, EPS_DEFAULT)) if eps is None else float(eps)
        self.gamma = float(env.get(ENV_GAMMA, GAMMA_DEFAULT)) if gamma is None else float(gamma)
        self.l0 = None
        self.lw = None
        self.change = None
        self.tokens = None
        self.step = None
        self.code = None
        self.local_code = None
        self.final_loss = None
        self.final_code = None

    def before(self, l0):
        """Record the probe loss before the first update."""
        self.l0 = float(l0)

    def check(self, lw, step, change=None, tokens=None, agree=None):
        """Record the probe loss after `step` warm-up updates, decide, and raise EarlyStopped unless the run continues.

        `change` is c of the module text; without it the change of the mean is used. `tokens` is the number of
        per-token losses that c was computed over; 1 means the model returned one reduced loss, so c is only the
        change of the mean. With step == 0 there was no update to test, so nothing is decided and the record says so."""
        self.lw = float(lw)
        self.change = None if change is None else float(change)
        self.tokens = None if tokens is None else int(tokens)
        self.step = int(step)
        if self.step <= 0:
            self.code = self.local_code = None
            return None
        self.local_code = decide(self.l0, self.lw, self.eps, self.gamma, self.change)
        self.code = self.local_code if agree is None else int(agree(self.local_code))
        if self.code != CONTINUE:
            raise EarlyStopped(f"early stop after warm-up step {self.step}: {REASON[self.code]} "
                               f"(probe loss {self.l0!r} before, {self.lw!r} after, change {self.change!r})")
        return self.code

    def final(self, loss):
        """Verdict on the final loss of a run that reached its end: finite and below GAMMA times l0."""
        self.final_loss = None if loss is None else float(loss)
        if self.final_loss is None:
            self.final_code = None
        else:
            self.final_code = series_verdict([self.final_loss], self.gamma, start=self.l0)
        return self.final_code

    def record(self):
        ratio = None
        if self.l0 is not None and self.lw is not None and self.l0 != 0 and math.isfinite(self.l0) \
                and math.isfinite(self.lw):
            ratio = self.lw / self.l0
        checked = self.code is not None
        return {
            "schema": "nnopp_early_stop_v1",
            "enabled": True,
            "rule": "continue only if lw is finite, change > eps and lw < gamma * l0",
            "eps": self.eps,
            "gamma": self.gamma,
            "checked": checked,
            "not_checked_reason": None if checked else ("no warm-up step" if self.step == 0 else "check not reached"),
            "step": self.step,
            "probe_loss_before": self.l0,
            "probe_loss_after": self.lw,
            "ratio_after_over_before": ratio,
            "change": self.change,
            "probe_tokens": self.tokens,
            "stop": bool(checked and self.code != CONTINUE),
            "reason": REASON[self.code] if checked else None,
            "reason_this_rank": REASON[self.local_code] if self.local_code is not None else None,
            "final_loss": self.final_loss,
            "final_verdict": REASON[self.final_code] if self.final_code is not None else None,
        }

    def write(self, path):
        """Write the record as JSON. NaN and infinity are written as strings so the file stays valid JSON."""
        rec = {k: (repr(v) if isinstance(v, float) and not math.isfinite(v) else v) for k, v in self.record().items()}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1)
        return rec
