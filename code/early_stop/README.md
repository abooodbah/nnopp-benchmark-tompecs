# Early stop

A check that ends a GPU run before its timed steps when training is not taking place.

It was added after the runs behind the paper and was not used in any of them. No script in this repository calls it.

## The rule

One probe batch is drawn once, from its own random stream. The loss of each of its tokens is computed twice
without gradients:

- before the first update (mean `l0`);
- after the warm-up steps and before the first timed step (mean `lw`).

Let `c` be the mean change of the per-token loss, relative to its starting size:

    c = mean_i |l_i(after) - l_i(before)| / mean_i |l_i(before)|

The run continues only if

    lw is finite,   c > EPS,   and   lw < GAMMA * l0

with `EPS = 1e-6` and `GAMMA = 2`. Otherwise every rank raises `EarlyStopped` and the run ends there.

`c` is zero only if no token loss moved. A mean loss that rises and then returns to its start still has `c > 0`.

| Reason | Meaning |
|---|---|
| not finite | the loss is NaN or infinite |
| unchanged | the warm-up did not change the loss of any token of a fixed batch, so the weights did not move |
| blow-up | the loss is at least twice its starting value |

The test compares one batch with itself. The batch size, the number of processors and the noise of fresh batches
cancel, so the same two thresholds serve every scale, workload and method. `EPS` is a rounding allowance of about
eight float32 steps; it is not tuned to a workload.

Where the thresholds sit (W-small model on CPU in fp32, AdamW, learning rate 1e-3, weight decay 0.01):

| Case | `c` | Against `EPS = 1e-6` |
|---|---|---|
| training, after one update (the smallest over one to five updates) | 3.5e-2 | 34,518 times above |
| training, after five updates | 6.0e-2 | 59,605 times above |
| gradients of zero, weight decay only, after one and after five updates | 1.3e-6, 6.6e-6 | above: the run continues |
| no gradient reaches the optimizer (the first Megatron Core runs) | 0 | stopped |

In the 281 per-step loss series of the November 2026 runs (`data/runs_2026-11/**/steps_*.csv`), the largest loss
is 1.09 times the first loss of its run, against `GAMMA = 2`.

Two things to know about `EPS`:

- With AdamW the first updates move each weight by about the learning rate, so `c` grows with the learning rate.
  On a small test model `c` after one update is about 2.4 times the learning rate, which stays above `1e-6` down to
  a learning rate near 4e-7. A schedule that starts at zero would be stopped as unchanged.
- A run whose gradients are all zero still moves its weights by weight decay and passes the default. An `EPS` of
  `1e-4` stops such a run in a short warm-up, and then needs a learning rate of about 1e-4 or more to let a valid
  run through.

A rule of "the loss must fall" is not used. The benchmark trains on random tokens with random targets, where the
loss can only approach ln(vocabulary), and a valid short run can end above its first loss.

After a run that reaches its end, the final loss gets the finite and blow-up tests against `l0`. That is a verdict
in the record.

## Use

    import nnopp_early_stop as es

    stop = es.EarlyStop()          # EPS and GAMMA from NNOPP_EARLY_STOP_EPS and NNOPP_EARLY_STOP_GAMMA, if set
    stop.before(l0)                # probe loss before the first update
    stop.check(lw, step=warmup_steps, change=c, tokens=n, agree=es.torch_agree(device))
    stop.final(last_loss)          # after the last step
    stop.write("early_stop.json")

`check` raises `EarlyStopped` unless the run continues. `agree` makes every rank take the most severe decision with
one small all-reduce, so all ranks stop or continue together. The module needs only the standard library;
`torch_agree` imports torch when it is called.

## The record

`write` stores one JSON file:

    step, probe_loss_before, probe_loss_after, ratio_after_over_before, change, probe_tokens, stop, reason,
    final_loss, final_verdict, eps, gamma

`probe_tokens` is the number of per-token losses behind `c`. A value of 1 means the model returned one reduced
loss, so `c` is only the change of the mean, which is a weaker test.

## Limits

- The warm-up must contain at least one update with a non-zero learning rate. With zero warm-up steps nothing is
  decided and the record says so.
- It has not been run on a GPU. The tests run the rule, the record and a training loop on CPU.

## Tests

    python -m pytest code/early_stop/tests -p no:cacheprovider

They check that a frozen run is stopped after the warm-up, that valid runs and every stored loss series pass, that
a NaN is stopped, and that the probe leaves the training losses unchanged bit for bit on CPU.
