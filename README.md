# cartpole-reinforce

Vanilla policy gradient (REINFORCE) in numpy, solving CartPole -
**including the CartPole physics itself**, implemented from the
classic equations of motion. No gym, no torch.

    pip install numpy
    python reinforce.py

## Results

```
iter  10  avg episode length   22.9   (random baseline ~22)
iter  40  avg episode length   72.9
iter  80  avg episode length  211.9
iter 120  avg episode length  338.2
solved at iteration 130 (1300 episodes, avg length 500/500)
```

## The bug this repo documents

The first version normalized discounted returns **per episode** -
and the agent got *worse* than random. Mean-zero returns inside
every episode erase the only signal that matters ("longer episodes
are better"): a 10-step crash and a 400-step run look statistically
identical after per-episode normalization.

The fix: collect a **batch** of 10 episodes and normalize returns
across the whole batch (`reinforce.py::train`). Long episodes then
keep genuinely higher returns than short ones, and the policy climbs
from ~22 to 500 steps in 130 iterations.

## How it works

- policy: `4 -> 32 (tanh) -> 2 (softmax)`, gradients of
  `log pi(a|s)` derived and coded by hand
- update: `params += lr * mean(G_t * grad log pi)` over the batch
- physics: standard cart-pole dynamics (Barto, Sutton & Anderson),
  euler-integrated at dt=0.02, terminating at |theta| > 12 deg
