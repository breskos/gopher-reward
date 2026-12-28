# CrossQ with batch normalization (sample efficiency)

Trains SAC and CrossQ with batch normalization of the critics, as in the paper (`sac.Config.BatchNorm`, β₁ 0.5, 256-unit critics), on the pendulum for 6,000 steps each, and prints how many environment steps each needs until the mean of five training episodes reaches −200, and the return of the deterministic policy at the end.

Run it with `go run ./examples/crossq`. It takes a few minutes: a CrossQ update costs about 13 times one of SAC, since the critics are wider and see twice the batch. CrossQ pays off in environment steps, not in time. The gate behind the claim, on ten seeds, is in [docs/sac.md](../../docs/sac.md#crossq-with-batch-normalization).

Output (seed 1):

```text
SAC                steps to -200:  4600; after 6,000 steps the deterministic policy returns -189.3 over 20 episodes
CrossQ, batch norm steps to -200:  3400; after 6,000 steps the deterministic policy returns -182.3 over 20 episodes
```
