# Pricing (bandits online, off-policy judgement on a log)

Chooses one of four prices for two customer segments. Runs three learners online and reports their regret, then judges four fixed prices and the oracle rule on a log of 20,000 customers without running them, against the exact values.

Run it with `go run ./examples/pricing`; the flags set the seed and the sizes, see `-h`. The simulator, the learners and the evaluation are in [internal/usecase](../../internal/usecase). The results of several seeds, the lessons and the limits are in [docs/usecases.md](../../docs/usecases.md). The data: `pricing/` in gopher-reward-data.
