# Churn (retention offers, off-policy estimates)

Judges four retention policies on 5,000 logged offers with IPS, SNIPS and DR, against the true values. `-targeted` uses a log that hides most offers from most customers, which shows where the estimates fail.

Run it with `go run ./examples/churn`; the flags set the seed and the sizes, see `-h`. The simulator, the learners and the evaluation are in [internal/usecase](../../internal/usecase). The results of several seeds, the lessons and the limits are in [docs/usecases.md](../../docs/usecases.md). The data: `churn/` in gopher-reward-data.
