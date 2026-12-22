# Maintenance (DQN against the exact optimum)

Trains DQN to decide when to service a machine whose failure risk grows with wear, and compares it with the optimum from value iteration and with the best threshold rule.

Run it with `go run ./examples/maintenance`; the flags set the seed and the sizes, see `-h`. The simulator, the learners and the evaluation are in [internal/usecase](../../internal/usecase). The results of several seeds, the lessons and the limits are in [docs/usecases.md](../../docs/usecases.md). The data: `maintenance/` in gopher-reward-data.
