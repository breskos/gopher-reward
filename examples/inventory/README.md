# Inventory (DQN against the exact optimum)

Trains DQN to order units for random demand, and compares it with the optimum from value iteration and with the best base-stock rule.

Run it with `go run ./examples/inventory`; the flags set the seed and the sizes, see `-h`. The simulator, the learners and the evaluation are in [internal/usecase](../../internal/usecase). The results of several seeds, the lessons and the limits are in [docs/usecases.md](../../docs/usecases.md). The data: `inventory/` in gopher-reward-data.
