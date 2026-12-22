# Tooling: the command and ONNX export

## The `gopher-reward` command

```bash
go install github.com/breskos/gopher-reward/cmd/gopher-reward@latest

# Off-policy estimates of a saved bandit policy on a log of decisions.
gopher-reward eval -policy policy.json -log decisions.csv

# An agent over HTTP. The state is loaded from agent.json when it exists and
# saved there on Ctrl-C.
gopher-reward serve -state agent.json -actions 2 -dim 3 -addr :8080
```

### `eval`

The policy is a bandit learner saved with `bandit.Save`. The log is a CSV with the columns `x1..xd` (the context), `action` (0-based), `reward` and `propensity` (the probability with which the logging policy chose the action). The command prints the value of the policy by IPS, SNIPS and DR, with 95 % bootstrap intervals and the effective sample size. `-maxweight` clips the importance weights; `-lambda` is the ridge penalty of the reward model used by DR.

Errors name the line and column: a missing column, an action outside `[0, actions)`, a propensity outside `(0, 1]`, or a value that is not a number.

### `serve`

| Endpoint | Body | Response |
| --- | --- | --- |
| `POST /act` | `{"x": [..]}` | `{"id", "action", "probability"}` |
| `POST /reward` | `{"id", "reward"}` | `204` on success; `404` for an unknown or already rewarded ID |
| `GET /status` | — | `{"version", "drifted"}` |

Bodies are limited to 1 MiB, and unknown fields are rejected. The reward of a decision can arrive later; the ID is what links them. The agent's `Outcome`, reward expiry and exploration floor are set by the flags of the command or, for `Outcome`, need a Go program.

The command does not train: it serves an agent that learns online from the rewards it gets. To train offline, use the algorithms in Go and save the result with `bandit.Save` (for `eval`) or `agent.Save` (for `serve`).

## ONNX export

`export.Network` and `export.SaveNetwork` write a network as ONNX for serving in other runtimes. They wrap gopher-learn's writer for dense networks; dropout is left out.

What the outputs mean depends on the algorithm:

- **DQN:** one Q-value per action. The greedy action is the argmax.
- **Policy gradients (A2C, PPO):** the action probabilities (a softmax output).
- **SAC:** the means and the raw log standard deviations of the squashed Gaussian. The action is `center + scale·tanh(mean)`, with the center and scale of the action box, which the caller applies.

The export is checked for determinism (the same network gives the same bytes). It is not checked by an ONNX runtime in this repository.

## Not yet

- A `train` subcommand. The examples under `examples/` train and evaluate with the Go API.
- A reader for the exported ONNX files.

See [the roadmap](../ROADMAP.md#v080--interop-and-tooling).
