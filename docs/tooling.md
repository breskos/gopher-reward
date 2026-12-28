# Tooling: the command and ONNX export

## The `gopher-reward` command

```bash
go install github.com/breskos/gopher-reward/cmd/gopher-reward@latest

# Off-policy estimates of a saved bandit policy on a log of decisions.
gopher-reward eval -policy policy.json -log decisions.csv

# An agent over HTTP. The state is loaded from agent.json when it exists and
# saved there on Ctrl-C.
gopher-reward serve -state agent.json -actions 2 -dim 3 -addr :8080

# The versions the binary was built with: gopher-reward, gopher-learn and Go.
gopher-reward version
```

### `eval`

The policy is a bandit learner written with `bandit.Write`. The log is a CSV with the columns `x1..xd` (the context), `action` (0-based), `reward` and `propensity` (the probability with which the logging policy chose the action). The command prints the value of the policy by IPS, SNIPS and DR, with 95 % bootstrap intervals and the effective sample size. `-maxweight` clips the importance weights; `-lambda` is the ridge penalty of the reward model used by DR.

Errors name the line and column: a missing column, an action outside `[0, actions)`, a propensity outside `(0, 1]`, or a value that is not a number.

### `serve`

| Endpoint | Body | Response |
| --- | --- | --- |
| `POST /act` | `{"x": [..]}` | `{"id", "action", "probability"}` |
| `POST /reward` | `{"id", "reward"}` | `204` on success; `404` for an unknown or already rewarded ID |
| `GET /status` | — | `{"version", "drifted"}` |

Bodies are limited to 1 MiB, and unknown fields are rejected. The reward of a decision can arrive later; the ID is what links them. The agent's `Outcome`, reward expiry and exploration floor are set by the flags of the command or, for `Outcome`, need a Go program.

The command does not train a bandit or an agent: `serve` runs an agent that learns online from the rewards it gets. To train offline, use the algorithms in Go and write the result with `bandit.Write` (for `eval`) or `Agent.Write` (for `serve`).

### `train`

```bash
gopher-reward train -env cartpole -algo dqn -out net.json -onnx net.onnx
gopher-reward train -env pendulum -algo sac -out actor.json
gopher-reward train -env pendulum -algo ppo -scale 0.1 -steps 1000000 -out ppo.json
gopher-reward train -env mountaincar -algo ppo -scale 0.1 -steps 300000 -out car.json
```

`-algo` is one of:

| Algorithm | Environments | `-steps` default | Evaluated policy |
| --- | --- | --- | --- |
| `dqn` | cart-pole (discrete actions) | 80,000 | greedy |
| `sac` | pendulum, mountain car (continuous) | 15,000 | deterministic (the mean of the squashed Gaussian) |
| `ppo` | any | 300,000 | greedy (discrete) or the mean (continuous) |
| `a2c` | any | 300,000 | greedy (discrete) or the mean (continuous) |

It prints the mean return of the policy over `-episodes` episodes and writes the network in the gopher-learn format, which `persist.LoadNetwork` reads back. `-onnx` also writes it as ONNX. For SAC and the continuous policy gradients the network is the actor: its output is the means and the log standard deviations (see the ONNX section).

`-scale` multiplies the rewards for `ppo` and `a2c`. The pendulum and the mountain car need `-scale 0.1`; the command refuses `-scale` for the other algorithms. See [policy gradients](policy-gradients.md#continuous-actions) for the measurements.

Algorithm and environment must match: DQN needs a discrete action space, the continuous algorithms a continuous one, and the error says which.

## ONNX export

A runnable round trip is in [examples/export](../examples/export): it trains a PPO actor, saves it as ONNX, loads it again and compares the outputs.

`export.WriteNetwork` and `export.SaveNetwork` write a network as ONNX for serving in other runtimes. They wrap gopher-learn's writer for dense networks; dropout is left out.

What the outputs mean depends on the algorithm:

- **DQN:** one Q-value per action. The greedy action is the argmax.
- **Policy gradients (A2C, PPO):** the action probabilities (a softmax output).
- **SAC:** the means and the raw log standard deviations of the squashed Gaussian. The action is `center + scale·tanh(mean)`, with the center and scale of the action box, which the caller applies.

The export is checked for determinism (the same network gives the same bytes). The recurrent models are also checked by ONNX Runtime, outside the Go tests (see [recurrent layers](#recurrent-layers)).

### Reading ONNX back

`export.ReadNetwork` and `export.LoadNetwork` read a network written by `export.WriteNetwork` back into a gopher-learn `nn.Network`, with a small protobuf decoder in the package (no dependency). They accept the dense networks the writer produces: Gemm layers, with optional layer normalization or batch normalization (of the inputs, as CrossQ's critics have it, or of the sums; since v0.41) and an activation, the output named `output`, and the labels of a classifier. Any other operator is an error. The weights are float32 in the format, so a read network predicts the same outputs to about 1e-6. A batch normalization is written in inference mode, with its running statistics; its training settings (momentum, renormalization limits, the count of its updates) are not in ONNX, so a read network predicts like the original but continues training from the defaults. Continue training from the gopher-learn format or a checkpoint instead.

```go
n, err := export.LoadNetwork("net.onnx")
y, err := n.Predict(x)
```

The reader is limited to `export.MaxModelBytes` (256 MiB), and every truncation or corruption of a file gives an error, never a panic (tests check both).

### Recurrent layers

`export.SaveGRU` and `export.SaveLSTM` write a GRU or an LSTM from the `recurrent` package as ONNX, with the ONNX `GRU` and `LSTM` operators. The graph takes the observation and the state and returns the output and the new state, so the caller keeps the memory of an episode as `Step` does in Go:

| Model | Inputs | Outputs |
|---|---|---|
| GRU | `obs` [batch, In], `h` [1, batch, Hidden] | `output` [batch, Out], `h_out` |
| LSTM | `obs`, `h`, `c` | `output`, `h_out`, `c_out` |

The output head is a `Gemm` on the new hidden state. Two conversions happen on writing, so the models are standard ONNX:

- **GRU:** ONNX's update gate is one minus the package's, so its weights and bias are negated; the reset gate applies before the recurrent product (`linear_before_reset` = 0), as the package does.
- **LSTM:** the gates are reordered from the package's i, f, o, g to ONNX's i, o, f, c.

Read them back with `export.LoadGRU`, `export.ReadGRU`, `export.LoadLSTM` and `export.ReadLSTM`. They invert both conversions, so a round trip reproduces the steps to float32 precision (the weights are stored as float32). `export.ReadNetwork` reads only dense networks.

```go
g, err := export.LoadGRU("gru.onnx")
out, state, err := g.Step(g.NewState(), obs)
```

The checks: the Go tests compare the round trip and a set of steps computed by ONNX Runtime 1.19 (`export/testdata/recurrent`); the data set `gopher-reward-data/export/recurrent` has the same check, and its `verify_onnxruntime.py` runs the models in ONNX Runtime. The largest difference is about 1e-7.

## Not yet

- Training of bandits and agents from the command (the examples under `examples/` show them with the Go API).

See [the roadmap](../ROADMAP.md#v080--interop-and-tooling).
