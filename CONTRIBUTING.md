# Contributing to gopher-reward

Thanks for your interest in gopher-reward! Contributions of all sizes are welcome: bug reports, documentation fixes, tests and new features.

## Scope

gopher-reward aims to be **reinforcement learning in pure Go for agents that keep learning safely inside a Go service — no cgo, no GPU.** Before working on a larger feature, check the [roadmap](ROADMAP.md) and open an issue to discuss it. Features outside this scope (for example general deep-learning layers or learning from images) will likely be declined.

## Ground rules

- **Standard library and gopher-learn only.** The library must not add other dependencies or require cgo. What gopher-learn provides (networks, optimizers, drift detection, evaluation, persistence of networks) is imported, not copied; what it lacks and is useful beyond reinforcement learning goes into gopher-learn first.
- **Errors, not panics.** Library code returns errors and never calls `log.Fatal`, `os.Exit` or `panic` on bad input. The one exception is an internal invariant: an error that the algorithm's own shapes or constants make impossible goes through `internal/must.OK`, which panics. Training divergence (`nn.ErrNonFinite`), bad configuration and bad input stay errors.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`; the same seed gives the same episodes and the same agent, bit for bit, on the same platform ([across platforms](docs/environments.md#reproducibility-across-platforms)).
- **Safe for concurrent use where a service needs it.** Logs, buffers and agents that a service writes to from many goroutines are tested with the race detector.
- **Tested.** New code comes with tests. Every package other than the examples reaches 95 % statement coverage, and CI fails if total coverage drops below 90 %. Every algorithm has a quality test on an environment whose best policy is known.
- **Documented.** Exported identifiers have doc comments. User-visible changes go into [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

## Development

Requires Go 1.24 or newer and, for linting, [golangci-lint](https://golangci-lint.run/).

```
make vet     # go vet
make test    # all tests
make race    # tests with the race detector
make lint    # golangci-lint
make cover   # coverage report
```

Quality tests train real agents and take a few seconds; `go test -short ./...` skips them. If a change lowers the measured quality, the test fails with the value it reached.

On machines with little memory, limit the Go runtime and the parallelism, for example `GOMEMLIMIT=3GiB go test -short -p 2 ./...`.

## CI

- **Every pull request:** vet, the short tests with the race detector, the short tests with coverage on Go 1.24 and the latest Go, and golangci-lint.
- **Gates and slow quality tests** are skipped under `-short` and do not run on pull requests. The workflow `Gates` (`.github/workflows/gates.yml`) runs one package and test pattern when started by hand; locally, `go test -run <name> -timeout 3h ./<package>`. See [docs/gates.md](docs/gates.md).
- **Examples:** `go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples` compares the output of every example with the data repository; it runs locally, before a release.
- **Pull requests that change Go code** additionally run the tests on 32-bit and build without cgo for ARM, RISC-V and WebAssembly. Documentation-only pull requests skip these.
- **Later, as in gopher-learn:** every reader (logs of transitions, saved agents) gets a fuzz target that runs on pull requests and nightly on `main`, and the hot paths (acting, training steps) get benchmarks that are compared with the base branch.

## Environments and data

Environments for tests are Go code and seeded, so they need no data files. Logs of transitions for off-policy evaluation are generated from these environments by tests. If larger data sets become necessary, they go into a data repository next to this one, as with [gopher-learn-data](https://github.com/breskos/gopher-learn-data). Every feature comes with a runnable example.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep the change focused: one feature or fix per pull request.
3. Run `make vet test lint` before pushing.
4. Describe what changed and why in the pull request.

Branches are named after the roadmap version, for example `feat/v0.1-environments`, `release/v0.1.0` or `docs/…`. Commit messages start with a [gitmoji](https://gitmoji.dev) and say what the change does: `:sparkles:` new feature, `:zap:` performance, `:bug:` fix, `:memo:` documentation, `:white_check_mark:` tests, `:bookmark:` release.

## Releases

Work follows the [roadmap](ROADMAP.md) one minor version at a time. The section of the next version describes what to build; while it is being built, its row in the overview says "in progress" and the changelog collects the changes under `## [X.Y.0] Unreleased`. [RELEASING.md](RELEASING.md) lists every step of a release with the commands.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
