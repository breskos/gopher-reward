# HVAC (SAC against dynamic programming)

Trains SAC to run a room heater over 48 hours with an energy cost and an outdoor cycle, and compares it with the optimum from dynamic programming on a temperature grid and with the thermostat.

Run it with `go run ./examples/hvac`; the flags set the seed and the sizes, see `-h`. The simulator, the learners and the evaluation are in [internal/usecase](../../internal/usecase). The results of several seeds, the lessons and the limits are in [docs/usecases.md](../../docs/usecases.md). The data: `hvac/` in gopher-reward-data.
