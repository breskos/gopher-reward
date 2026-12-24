package datagen

import (
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strconv"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/export"
	"github.com/breskos/gopher-reward/internal/sumtree"
	"github.com/breskos/gopher-reward/recurrent"
)

// The sets below cover what gopher-reward builds beyond the use cases: memory
// tasks, the continuous environments, the environment pool, the Gaussian
// log-probabilities, the sum tree of prioritized replay, and the gradients of the
// recurrent layers. Every one is a pure function of the constants here.

const (
	memoryEpisodes  = 2000
	memorySeed      = 21
	controlEpisodes = 200
	controlSteps    = 200
	gaussSeed       = 22
	gaussStd        = 0.5
	mountainSeed    = 23
	poolEnvs        = 8
	poolSteps       = 50
	poolSeed        = 24
	treeLeaves      = 64
	treeOps         = 5000
	treeSeed        = 25
	gradSeed        = 26
	onnxSeed        = 27
	onnxInputs      = 50
	recOnnxSeed     = 28
	recOnnxSteps    = 20
)

// writeBuilt writes the sets of this file below out.
func writeBuilt(out string) error {
	for _, step := range []func() error{
		func() error { return writeMemory(filepath.Join(out, "memory", "delayed-cue")) },
		func() error { return writePendulumLog(filepath.Join(out, "envs", "pendulum")) },
		func() error { return writeMountainCarLog(filepath.Join(out, "envs", "mountaincar")) },
		func() error { return writePoolReturns(filepath.Join(out, "envs", "pool")) },
		func() error { return writeSumTree(filepath.Join(out, "replay", "sumtree")) },
		func() error { return writeRecurrentGradients(filepath.Join(out, "recurrent")) },
		func() error { return writeONNX(filepath.Join(out, "export", "onnx")) },
		func() error { return writeRecurrentONNX(filepath.Join(out, "export", "recurrent")) },
	} {
		if err := step(); err != nil {
			return err
		}
	}
	return nil
}

// writeMemory logs a uniform random policy on the delayed cue for two delays. The
// random policy answers with probability one half, so its return is exactly 0.5;
// the best return is 1.
func writeMemory(dir string) error {
	for _, delay := range []int{5, 30} {
		rng := rand.New(rand.NewPCG(memorySeed, uint64(delay)))
		var rows [][]string
		total := 0.0
		for ep := range memoryEpisodes {
			seed := rng.Uint64()
			e, err := envs.NewDelayedCue(delay, nil)
			if err != nil {
				return err
			}
			obs, err := e.Reset(rand.New(rand.NewPCG(seed, 0)))
			if err != nil {
				return err
			}
			ret := 0.0
			for t := 0; ; t++ {
				a := rng.IntN(2)
				st, err := e.Step([]float64{float64(a)})
				if err != nil {
					return err
				}
				ret += st.Reward
				rows = append(rows, []string{
					strconv.Itoa(ep), strconv.FormatUint(seed, 10), strconv.Itoa(t),
					fstr(obs[0]), fstr(obs[1]), strconv.Itoa(a), fstr(st.Reward), strconv.FormatBool(st.Done()),
				})
				if st.Done() {
					break
				}
				obs = st.Observation
			}
			total += ret
		}
		if err := writeCSV(filepath.Join(dir, fmt.Sprintf("delay-%d.csv", delay)),
			[]string{"episode", "seed", "step", "obs0", "obs1", "action", "reward", "done"}, rows); err != nil {
			return err
		}
		truth := map[string]any{
			"delay": delay, "episodes": memoryEpisodes, "seed": memorySeed,
			"random_return": 0.5, "optimal_return": 1,
			"measured_random_return": total / memoryEpisodes,
		}
		if err := writeJSON(filepath.Join(dir, fmt.Sprintf("truth-delay-%d.json", delay)), truth); err != nil {
			return err
		}
	}
	return nil
}

// writePendulumLog logs a Gaussian policy with a fixed linear mean and a fixed
// standard deviation on the pendulum. Each row holds the unclipped sample, its
// log-density and the reward, so the log-density can be recomputed and the
// episode replayed from its seed.
func writePendulumLog(dir string) error {
	gain := []float64{-1.5, -0.5, 0.2}
	rng := rand.New(rand.NewPCG(gaussSeed, 1))
	var rows [][]string
	for ep := range controlEpisodes {
		seed := rng.Uint64()
		e, err := envs.NewPendulum(nil)
		if err != nil {
			return err
		}
		obs, err := e.Reset(rand.New(rand.NewPCG(seed, 0)))
		if err != nil {
			return err
		}
		for t := range controlSteps {
			mean := 0.0
			for j := range obs {
				mean += gain[j] * obs[j]
			}
			z := mean + gaussStd*rng.NormFloat64()
			logp := gaussianLogDensity(z, mean, gaussStd)
			st, err := e.Step([]float64{clamp(z, -2, 2)})
			if err != nil {
				return err
			}
			rows = append(rows, []string{
				strconv.Itoa(ep), strconv.FormatUint(seed, 10), strconv.Itoa(t),
				fstr(obs[0]), fstr(obs[1]), fstr(obs[2]),
				fstr(mean), fstr(gaussStd), fstr(z), fstr(logp), fstr(st.Reward), strconv.FormatBool(st.Done()),
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return writeCSV(filepath.Join(dir, "gaussian-logged.csv"),
		[]string{"episode", "seed", "step", "obs0", "obs1", "obs2", "mean", "std", "sample", "logprob", "reward", "done"}, rows)
}

// gaussianLogDensity is the log-density of x under N(mean, std²).
func gaussianLogDensity(x, mean, std float64) float64 {
	z := (x - mean) / std
	return -0.5*z*z - math.Log(std) - 0.5*math.Log(2*math.Pi)
}

func clamp(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }

// writeMountainCarLog logs uniform random torques on the mountain car, replayable
// from the seed of every episode.
func writeMountainCarLog(dir string) error {
	rng := rand.New(rand.NewPCG(mountainSeed, 1))
	var rows [][]string
	for ep := range controlEpisodes {
		seed := rng.Uint64()
		e, err := envs.NewMountainCar(nil)
		if err != nil {
			return err
		}
		obs, err := e.Reset(rand.New(rand.NewPCG(seed, 0)))
		if err != nil {
			return err
		}
		for t := 0; ; t++ {
			a := 2*rng.Float64() - 1
			st, err := e.Step([]float64{a})
			if err != nil {
				return err
			}
			rows = append(rows, []string{
				strconv.Itoa(ep), strconv.FormatUint(seed, 10), strconv.Itoa(t),
				fstr(obs[0]), fstr(obs[1]), fstr(a), fstr(st.Reward), strconv.FormatBool(st.Done()),
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return writeCSV(filepath.Join(dir, "random.csv"),
		[]string{"episode", "seed", "step", "obs0", "obs1", "action", "reward", "done"}, rows)
}

// writePoolReturns records the return of poolEnvs pendulum episodes run one after
// another, with fixed actions. The pool must reproduce them exactly.
func writePoolReturns(dir string) error {
	var rows [][]string
	for i := range poolEnvs {
		seed := uint64(poolSeed + i)
		ret, err := runPendulum(seed, poolSteps)
		if err != nil {
			return err
		}
		rows = append(rows, []string{strconv.Itoa(i), strconv.FormatUint(seed, 10), strconv.Itoa(poolSteps), fstr(ret)})
	}
	return writeCSV(filepath.Join(dir, "sequential-returns.csv"),
		[]string{"env", "seed", "steps", "return"}, rows)
}

// PoolActions returns the fixed action of env i at step t, shared by the
// generator and its test.
func PoolActions(seed uint64, t int) float64 {
	return 4*math.Mod(float64(seed)*0.618+float64(t)*0.377, 1) - 2
}

// runPendulum plays steps steps of a pendulum episode with PoolActions.
func runPendulum(seed uint64, steps int) (float64, error) {
	e, err := envs.NewPendulum(nil)
	if err != nil {
		return 0, err
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(seed, 0))); err != nil {
		return 0, err
	}
	ret := 0.0
	for t := range steps {
		st, err := e.Step([]float64{PoolActions(seed, t)})
		if err != nil {
			return 0, err
		}
		ret += st.Reward
	}
	return ret, nil
}

// writeSumTree logs operations on a sum tree with the brute-force answer of every
// query. Priorities are multiples of 1/4, so the sums are exact.
func writeSumTree(dir string) error {
	rng := rand.New(rand.NewPCG(treeSeed, 1))
	prio := make([]float64, treeLeaves)
	var rows [][]string
	for range treeOps {
		total := 0.0
		for _, p := range prio {
			total += p
		}
		if rng.IntN(3) == 0 && total > 0 {
			u := float64(rng.IntN(int(total*4))) / 4 // a multiple of 1/4 below the total
			want := bruteFind(prio, u)
			rows = append(rows, []string{"find", fstr(u), "", strconv.Itoa(want)})
			continue
		}
		i := rng.IntN(treeLeaves)
		p := float64(rng.IntN(13)) / 4 // 0 to 3
		prio[i] = p
		rows = append(rows, []string{"set", "", strconv.Itoa(i) + "," + fstr(p), ""})
	}
	// The check of the tree against the brute force is part of the generator.
	if err := replayTree(rows); err != nil {
		return err
	}
	return writeCSV(filepath.Join(dir, "ops.csv"), []string{"op", "u", "set", "want"}, rows)
}

// bruteFind is the first index whose inclusive prefix sum exceeds u.
func bruteFind(prio []float64, u float64) int {
	sum := 0.0
	for i, p := range prio {
		sum += p
		if sum > u {
			return i
		}
	}
	return len(prio) - 1
}

// replayTree runs the operations on a sum tree and checks every query.
func replayTree(rows [][]string) error {
	t, err := sumtree.New(treeLeaves)
	if err != nil {
		return err
	}
	for _, r := range rows {
		if r[0] == "set" {
			var i int
			var p float64
			if _, err := fmt.Sscanf(r[2], "%d,%g", &i, &p); err != nil {
				return err
			}
			if err := t.Set(i, p); err != nil {
				return err
			}
			continue
		}
		u, err := strconv.ParseFloat(r[1], 64)
		if err != nil {
			return err
		}
		want, _ := strconv.Atoi(r[3])
		if got := t.Find(u); got != want {
			return fmt.Errorf("sumtree: Find(%g) = %d, brute force %d", u, got, want)
		}
	}
	return nil
}

// writeRecurrentGradients stores, for a small GRU and LSTM, the gradient of an
// episode loss by finite differences. The test checks the back-propagation
// through time against it.
func writeRecurrentGradients(dir string) error {
	rng := rand.New(rand.NewPCG(gradSeed, 1))
	const T, in, hidden, out = 4, 2, 3, 2
	xs := make([][]float64, T)
	targets := make([][]float64, T)
	for k := range T {
		xs[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
		targets[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
	}
	gru, err := recurrent.NewGRU(in, hidden, out, rng)
	if err != nil {
		return err
	}
	lstm, err := recurrent.NewLSTM(in, hidden, out, rng)
	if err != nil {
		return err
	}
	gruGrad, err := finiteGradient(gru.Forward, gru.Parameters(), xs, targets)
	if err != nil {
		return err
	}
	lstmGrad, err := finiteGradient(lstm.Forward, lstm.Parameters(), xs, targets)
	if err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "gradients.json"), map[string]any{
		"seed": gradSeed, "in": in, "hidden": hidden, "out": out, "inputs": xs, "targets": targets,
		"gru_params": gru.Parameters(), "gru_numeric": gruGrad,
		"lstm_params": lstm.Parameters(), "lstm_numeric": lstmGrad,
	})
}

// finiteGradient returns the central-difference gradient of the squared-error
// loss of an episode for every parameter tensor, which ps shares memory with.
func finiteGradient(forward func([][]float64) (*recurrent.Trace, error), ps [][]float64, xs, targets [][]float64) ([][]float64, error) {
	loss := func() (float64, error) {
		tr, err := forward(xs)
		if err != nil {
			return 0, err
		}
		l := 0.0
		for k := range xs {
			for o := range targets[k] {
				d := tr.Output[k][o] - targets[k][o]
				l += 0.5 * d * d
			}
		}
		return l, nil
	}
	const h = 1e-6
	grad := make([][]float64, len(ps))
	for ti, p := range ps {
		grad[ti] = make([]float64, len(p))
		for i := range p {
			orig := p[i]
			p[i] = orig + h
			up, err := loss()
			if err != nil {
				return nil, err
			}
			p[i] = orig - h
			down, err := loss()
			if err != nil {
				return nil, err
			}
			p[i] = orig
			grad[ti][i] = (up - down) / (2 * h)
		}
	}
	return grad, nil
}

// writeONNX writes a fixed network with the ONNX writer and the outputs of the
// network for onnxInputs inputs; the reader must predict them to float32 precision.
func writeONNX(dir string) error {
	rng := rand.New(rand.NewPCG(onnxSeed, 1))
	net, err := nn.New(nn.Config{
		Inputs: 4, Hidden: []int{6, 5}, Outputs: 3,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Softmax, LayerNorm: true,
		Rand: rng,
	})
	if err != nil {
		return err
	}
	if err := mkdir(dir); err != nil {
		return err
	}
	if err := export.SaveNetwork(filepath.Join(dir, "network.onnx"), net); err != nil {
		return err
	}
	var inputs, outputs [][]float64
	for range onnxInputs {
		x := make([]float64, 4)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		y, err := net.Predict(x)
		if err != nil {
			return err
		}
		inputs = append(inputs, x)
		outputs = append(outputs, y)
	}
	return writeJSON(filepath.Join(dir, "expected.json"), map[string]any{
		"seed": onnxSeed, "inputs": inputs, "outputs": outputs,
	})
}

// writeRecurrentONNX writes a fixed GRU and a fixed LSTM with the ONNX writer, and
// the outputs and states of each for one episode of recurrentSteps observations.
// The readers must reproduce them to float32 precision, and ONNX Runtime must
// compute the same (see README.md in the data set).
func writeRecurrentONNX(dir string) error {
	rng := rand.New(rand.NewPCG(recOnnxSeed, 1))
	const in, hidden, out = 3, 4, 2
	gru, err := recurrent.NewGRU(in, hidden, out, rng)
	if err != nil {
		return err
	}
	lstm, err := recurrent.NewLSTM(in, hidden, out, rng)
	if err != nil {
		return err
	}
	if err := mkdir(dir); err != nil {
		return err
	}
	if err := export.SaveGRU(filepath.Join(dir, "gru.onnx"), gru); err != nil {
		return err
	}
	if err := export.SaveLSTM(filepath.Join(dir, "lstm.onnx"), lstm); err != nil {
		return err
	}
	obs := make([][]float64, recOnnxSteps)
	for k := range obs {
		obs[k] = make([]float64, in)
		for j := range obs[k] {
			obs[k][j] = rng.NormFloat64()
		}
	}
	gruOut, gruStates, err := runEpisode(gru.NewState(), obs, gru.Step)
	if err != nil {
		return err
	}
	lstmOut, lstmStates, err := runEpisode(lstm.NewState(), obs, lstm.Step)
	if err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "expected.json"), map[string]any{
		"seed": recOnnxSeed, "in": in, "hidden": hidden, "out": out, "obs": obs,
		"gru_outputs": gruOut, "gru_states": gruStates,
		"lstm_outputs": lstmOut, "lstm_states": lstmStates,
	})
}

// runEpisode steps a recurrent network through obs from state and returns the
// output and the state after every step.
func runEpisode(state recurrent.State, obs [][]float64, step func(recurrent.State, []float64) ([]float64, recurrent.State, error)) ([][]float64, [][]float64, error) {
	outs := make([][]float64, len(obs))
	states := make([][]float64, len(obs))
	for k, x := range obs {
		y, next, err := step(state, x)
		if err != nil {
			return nil, nil, err
		}
		outs[k], states[k], state = y, next, next
	}
	return outs, states, nil
}
