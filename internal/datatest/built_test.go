package datatest

import (
	"encoding/csv"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/export"
	"github.com/breskos/gopher-reward/internal/datagen"
	"github.com/breskos/gopher-reward/internal/sumtree"
	"github.com/breskos/gopher-reward/recurrent"
)

// csvRows reads a CSV file with a header. It returns the rows and the column index
// of every name.
func csvRows(t *testing.T, path string) ([][]string, map[string]int) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }() // read-only file
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	col := make(map[string]int, len(recs[0]))
	for i, name := range recs[0] {
		col[name] = i
	}
	return recs[1:], col
}

// uint64Of parses a seed exactly; a float64 would lose its low bits.
func uint64Of(t *testing.T, s string) uint64 {
	t.Helper()
	v, err := strconv.ParseUint(s, 10, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func num(t *testing.T, s string) float64 {
	t.Helper()
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// episodes splits rows into the groups of one episode, by the episode column.
func episodes(rows [][]string, col map[string]int) [][][]string {
	var out [][][]string
	last := ""
	for _, r := range rows {
		if r[col["episode"]] != last {
			out = append(out, nil)
			last = r[col["episode"]]
		}
		out[len(out)-1] = append(out[len(out)-1], r)
	}
	return out
}

// replay plays every logged episode again from its seed, checks that the
// observations and rewards match the log, and returns the number of steps checked.
func replay(t *testing.T, rows [][]string, col map[string]int, obsCols []string, mk func() (env.Env, error), action func(t *testing.T, r []string) []float64) int {
	t.Helper()
	steps := 0
	for _, ep := range episodes(rows, col) {
		e, err := mk()
		if err != nil {
			t.Fatal(err)
		}
		seed := uint64Of(t, ep[0][col["seed"]])
		obs, err := e.Reset(rand.New(rand.NewPCG(seed, 0)))
		if err != nil {
			t.Fatal(err)
		}
		for i, r := range ep {
			for j, name := range obsCols {
				if math.Abs(obs[j]-num(t, r[col[name]])) > 1e-12 {
					t.Fatalf("episode seed %d step %d: %s is %v in the replay, %s in the log", seed, i, name, obs[j], r[col[name]])
				}
			}
			st, err := e.Step(action(t, r))
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(st.Reward-num(t, r[col["reward"]])) > 1e-12 {
				t.Fatalf("episode seed %d step %d: reward %v in the replay, %s in the log", seed, i, st.Reward, r[col["reward"]])
			}
			steps++
			obs = st.Observation
		}
	}
	return steps
}

// TestMemoryLogsFollowTheCueRule checks the delayed-cue logs: the cue is in the
// first observation, only the decision step pays, the decision answers the cue,
// and the random return is one half.
func TestMemoryLogsFollowTheCueRule(t *testing.T) {
	root := data(t)
	for _, delay := range []int{5, 30} {
		rows, col := csvRows(t, filepath.Join(root, "memory", "delayed-cue", "delay-"+strconv.Itoa(delay)+".csv"))
		var truth struct {
			RandomReturn float64 `json:"random_return"`
			Measured     float64 `json:"measured_random_return"`
		}
		readTruth(t, filepath.Join(root, "memory", "delayed-cue", "truth-delay-"+strconv.Itoa(delay)+".json"), &truth)
		ret := 0.0
		eps := episodes(rows, col)
		for _, ep := range eps {
			if len(ep) != delay+1 {
				t.Fatalf("delay %d: episode of %d steps, want %d", delay, len(ep), delay+1)
			}
			cue := (num(t, ep[0][col["obs0"]]) + 1) / 2
			for i, r := range ep {
				reward := num(t, r[col["reward"]])
				if i != delay {
					if reward != 0 {
						t.Fatalf("delay %d: reward %v before the decision", delay, reward)
					}
					continue
				}
				action := num(t, r[col["action"]])
				want := 0.0
				if action == cue {
					want = 1
				}
				if reward != want {
					t.Fatalf("delay %d: decision %v for cue %v pays %v", delay, action, cue, reward)
				}
				ret += reward
			}
		}
		mean := ret / float64(len(eps))
		if math.Abs(mean-truth.RandomReturn) > 0.03 {
			t.Fatalf("delay %d: random return %.3f, want about %.1f", delay, mean, truth.RandomReturn)
		}
		if math.Abs(mean-truth.Measured) > 1e-12 {
			t.Fatalf("delay %d: truth says %.6f, the log gives %.6f", delay, truth.Measured, mean)
		}
		replay(t, rows, col, []string{"obs0", "obs1"}, func() (env.Env, error) { return envs.NewDelayedCue(delay, nil) },
			func(t *testing.T, r []string) []float64 { return []float64{num(t, r[col["action"]])} })
	}
}

// TestGaussianLogsRecomputeAndReplay checks the pendulum's Gaussian log: the
// log-density follows from the mean, the deviation and the sample, and every
// episode replays from its seed to the same observations and rewards.
func TestGaussianLogsRecomputeAndReplay(t *testing.T) {
	root := data(t)
	rows, col := csvRows(t, filepath.Join(root, "envs", "pendulum", "gaussian-logged.csv"))
	for _, r := range rows {
		mean, std, z := num(t, r[col["mean"]]), num(t, r[col["std"]]), num(t, r[col["sample"]])
		d := (z - mean) / std
		want := -0.5*d*d - math.Log(std) - 0.5*math.Log(2*math.Pi)
		if math.Abs(want-num(t, r[col["logprob"]])) > 1e-9 {
			t.Fatalf("logprob %s, recomputed %v", r[col["logprob"]], want)
		}
	}
	n := replay(t, rows, col, []string{"obs0", "obs1", "obs2"},
		func() (env.Env, error) { return envs.NewPendulum(nil) },
		func(t *testing.T, r []string) []float64 {
			return []float64{math.Max(-2, math.Min(2, num(t, r[col["sample"]])))}
		})
	if n != len(rows) {
		t.Fatalf("replayed %d steps of %d", n, len(rows))
	}
}

// TestMountainCarLogReplays checks that the logged random torques replay exactly.
func TestMountainCarLogReplays(t *testing.T) {
	root := data(t)
	rows, col := csvRows(t, filepath.Join(root, "envs", "mountaincar", "random.csv"))
	replay(t, rows, col, []string{"obs0", "obs1"},
		func() (env.Env, error) { return envs.NewMountainCar(nil) },
		func(t *testing.T, r []string) []float64 { return []float64{num(t, r[col["action"]])} })
}

// TestPoolReproducesSequentialReturns runs the logged pendulum episodes in an
// env.Pool and checks that the returns equal the sequential ones.
func TestPoolReproducesSequentialReturns(t *testing.T) {
	root := data(t)
	rows, col := csvRows(t, filepath.Join(root, "envs", "pool", "sequential-returns.csv"))
	var es []env.Env
	var rngs []*rand.Rand
	for range rows {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		es = append(es, e)
	}
	pool, err := env.NewPool(es...)
	if err != nil {
		t.Fatal(err)
	}
	seeds := make([]uint64, len(rows))
	for i, r := range rows {
		seeds[i] = uint64Of(t, r[col["seed"]])
		rngs = append(rngs, rand.New(rand.NewPCG(seeds[i], 0)))
	}
	if _, err := pool.Reset(rngs); err != nil {
		t.Fatal(err)
	}
	steps := int(num(t, rows[0][col["steps"]]))
	got := make([]float64, len(rows))
	for s := range steps {
		actions := make([][]float64, len(rows))
		for i := range rows {
			actions[i] = []float64{datagen.PoolActions(seeds[i], s)}
		}
		out, err := pool.Step(actions)
		if err != nil {
			t.Fatal(err)
		}
		for i, st := range out {
			got[i] += st.Reward
		}
	}
	for i, r := range rows {
		if math.Abs(got[i]-num(t, r[col["return"]])) > 1e-9 {
			t.Fatalf("env %d: pool return %v, logged %s", i, got[i], r[col["return"]])
		}
	}
}

// TestSumTreeOperationsMatchBruteForce replays the logged sum tree operations
// and checks every query against the brute-force answer, computed here again.
func TestSumTreeOperationsMatchBruteForce(t *testing.T) {
	root := data(t)
	rows, col := csvRows(t, filepath.Join(root, "replay", "sumtree", "ops.csv"))
	tree, err := sumtree.New(64)
	if err != nil {
		t.Fatal(err)
	}
	prio := make([]float64, 64)
	queries := 0
	for _, r := range rows {
		if r[col["op"]] == "set" {
			i, p, err := splitSet(r[col["set"]])
			if err != nil {
				t.Fatal(err)
			}
			prio[i] = p
			if err := tree.Set(i, p); err != nil {
				t.Fatal(err)
			}
			continue
		}
		queries++
		u := num(t, r[col["u"]])
		want, _ := strconv.Atoi(r[col["want"]])
		sum, brute := 0.0, len(prio)-1
		for i, p := range prio {
			sum += p
			if sum > u {
				brute = i
				break
			}
		}
		if brute != want {
			t.Fatalf("logged answer %d, brute force %d for u=%v", want, brute, u)
		}
		if got := tree.Find(u); got != want {
			t.Fatalf("Find(%v) = %d, want %d", u, got, want)
		}
	}
	if queries < 1000 {
		t.Fatalf("only %d queries in the log", queries)
	}
}

// splitSet parses a set operation's "index,priority" field.
func splitSet(s string) (int, float64, error) {
	idx, prio, ok := strings.Cut(s, ",")
	if !ok {
		return 0, 0, strconv.ErrSyntax
	}
	i, err := strconv.Atoi(idx)
	if err != nil {
		return 0, 0, err
	}
	p, err := strconv.ParseFloat(prio, 64)
	return i, p, err
}

// TestRecurrentBPTTMatchesTheFixture checks the gradients of the GRU and the LSTM
// against finite differences stored in the data set.
func TestRecurrentBPTTMatchesTheFixture(t *testing.T) {
	root := data(t)
	raw, err := os.ReadFile(filepath.Join(root, "recurrent", "gradients.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		Seed        uint64      `json:"seed"`
		InputSize   int         `json:"in"`
		HiddenSize  int         `json:"hidden"`
		OutputSize  int         `json:"out"`
		Inputs      [][]float64 `json:"inputs"`
		Targets     [][]float64 `json:"targets"`
		GRUParams   [][]float64 `json:"gru_params"`
		GRUNumeric  [][]float64 `json:"gru_numeric"`
		LSTMParams  [][]float64 `json:"lstm_params"`
		LSTMNumeric [][]float64 `json:"lstm_numeric"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	gru, err := recurrent.NewGRU(fx.InputSize, fx.HiddenSize, fx.OutputSize, rng)
	if err != nil {
		t.Fatal(err)
	}
	if err := gru.SetParameters(fx.GRUParams); err != nil {
		t.Fatal(err)
	}
	compareBPTT(t, "gru", fx.Inputs, fx.Targets, gru.Forward, gru.NewGradients, fx.GRUNumeric)
	lstm, err := recurrent.NewLSTM(fx.InputSize, fx.HiddenSize, fx.OutputSize, rng)
	if err != nil {
		t.Fatal(err)
	}
	if err := lstm.SetParameters(fx.LSTMParams); err != nil {
		t.Fatal(err)
	}
	compareBPTT(t, "lstm", fx.Inputs, fx.Targets, lstm.Forward, lstm.NewGradients, fx.LSTMNumeric)
}

// compareBPTT back-propagates the squared-error loss of an episode and compares
// every gradient with the stored finite difference.
func compareBPTT[G interface{ Parameters() [][]float64 }](t *testing.T, name string, xs, targets [][]float64,
	forward func([][]float64) (*recurrent.Trace, error), newGrads func() G, numeric [][]float64) {
	t.Helper()
	tr, err := forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	dOut := make([][]float64, len(xs))
	for k := range xs {
		dOut[k] = make([]float64, len(targets[k]))
		for o := range targets[k] {
			dOut[k][o] = tr.Output[k][o] - targets[k][o]
		}
	}
	grads := newGrads()
	if err := tr.Backward(dOut, grads); err != nil {
		t.Fatal(err)
	}
	got := grads.Parameters()
	if len(got) != len(numeric) {
		t.Fatalf("%s: %d tensors, fixture has %d", name, len(got), len(numeric))
	}
	for ti := range got {
		for i := range got[ti] {
			if math.Abs(got[ti][i]-numeric[ti][i]) > 1e-5*math.Max(1, math.Abs(numeric[ti][i])) {
				t.Fatalf("%s tensor %d element %d: BPTT %v, fixture %v", name, ti, i, got[ti][i], numeric[ti][i])
			}
		}
	}
}

// TestONNXFileReadsAndPredictsLikeTheWriter reads the logged ONNX file and checks
// its predictions against the outputs of the network it was written from.
func TestONNXFileReadsAndPredictsLikeTheWriter(t *testing.T) {
	root := data(t)
	net, err := export.LoadNetwork(filepath.Join(root, "export", "onnx", "network.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		Inputs  [][]float64 `json:"inputs"`
		Outputs [][]float64 `json:"outputs"`
	}
	raw, err := os.ReadFile(filepath.Join(root, "export", "onnx", "expected.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	for k, x := range fx.Inputs {
		got, err := net.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for o := range got {
			if math.Abs(got[o]-fx.Outputs[k][o]) > 1e-5 {
				t.Fatalf("input %d output %d: read %v, written %v", k, o, got[o], fx.Outputs[k][o])
			}
		}
	}
}

// TestRecurrentONNXReadsAndStepsLikeTheWriter reads the GRU and the LSTM written
// by the ONNX writer and replays the episode of the data set: every output and
// state must match what the writer's networks produced.
func TestRecurrentONNXReadsAndStepsLikeTheWriter(t *testing.T) {
	root := data(t)
	dir := filepath.Join(root, "export", "recurrent")
	var fx struct {
		Obs         [][]float64 `json:"obs"`
		GRUOutputs  [][]float64 `json:"gru_outputs"`
		GRUStates   [][]float64 `json:"gru_states"`
		LSTMOutputs [][]float64 `json:"lstm_outputs"`
		LSTMStates  [][]float64 `json:"lstm_states"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "expected.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	gru, err := export.LoadGRU(filepath.Join(dir, "gru.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	lstm, err := export.LoadLSTM(filepath.Join(dir, "lstm.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	replayEpisode(t, "GRU", gru.NewState(), fx.Obs, gru.Step, fx.GRUOutputs, fx.GRUStates)
	replayEpisode(t, "LSTM", lstm.NewState(), fx.Obs, lstm.Step, fx.LSTMOutputs, fx.LSTMStates)
}

// replayEpisode steps a recurrent network through obs and compares every output
// and state with the expected ones.
func replayEpisode(t *testing.T, name string, state recurrent.State, obs [][]float64,
	step func(recurrent.State, []float64) ([]float64, recurrent.State, error), wantOut, wantState [][]float64) {
	t.Helper()
	for k, x := range obs {
		y, next, err := step(state, x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range y {
			if math.Abs(y[i]-wantOut[k][i]) > 1e-5 {
				t.Fatalf("%s step %d output %d: read %v, written %v", name, k, i, y[i], wantOut[k][i])
			}
		}
		for i := range next {
			if math.Abs(next[i]-wantState[k][i]) > 1e-5 {
				t.Fatalf("%s step %d state %d: read %v, written %v", name, k, i, next[i], wantState[k][i])
			}
		}
		state = next
	}
}
