package recurrent

import (
	"bytes"
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/formattest"
)

// smallDQN is a short TrainDQN run on a grid with a buffer smaller than the
// number of episodes, so a checkpoint holds a replay that has already dropped
// episodes.
func smallDQN(cell string) DQNConfig {
	return DQNConfig{TotalSteps: 600, Cell: cell, Hidden: 8, SeqLen: 8, BurnIn: 4, BatchSize: 4, BufferEpisodes: 5, Warmup: 60, TargetEvery: 3, Seed: 2}
}

func dqnCheckpointsOf(t *testing.T, cfg DQNConfig, every int) (*DQNResult, []*DQNCheckpoint) {
	t.Helper()
	g, err := envs.NewGridGoal(4)
	if err != nil {
		t.Fatal(err)
	}
	var cps []*DQNCheckpoint
	cfg.CheckpointEvery = every
	cfg.OnCheckpoint = func(cp *DQNCheckpoint) error {
		var buf bytes.Buffer
		if err := cp.Write(&buf); err != nil {
			return err
		}
		back, err := ReadDQNCheckpoint(&buf)
		if err != nil {
			return err
		}
		cps = append(cps, back)
		return nil
	}
	res, err := TrainDQN(context.Background(), g, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

func resumeDQN(t *testing.T, cfg DQNConfig, cp *DQNCheckpoint) (*DQNResult, error) {
	t.Helper()
	g, err := envs.NewGridGoal(4)
	if err != nil {
		t.Fatal(err)
	}
	return ResumeDQN(context.Background(), g, cfg, cp)
}

func requireSameDQN(t *testing.T, name string, want, got *DQNResult) {
	t.Helper()
	if got.Steps != want.Steps || got.Updates != want.Updates || len(got.Returns) != len(want.Returns) ||
		math.Float64bits(got.Loss) != math.Float64bits(want.Loss) {
		t.Fatalf("%s: %d steps, %d updates, %d episodes, loss %v; want %d, %d, %d, %v", name,
			got.Steps, got.Updates, len(got.Returns), got.Loss, want.Steps, want.Updates, len(want.Returns), want.Loss)
	}
	a, b := tensorsOf(want.Net.(cell)), tensorsOf(got.Net.(cell))
	for i := range a {
		for j := range a[i] {
			if math.Float64bits(a[i][j]) != math.Float64bits(b[i][j]) {
				t.Fatalf("%s: tensor %d value %d differs", name, i, j)
			}
		}
	}
}

// A TrainDQN run resumed from any of its checkpoints, after a write and a read,
// gives the same steps, updates, loss and network as the uninterrupted run, bit
// for bit; checkpoints before the warm-up ends are included.
func TestRecurrentDQNResumeMatchesUninterruptedRun(t *testing.T) {
	for _, c := range []string{"gru", "lstm"} {
		cfg := smallDQN(c)
		full, cps := dqnCheckpointsOf(t, cfg, 1)
		if len(cps) < 4 || cps[0].Updates != 0 {
			t.Fatalf("%s: %d checkpoints, the first after %d updates", c, len(cps), cps[0].Updates)
		}
		g, err := envs.NewGridGoal(4)
		if err != nil {
			t.Fatal(err)
		}
		plain, err := TrainDQN(context.Background(), g, cfg)
		if err != nil {
			t.Fatal(err)
		}
		requireSameDQN(t, c+" without checkpoints", full, plain)
		for _, cp := range cps {
			got, err := resumeDQN(t, cfg, cp)
			if err != nil {
				t.Fatalf("%s: resume after %d steps: %v", c, cp.Steps, err)
			}
			requireSameDQN(t, c, full, got)
		}
	}
}

func TestRecurrentDQNCheckpointErrors(t *testing.T) {
	cfg := smallDQN("gru")
	g, _ := envs.NewGridGoal(4)
	for name, change := range map[string]func(*DQNConfig){
		"negative": func(c *DQNConfig) { c.CheckpointEvery = -1 },
		"no sink":  func(c *DQNConfig) { c.CheckpointEvery = 1 },
	} {
		c := cfg
		change(&c)
		if _, err := TrainDQN(context.Background(), g, c); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: error %v, want ErrConfig", name, err)
		}
	}
	if _, err := ResumeDQN(context.Background(), g, cfg, nil); err == nil {
		t.Error("a resume without a checkpoint was accepted")
	}
	stop := errors.New("stop")
	c := cfg
	c.CheckpointEvery, c.OnCheckpoint = 1, func(*DQNCheckpoint) error { return stop }
	if _, err := TrainDQN(context.Background(), g, c); !errors.Is(err, stop) {
		t.Errorf("the error of OnCheckpoint was not returned: %v", err)
	}

	_, cps := dqnCheckpointsOf(t, cfg, 3)
	good := cps[len(cps)-1]
	for name, change := range map[string]func(*DQNCheckpoint){
		"another cell":      func(c *DQNCheckpoint) { c.Cell = "lstm" },
		"too many episodes": func(c *DQNCheckpoint) { c.Replay = append(c.Replay, c.Replay...) },
		"online tensors":    func(c *DQNCheckpoint) { c.Online = c.Online[1:] },
		"target tensors":    func(c *DQNCheckpoint) { c.Target = c.Target[1:] },
		"optimizer":         func(c *DQNCheckpoint) { c.Opt.M = nil },
		"random source":     func(c *DQNCheckpoint) { c.Rng = []byte{1} },
		"episode lengths": func(c *DQNCheckpoint) {
			c.Replay = []StoredEpisode{{Obs: [][]float64{{0, 0}}, Actions: []int{0}, Rewards: []float64{0}}}
		},
		"observation size": func(c *DQNCheckpoint) {
			c.Replay = []StoredEpisode{{Obs: [][]float64{{0}, {0}}, Actions: []int{0}, Rewards: []float64{0}}}
		},
		"action": func(c *DQNCheckpoint) {
			o := c.Replay[0].Obs[0]
			c.Replay = []StoredEpisode{{Obs: [][]float64{o, o}, Actions: []int{9}, Rewards: []float64{0}}}
		},
	} {
		cp := *good
		change(&cp)
		if _, err := resumeDQN(t, cfg, &cp); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}

	var buf bytes.Buffer
	if err := good.Write(&buf); err != nil {
		t.Fatal(err)
	}
	text := buf.String()
	for name, in := range map[string]string{
		"not JSON":      "{",
		"version":       strings.Replace(text, `"version":1`, `"version":9`, 1),
		"unknown field": strings.Replace(text, `{"version"`, `{"extra":1,"version"`, 1),
		"no replay":     strings.Replace(text, `"replay":[`, `"replay":[],"x":[`, 1),
	} {
		if _, err := ReadDQNCheckpoint(strings.NewReader(in)); err == nil {
			t.Errorf("%s: read", name)
		}
	}
	empty := &DQNCheckpoint{Steps: 1, Returns: []float64{1}}
	buf.Reset()
	if err := empty.Write(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadDQNCheckpoint(&buf); err == nil {
		t.Error("a checkpoint without a replay was read")
	}
}

// TestStoredDQNCheckpointFormatV1 reads the stored TrainDQN checkpoint of
// format version 1, resumes it to the end of the run and compares the network's
// first outputs on fixed inputs with the stored ones.
func TestStoredDQNCheckpointFormatV1(t *testing.T) {
	const name = "dqn-checkpoint-v1"
	cfg := smallDQN("gru")
	if *formattest.Update {
		_, cps := dqnCheckpointsOf(t, cfg, 3)
		var buf bytes.Buffer
		if err := cps[len(cps)/2].Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, name+".json", buf.Bytes())
	}
	cp, err := ReadDQNCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
	if err != nil {
		t.Fatalf("a stored checkpoint of version 1 no longer reads: %v", err)
	}
	res, err := resumeDQN(t, cfg, cp)
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	c := res.Net.(cell)
	out := formattest.Outputs(c.inputs(), func(obs []float64) []float64 {
		y, _, err := c.step(c.newState(), obs)
		if err != nil {
			t.Fatal(err)
		}
		return y
	})
	formattest.Values(t, name+".outputs.json", out, 1e-9)
}

// TestStoredDQNCheckpointFormatV1StoredState is TestStoredDQNCheckpointFormatV1
// for a run with StoredState: the stored episodes carry their recurrent states.
func TestStoredDQNCheckpointFormatV1StoredState(t *testing.T) {
	const name = "dqn-checkpoint-v1-stored-state"
	cfg := smallDQN("lstm")
	cfg.StoredState = true
	if *formattest.Update {
		_, cps := dqnCheckpointsOf(t, cfg, 3)
		var buf bytes.Buffer
		if err := cps[len(cps)/2].Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, name+".json", buf.Bytes())
	}
	cp, err := ReadDQNCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
	if err != nil {
		t.Fatalf("a stored checkpoint of version 1 no longer reads: %v", err)
	}
	if len(cp.Replay) == 0 || len(cp.Replay[0].States) == 0 {
		t.Fatal("the stored checkpoint holds no recurrent states")
	}
	res, err := resumeDQN(t, cfg, cp)
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	c := res.Net.(cell)
	out := formattest.Outputs(c.inputs(), func(obs []float64) []float64 {
		y, _, err := c.step(c.newState(), obs)
		if err != nil {
			t.Fatal(err)
		}
		return y
	})
	formattest.Values(t, name+".outputs.json", out, 1e-9)
}
