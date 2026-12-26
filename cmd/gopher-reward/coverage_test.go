package main

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/agent"
	"github.com/breskos/gopher-reward/bandit"
)

func TestEvalRejectsMalformedRows(t *testing.T) {
	dir := t.TempDir()
	policy := writePolicy(t, dir)
	cases := map[string]string{
		"ragged row":     "x1,action,reward,propensity\n1,0,1\n",
		"no reward":      "x1,action,propensity\n1,0,0.5\n",
		"state not read": "x1,action,reward,propensity\nabc,0,1,0.5\n",
	}
	for name, body := range cases {
		log := writeLog(t, dir, "rows.csv", body)
		var out, errOut bytes.Buffer
		if err := run([]string{"eval", "-policy", policy, "-log", log}, &out, &errOut); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestServeCommandReportsListenErrors(t *testing.T) {
	dir := t.TempDir()
	var out, errOut bytes.Buffer
	err := run([]string{"serve", "-addr", "127.0.0.1:99999", "-state", filepath.Join(dir, "s.json")}, &out, &errOut)
	if err == nil {
		t.Fatal("invalid address accepted")
	}
}

func TestServeReportsAStateThatCannotBeRead(t *testing.T) {
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := agent.Config{Actions: 2, Dim: 1, Seed: 1}
	if _, err := loadOrNew(filepath.Join(file, "state.json"), cfg); err == nil {
		t.Error("state below a regular file loaded")
	}
}

// unsaved is a learner the state format does not know, so saving fails.
type unsaved struct{}

func (unsaved) Act([]float64) (bandit.Choice, error)       { return bandit.Choice{}, nil }
func (unsaved) Update([]float64, int, float64) error       { return nil }
func (unsaved) Probabilities([]float64) ([]float64, error) { return []float64{0.5, 0.5}, nil }
func (unsaved) Actions() int                               { return 2 }

func TestSaveStateReportsASaveThatFails(t *testing.T) {
	a, err := agent.New(agent.Config{Actions: 2, Dim: 1, Seed: 1, New: func(bandit.Config) (bandit.Learner, error) {
		return unsaved{}, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "state.json")
	if err := saveState(path, a); err == nil {
		t.Fatal("unsaved learner saved")
	}
	if _, err := os.Stat(path + ".tmp"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("temporary file left behind: %v", err)
	}
}

func TestServeRejectsAnActionWithTheWrongSize(t *testing.T) {
	srv := httptest.NewServer(newHandler(newTestAgent(t)))
	defer srv.Close()
	resp := post(t, srv.URL+"/act", `{"x":[1,2,3]}`)
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("wrong-size context answered with %d", resp.StatusCode)
	}
}

func TestTrainA2COnCartPole(t *testing.T) {
	out := filepath.Join(t.TempDir(), "a2c.json")
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "cartpole", "-algo", "a2c", "-steps", "512", "-episodes", "2", "-out", out}, &stdout, &stderr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(out); err != nil {
		t.Fatal(err)
	}
}

func TestEvalReportsEstimatorErrors(t *testing.T) {
	dir := t.TempDir()
	policy := writePolicy(t, dir)
	log := writeLog(t, dir, "good.csv", "x1,action,reward,propensity\n1,0,1,0.5\n0,1,0,0.5\n1,1,1,0.5\n0,0,0,0.5\n")
	base := []string{"eval", "-policy", policy, "-log", log, "-bootstrap", "20"}
	cases := map[string][]string{
		"negative ridge penalty":   {"-lambda", "-1"},
		"negative weight clipping": {"-maxweight", "-1"},
	}
	for name, extra := range cases {
		var out, errOut bytes.Buffer
		if err := run(append(append([]string(nil), base...), extra...), &out, &errOut); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestTrainReportsFailuresOfTheRunAndTheOutput(t *testing.T) {
	dir := t.TempDir()
	var stdout, stderr bytes.Buffer
	if err := run([]string{"train", "-env", "cartpole", "-algo", "ppo", "-steps", "-1", "-out", filepath.Join(dir, "p.json")}, &stdout, &stderr); err == nil {
		t.Error("negative steps accepted")
	}
	file := filepath.Join(dir, "file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"train", "-env", "cartpole", "-algo", "a2c", "-steps", "512", "-episodes", "1", "-out", filepath.Join(file, "net.json")}, &stdout, &stderr); err == nil {
		t.Error("output below a regular file accepted")
	}
}

func TestServeReportsAStateThatCannotBeSaved(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "absent", "state.json")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	var stdout bytes.Buffer
	err := serve(ctx, &stdout, "127.0.0.1:0", missing, agent.Config{Actions: 2, Dim: 1, Seed: 1})
	if err == nil {
		t.Fatal("state in a missing folder saved")
	}
}

// TestTrainEveryAlgorithmBriefly runs each algorithm of the train command for a
// few hundred steps in short mode, with the ONNX output and the reward scale;
// the longer tests next to it check that the policies learn.
func TestTrainEveryAlgorithmBriefly(t *testing.T) {
	for _, c := range []struct {
		env, algo string
		extra     []string
	}{
		{"cartpole", "dqn", nil},
		{"pendulum", "sac", nil},
		{"pendulum", "ppo", []string{"-scale", "0.1"}},
	} {
		t.Run(c.algo, func(t *testing.T) {
			dir := t.TempDir()
			args := append([]string{"train", "-env", c.env, "-algo", c.algo, "-steps", "300", "-episodes", "1",
				"-out", filepath.Join(dir, "net.json"), "-onnx", filepath.Join(dir, "net.onnx")}, c.extra...)
			var stdout, stderr bytes.Buffer
			if err := run(args, &stdout, &stderr); err != nil {
				t.Fatalf("%v: %v\n%s", args, err, stderr.String())
			}
			for _, f := range []string{"net.json", "net.onnx"} {
				if info, err := os.Stat(filepath.Join(dir, f)); err != nil || info.Size() == 0 {
					t.Errorf("%s: %v", f, err)
				}
			}
			if !strings.Contains(stdout.String(), "ONNX written to") {
				t.Errorf("output %q does not name the ONNX file", stdout.String())
			}
		})
	}
	var stdout, stderr bytes.Buffer
	if err := run([]string{"train", "-env", "cartpole", "-algo", "dqn", "-scale", "0.5", "-out", "x.json"}, &stdout, &stderr); err == nil {
		t.Error("-scale with dqn was accepted")
	}
	if err := run([]string{"train", "-env", "cartpole", "-algo", "ppo", "-scale", "0", "-out", "x.json"}, &stdout, &stderr); err == nil {
		t.Error("-scale 0 was accepted")
	}
	if err := run([]string{"train", "-env", "cartpole", "-algo", "ppo", "-steps", "300", "-episodes", "1",
		"-out", filepath.Join(t.TempDir(), "n.json"), "-onnx", filepath.Join(t.TempDir(), "missing", "dir", "n.onnx")}, &stdout, &stderr); err == nil {
		t.Error("an ONNX path in a missing directory was accepted")
	}
}
