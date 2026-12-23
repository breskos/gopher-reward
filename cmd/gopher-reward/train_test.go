package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/persist"
)

// A short DQN run on cart-pole writes a network that loads again and an ONNX file.
func TestTrainDQNWritesNetwork(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a few seconds")
	}
	dir := t.TempDir()
	out := filepath.Join(dir, "net.json")
	onnx := filepath.Join(dir, "net.onnx")
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "cartpole", "-algo", "dqn", "-steps", "3000", "-episodes", "2", "-out", out, "-onnx", onnx}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("train: %v (%s)", err, stderr.String())
	}
	if !strings.Contains(stdout.String(), "dqn on cartpole: mean return") {
		t.Errorf("output %q lacks the evaluation", stdout.String())
	}
	if _, err := persist.LoadNetwork(out); err != nil {
		t.Fatalf("the written network does not load: %v", err)
	}
	if !strings.Contains(stdout.String(), "ONNX written") {
		t.Errorf("no ONNX report: %q", stdout.String())
	}
}

// A short SAC run on the pendulum writes its actor.
func TestTrainSACWritesActor(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a few seconds")
	}
	dir := t.TempDir()
	out := filepath.Join(dir, "actor.json")
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "pendulum", "-algo", "sac", "-steps", "600", "-episodes", "2", "-out", out}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("train: %v (%s)", err, stderr.String())
	}
	if _, err := persist.LoadNetwork(out); err != nil {
		t.Fatalf("the written actor does not load: %v", err)
	}
}

func TestTrainRejectsBadCombinations(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "n.json")
	cases := map[string][]string{
		"no out":          {"-env", "cartpole", "-algo", "dqn"},
		"no env":          {"-algo", "dqn", "-out", out},
		"unknown env":     {"-env", "maze", "-algo", "dqn", "-out", out},
		"unknown algo":    {"-env", "cartpole", "-algo", "bogus", "-out", out},
		"dqn on pendulum": {"-env", "pendulum", "-algo", "dqn", "-steps", "100", "-out", out},
		"sac on cartpole": {"-env", "cartpole", "-algo", "sac", "-steps", "100", "-out", out},
		"zero episodes":   {"-env", "cartpole", "-algo", "dqn", "-episodes", "0", "-out", out},
	}
	for name, args := range cases {
		var stdout, stderr bytes.Buffer
		if err := run(append([]string{"train"}, args...), &stdout, &stderr); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
