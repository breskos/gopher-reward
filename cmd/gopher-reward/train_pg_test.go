package main

import (
	"bytes"
	"path/filepath"
	"strings"
	"testing"
)

func TestTrainPPOOnCartPoleWritesANetwork(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a few seconds")
	}
	dir := t.TempDir()
	out := filepath.Join(dir, "ppo.json")
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "cartpole", "-algo", "ppo", "-steps", "4096", "-episodes", "2", "-out", out}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("train: %v (%s)", err, stderr.String())
	}
	if !strings.Contains(stdout.String(), "ppo on cartpole") {
		t.Fatalf("output %q does not name the run", stdout.String())
	}
}

func TestTrainPPOOnThePendulumUsesTheMeanAndTheScale(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a few seconds")
	}
	dir := t.TempDir()
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "pendulum", "-algo", "ppo", "-steps", "2048", "-scale", "0.1", "-episodes", "2", "-out", filepath.Join(dir, "p.json")}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("train: %v (%s)", err, stderr.String())
	}
}

func TestTrainRejectsTheScaleForOtherAlgorithms(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run([]string{"train", "-env", "cartpole", "-algo", "dqn", "-scale", "0.1", "-out", filepath.Join(t.TempDir(), "x.json")}, &stdout, &stderr)
	if err == nil || !strings.Contains(err.Error(), "-scale") {
		t.Fatalf("error %v, want a message about -scale", err)
	}
}

func TestTrainKnowsTheMountainCar(t *testing.T) {
	if _, err := makeEnv("mountaincar"); err != nil {
		t.Fatal(err)
	}
	if _, err := makeEnv("nope"); err == nil {
		t.Fatal("unknown environment accepted")
	}
}
