package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/export"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/sac"
	"github.com/breskos/gopher-reward/space"
)

// trainCommand trains an algorithm on a built-in environment, evaluates the
// policy, and writes its network.
func trainCommand(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	envName := fs.String("env", "", "environment: cartpole, pendulum or mountaincar")
	algo := fs.String("algo", "", "algorithm: dqn (cartpole), sac (pendulum, mountaincar), ppo or a2c (any)")
	steps := fs.Int("steps", 0, "environment steps (default: 80,000 for dqn, 15,000 for sac, 300,000 for ppo and a2c)")
	scale := fs.Float64("scale", 1, "reward scale for ppo and a2c; 0.1 is needed on the pendulum")
	seed := fs.Uint64("seed", 1, "seed of the run")
	episodes := fs.Int("episodes", 100, "episodes of the final evaluation")
	out := fs.String("out", "", "file for the trained network (gopher-learn format, loadable again)")
	onnxPath := fs.String("onnx", "", "optional file for the network as ONNX")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" {
		return errors.New("train needs -out: the file the trained policy is written to")
	}
	if *episodes < 1 {
		return errors.New("train needs -episodes of at least 1: the number of evaluation episodes after training")
	}
	e, err := makeEnv(*envName)
	if err != nil {
		return err
	}
	if *scale != 1 {
		if *algo != "ppo" && *algo != "a2c" {
			return errors.New("-scale applies to ppo and a2c only; leave it out for dqn and sac")
		}
		e, err = env.ScaleReward(e, *scale)
		if err != nil {
			return err
		}
	}
	ctx := context.Background()

	var net *nn.Network
	var policy func([]float64) []float64
	switch *algo {
	case "dqn":
		n := orDefault(*steps, 80_000)
		res, err := dqn.Train(ctx, e, dqn.Config{
			TotalSteps: n, Double: true, TargetTau: 0.01, LearningRate: 1e-3, Seed: *seed,
		})
		if err != nil {
			return fmt.Errorf("dqn: %w", err)
		}
		net, policy = res.Q, dqn.Greedy(res.Q)
	case "sac":
		n := orDefault(*steps, 15_000)
		res, err := sac.Train(ctx, e, sac.Config{TotalSteps: n, Seed: *seed})
		if err != nil {
			return fmt.Errorf("sac: %w", err)
		}
		net, policy = res.Actor, sac.Deterministic(res)
	case "ppo", "a2c":
		n := orDefault(*steps, 300_000)
		method := pg.PPO
		if *algo == "a2c" {
			method = pg.A2C
		}
		res, err := pg.Train(ctx, e, pg.Config{Method: method, TotalSteps: n, Seed: *seed}, nil)
		if err != nil {
			return fmt.Errorf("%s: %w", *algo, err)
		}
		net = res.Actor
		if box, ok := e.ActionSpace().(space.Box); ok {
			policy = pg.Mean(res.Actor, box)
		} else {
			policy = pg.Greedy(res.Actor)
		}
	default:
		return fmt.Errorf("unknown -algo %q: use dqn, sac, ppo or a2c", *algo)
	}

	sum, err := eval.Run(ctx, e, policy, eval.Config{Episodes: *episodes, Seed: 1001})
	if err != nil {
		return fmt.Errorf("evaluate: %w", err)
	}
	_, _ = fmt.Fprintf(stdout, "%s on %s: mean return %.1f over %d episodes\n", *algo, *envName, sum.MeanReturn, *episodes)

	if err := persist.SaveNetwork(*out, net); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "network written to %s\n", *out)
	if *onnxPath != "" {
		if err := export.SaveNetwork(*onnxPath, net); err != nil {
			return err
		}
		_, _ = fmt.Fprintf(stdout, "ONNX written to %s\n", *onnxPath)
	}
	return nil
}

// makeEnv returns the built-in environment with that name.
func makeEnv(name string) (env.Env, error) {
	switch name {
	case "cartpole":
		return envs.NewCartPole(nil)
	case "pendulum":
		return envs.NewPendulum(nil)
	case "mountaincar":
		return envs.NewMountainCar(nil)
	case "":
		return nil, errors.New("train needs -env: cartpole, pendulum or mountaincar")
	}
	return nil, fmt.Errorf("unknown -env %q: use cartpole, pendulum or mountaincar", name)
}

// orDefault returns n, or fallback when n is zero.
func orDefault(n, fallback int) int {
	if n == 0 {
		return fallback
	}
	return n
}
