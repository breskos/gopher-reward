// Package apicheck holds tests across the public packages.
package apicheck

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/ars"
	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/gail"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/recurrent"
	"github.com/breskos/gopher-reward/rnd"
	"github.com/breskos/gopher-reward/sac"
	"github.com/breskos/gopher-reward/td3"
)

// try runs f and fails when it panics, hangs or returns no error.
func try(t *testing.T, name string, f func() error) {
	done := make(chan string, 1)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				done <- fmt.Sprintf("panics: %v", r)
			}
		}()
		if err := f(); err == nil {
			done <- "accepted nil"
			return
		}
		done <- ""
	}()
	select {
	case msg := <-done:
		if msg != "" {
			t.Errorf("%s %s", name, msg)
		}
	case <-time.After(5 * time.Second):
		t.Errorf("%s hangs", name)
	}
}

// Every learner returns an error, and neither panics nor hangs, when it is
// given no environment.
func TestEntryPointsRejectANilEnvironment(t *testing.T) {
	ctx := context.Background()
	try(t, "dqn.Train", func() error { _, err := dqn.Train(ctx, nil, dqn.Config{TotalSteps: 10}); return err })
	try(t, "dqn.TrainBranching", func() error { _, err := dqn.TrainBranching(ctx, nil, dqn.Config{TotalSteps: 10}); return err })
	try(t, "sac.Train", func() error { _, err := sac.Train(ctx, nil, sac.Config{TotalSteps: 10}); return err })
	try(t, "sac.TrainDiscrete", func() error { _, err := sac.TrainDiscrete(ctx, nil, sac.DiscreteConfig{TotalSteps: 10}); return err })
	try(t, "td3.Train", func() error { _, err := td3.Train(ctx, nil, td3.Config{TotalSteps: 10}); return err })
	try(t, "recurrent.Train", func() error {
		_, err := recurrent.Train(ctx, nil, recurrent.Config{TotalSteps: 10, Cell: "gru"})
		return err
	})
	try(t, "recurrent.TrainDQN", func() error { _, err := recurrent.TrainDQN(ctx, nil, recurrent.DQNConfig{TotalSteps: 10}); return err })
	try(t, "rnd.Wrap", func() error { b, _ := rnd.New(2, rnd.Config{}); _, err := rnd.Wrap(nil, b); return err })
	try(t, "gail.Train", func() error { _, err := gail.Train(ctx, nil, gail.Demonstrations{}, gail.Config{}); return err })
	try(t, "ars.Train", func() error { _, err := ars.Train(ctx, nil, ars.Config{}); return err })
	try(t, "pg.Resume", func() error {
		_, err := pg.Resume(ctx, nil, pg.Config{Method: pg.PPO, TotalSteps: 10}, &pg.Checkpoint{})
		return err
	})
}
