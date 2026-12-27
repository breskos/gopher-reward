package pg

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/rollout"
)

// withIntrinsic reports a fixed intrinsic reward on every step of the inner
// environment.
type withIntrinsic struct {
	env.Env
	r float64
}

func (w *withIntrinsic) LastIntrinsic() float64 { return w.r }

func TestIntrinsicDefaultsAndChecks(t *testing.T) {
	c, err := Intrinsic{}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.Coef != 0.5 || c.Gamma != 0.99 || c.Episodic {
		t.Errorf("defaults %+v", c)
	}
	for name, bad := range map[string]Intrinsic{
		"negative coef":  {Coef: -1},
		"infinite coef":  {Coef: math.Inf(1)},
		"gamma above 1":  {Gamma: 1.5},
		"negative gamma": {Gamma: -0.1},
	} {
		cfg := smallConfig(PPO, 1)
		cfg.Intrinsic = &bad
		if _, err := Train(context.Background(), &withIntrinsic{Env: mustCartPole(t)}, cfg); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: error %v, want ErrConfig", name, err)
		}
	}
	cfg := smallConfig(PPO, 1)
	cfg.Intrinsic = &Intrinsic{}
	cfg.CheckpointEvery, cfg.OnCheckpoint = 1, func(*Checkpoint) error { return nil }
	if _, err := Train(context.Background(), &withIntrinsic{Env: mustCartPole(t)}, cfg); !errors.Is(err, ErrConfig) {
		t.Errorf("Intrinsic with checkpoints: error %v, want ErrConfig", err)
	}
}

func TestIntrinsicNeedsAReporterAndNoResume(t *testing.T) {
	cfg := smallConfig(PPO, 2)
	cfg.Intrinsic = &Intrinsic{}
	if _, err := Train(context.Background(), mustCartPole(t), cfg); err == nil {
		t.Error("an environment without an intrinsic reward was accepted")
	}
	_, cps := trainWithCheckpoints(t, mustCartPole(t), smallConfig(PPO, 2), 4)
	if len(cps) == 0 {
		t.Fatal("no checkpoint")
	}
	if _, err := Resume(context.Background(), &withIntrinsic{Env: mustCartPole(t)}, cfg, cps[0]); err == nil {
		t.Error("a resume with Intrinsic was accepted")
	}
}

// Without Episodic the intrinsic return goes on past the end of an episode; with
// it, it stops there as the reward's does.
func TestIntrinsicReturnCrossesTheEpisodeEnd(t *testing.T) {
	for _, episodic := range []bool{false, true} {
		h := &intrinsic{cfg: Intrinsic{Coef: 2, Gamma: 0.5, Episodic: episodic}}
		// Step 0 ends an episode with no bonus; step 1 earns a bonus of 1.
		if err := h.add(rollout.Step{}, 0, 0, 0, true); err != nil {
			t.Fatal(err)
		}
		if err := h.add(rollout.Step{}, 1, 0, 0, false); err != nil {
			t.Fatal(err)
		}
		adv := []float64{10, 20}
		m, err := h.combine(1, adv)
		if err != nil {
			t.Fatal(err)
		}
		if m != 0.5 {
			t.Errorf("episodic %v: mean intrinsic reward %v, want 0.5", episodic, m)
		}
		// A_int = {γ·1, 1} without Episodic and {0, 1} with it; adv += 2·A_int.
		want := []float64{10 + 2*0.5, 22}
		if episodic {
			want[0] = 10
		}
		if adv[0] != want[0] || adv[1] != want[1] {
			t.Errorf("episodic %v: advantages %v, want %v", episodic, adv, want)
		}
		if len(h.targets) != 2 {
			t.Errorf("targets %v", h.targets)
		}
		if _, err := h.combine(1, []float64{1}); err == nil {
			t.Error("rollouts of different lengths were accepted")
		}
	}
}

// A run with the intrinsic head trains, reports the intrinsic reward and leaves
// the reward's returns as they are.
func TestIntrinsicRunReportsTheBonus(t *testing.T) {
	cfg := smallConfig(PPO, 3)
	cfg.Intrinsic = &Intrinsic{Episodic: true}
	var reports []Iteration
	cfg.Progress = func(it Iteration) { reports = append(reports, it) }
	res, err := Train(context.Background(), &withIntrinsic{Env: mustCartPole(t), r: 0.25}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(reports) == 0 {
		t.Fatal("no progress")
	}
	for _, it := range reports {
		if it.Intrinsic != 0.25 {
			t.Fatalf("update %d: intrinsic %v, want 0.25", it.Index, it.Intrinsic)
		}
	}
	for _, r := range res.Returns {
		if r != math.Trunc(r) || r < 1 {
			t.Fatalf("return %v: the bonus leaked into the reward", r)
		}
	}
}
