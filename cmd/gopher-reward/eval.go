package main

import (
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// evalCommand estimates the value of a saved policy on a log of decisions.
func evalCommand(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	policyPath := fs.String("policy", "", "saved bandit policy (bandit.Write)")
	logPath := fs.String("log", "", "CSV log of decisions: x1..xd, action, reward, propensity")
	bootstrap := fs.Int("bootstrap", 1000, "bootstrap resamples for the intervals")
	seed := fs.Uint64("seed", 1, "seed of the bootstrap")
	maxWeight := fs.Float64("maxweight", 0, "clip importance weights at this value (0 for none)")
	lambda := fs.Float64("lambda", 1, "ridge penalty of the reward model used by DR")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *policyPath == "" || *logPath == "" {
		return errors.New("eval needs -policy and -log: a saved bandit policy and a CSV log of decisions; see gopher-reward help")
	}
	learner, err := loadPolicy(*policyPath)
	if err != nil {
		return err
	}
	data, err := readLog(*logPath, learner.Actions())
	if err != nil {
		return err
	}
	policy := func(x []float64) []float64 {
		p, err := learner.Probabilities(x)
		if err != nil {
			return make([]float64, learner.Actions())
		}
		return p
	}
	opt := ope.Options{MaxWeight: *maxWeight, Bootstrap: *bootstrap, Seed: *seed}
	model, err := ope.FitRewardModel(data, learner.Actions(), *lambda)
	if err != nil {
		return fmt.Errorf("reward model: %w", err)
	}
	ips, err := ope.IPS(data, policy, opt)
	if err != nil {
		return err
	}
	snips, err := ope.SNIPS(data, policy, opt)
	if err != nil {
		return err
	}
	dr, err := ope.DR(data, policy, model, opt)
	if err != nil {
		return err
	}
	logged := 0.0
	for _, t := range data {
		logged += t.Reward
	}
	_, _ = fmt.Fprintf(stdout, "decisions %d, logged mean reward %.4f\n", len(data), logged/float64(len(data)))
	_, _ = fmt.Fprintf(stdout, "%-8s %10s %10s %10s %10s\n", "estimate", "value", "low", "high", "ess")
	for _, row := range []struct {
		name string
		e    ope.Estimate
	}{{"IPS", ips}, {"SNIPS", snips}, {"DR", dr}} {
		_, _ = fmt.Fprintf(stdout, "%-8s %10.4f %10.4f %10.4f %10.1f\n", row.name, row.e.Value, row.e.Low, row.e.High, row.e.ESS)
	}
	return nil
}

// loadPolicy reads a learner written with bandit.Write.
func loadPolicy(path string) (bandit.Learner, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	l, err := bandit.Read(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return l, nil
}

// readLog reads a CSV log with columns x1..xd (the state), action, reward and
// propensity. The actions must lie in [0, actions).
func readLog(path string, actions int) ([]transition.Transition, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	if len(recs) < 2 {
		return nil, fmt.Errorf("%s holds no decisions; the log needs a header and at least one row", path)
	}
	col := map[string]int{}
	for i, name := range recs[0] {
		col[name] = i
	}
	dim := 0
	for name := range col {
		if n, ok := stateIndex(name); ok && n > dim {
			dim = n
		}
	}
	if dim == 0 {
		return nil, fmt.Errorf("%s has no state columns named x1, x2, and so on; name the state columns of the log x1 to xN", path)
	}
	for _, name := range []string{"action", "reward", "propensity"} {
		if _, ok := col[name]; !ok {
			return nil, fmt.Errorf("%s has no column %q; the log needs the columns action, reward and propensity", path, name)
		}
	}
	for i := 1; i <= dim; i++ {
		if _, ok := col[fmt.Sprintf("x%d", i)]; !ok {
			return nil, fmt.Errorf("%s has no column x%d; the state columns must run from x1 without gaps", path, i)
		}
	}
	out := make([]transition.Transition, 0, len(recs)-1)
	for line, rec := range recs[1:] {
		get := func(name string) (float64, error) {
			v, err := strconv.ParseFloat(strings.TrimSpace(rec[col[name]]), 64)
			if err != nil {
				return 0, fmt.Errorf("%s line %d, column %s: %w", path, line+2, name, err)
			}
			return v, nil
		}
		x := make([]float64, dim)
		for i := range dim {
			if x[i], err = get(fmt.Sprintf("x%d", i+1)); err != nil {
				return nil, err
			}
		}
		a, err := get("action")
		if err != nil {
			return nil, err
		}
		if a != float64(int(a)) || int(a) < 0 || int(a) >= actions {
			return nil, fmt.Errorf("%s line %d: action %v outside [0, %d); the policy has %d actions, numbered from 0", path, line+2, a, actions, actions)
		}
		r, err := get("reward")
		if err != nil {
			return nil, err
		}
		p, err := get("propensity")
		if err != nil {
			return nil, err
		}
		if !(p > 0 && p <= 1) {
			return nil, fmt.Errorf("%s line %d: propensity %v outside (0, 1]; log the probability with which the action was chosen", path, line+2, p)
		}
		out = append(out, transition.Transition{
			State: x, Action: []float64{a}, Reward: r, NextState: x, Done: true, Probability: p,
		})
	}
	return out, nil
}

// stateIndex returns n for a column named x<n>.
func stateIndex(name string) (int, bool) {
	if !strings.HasPrefix(name, "x") {
		return 0, false
	}
	n, err := strconv.Atoi(name[1:])
	if err != nil || n < 1 {
		return 0, false
	}
	return n, true
}
