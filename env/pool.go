package env

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"sync"
)

// Pool runs several independent environments side by side. Reset and Step run
// the environments in parallel, one goroutine each, so an expensive environment
// (a simulator, a physical model) is stepped on all cores. Each environment has
// its own random source, so a pool is as reproducible as its environments.
type Pool struct {
	envs []Env
}

// NewPool returns a pool of the given environments. It needs at least one.
func NewPool(envs ...Env) (*Pool, error) {
	if len(envs) == 0 {
		return nil, errors.New("env: a pool needs at least one environment; pass one per parallel worker")
	}
	for i, e := range envs {
		if e == nil {
			return nil, fmt.Errorf("env: environment %d is nil; every pool entry must be a constructed environment", i)
		}
	}
	return &Pool{envs: append([]Env(nil), envs...)}, nil
}

// Len returns the number of environments.
func (p *Pool) Len() int { return len(p.envs) }

// Env returns environment i of the pool.
func (p *Pool) Env(i int) Env { return p.envs[i] }

// Reset resets environment i with rngs[i] and returns the first observation of
// every environment. It needs one random source per environment.
func (p *Pool) Reset(rngs []*rand.Rand) ([][]float64, error) {
	if len(rngs) != len(p.envs) {
		return nil, fmt.Errorf("env: pool has %d environments, got %d random sources; pass one per environment so every episode is reproducible", len(p.envs), len(rngs))
	}
	obs := make([][]float64, len(p.envs))
	errs := make([]error, len(p.envs))
	p.each(func(i int) {
		obs[i], errs[i] = p.envs[i].Reset(rngs[i])
	})
	for i, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("env: reset of environment %d: %w", i, err)
		}
	}
	return obs, nil
}

// Step applies actions[i] to environment i and returns every step. An error of
// one environment is returned with its index; the other steps are still taken.
func (p *Pool) Step(actions [][]float64) ([]Step, error) {
	if len(actions) != len(p.envs) {
		return nil, fmt.Errorf("env: pool has %d environments, got %d actions; pass one action per environment", len(p.envs), len(actions))
	}
	steps := make([]Step, len(p.envs))
	errs := make([]error, len(p.envs))
	p.each(func(i int) {
		steps[i], errs[i] = p.envs[i].Step(actions[i])
	})
	for i, err := range errs {
		if err != nil {
			return steps, fmt.Errorf("env: step of environment %d: %w", i, err)
		}
	}
	return steps, nil
}

// each runs f for every index and waits for all of them. With one environment
// it runs in the caller's goroutine.
func (p *Pool) each(f func(i int)) {
	if len(p.envs) == 1 {
		f(0)
		return
	}
	var wg sync.WaitGroup
	wg.Add(len(p.envs))
	for i := range p.envs {
		go func() {
			defer wg.Done()
			f(i)
		}()
	}
	wg.Wait()
}
