// Package infer runs networks on one observation at a time without allocating.
// The training loops of the algorithms evaluate a network for every sample of a
// batch and for every action; the networks' own Predict allocates each time.
package infer

import "github.com/breskos/gopher-learn/nn"

// Cache keeps one predictor per network, so a loop that evaluates the same
// networks again and again allocates nothing after the first call. A Cache is not
// safe for concurrent use: each training run owns one.
type Cache struct {
	preds map[*nn.Network]*nn.Predictor
}

// NewCache returns an empty cache.
func NewCache() *Cache {
	return &Cache{preds: make(map[*nn.Network]*nn.Predictor)}
}

// Predict runs net on x. The returned slice belongs to the cache and is
// overwritten by the next call on the same network: copy it to keep it. The
// result equals net.Predict(x).
func (c *Cache) Predict(net *nn.Network, x []float64) ([]float64, error) {
	p, ok := c.preds[net]
	if !ok {
		p = net.NewPredictor()
		c.preds[net] = p
	}
	return p.Predict(x)
}
