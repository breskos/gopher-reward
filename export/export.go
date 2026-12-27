// Package export writes networks as ONNX, to serve them outside Go. It wraps
// gopher-learn's ONNX writer for dense networks.
//
// What the output means depends on the algorithm: a DQN network outputs one
// Q-value per action; a policy-gradient actor outputs action probabilities
// (softmax); a SAC actor outputs the means and the raw log standard
// deviations of the squashed Gaussian, and the action is center + scale·tanh(mean).
package export

import (
	"io"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/onnx"
)

// WriteNetwork writes the network as ONNX.
func WriteNetwork(w io.Writer, n *nn.Network) error {
	return onnx.Network(w, n)
}

// SaveNetwork writes the network as ONNX to the file at path.
func SaveNetwork(path string, n *nn.Network) error {
	return onnx.SaveNetwork(path, n)
}
