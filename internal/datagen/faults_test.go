package datagen

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

var errFault = errors.New("injected fault")

// faultAfter lets the next *n file operations succeed and fails every later one.
// The returned function restores the operations.
func faultAfter(n *int) func() {
	create, write, mkdir := createFile, writeFileAt, makeDir
	gate := func() error {
		if *n <= 0 {
			return errFault
		}
		*n--
		return nil
	}
	createFile = func(name string) (*os.File, error) {
		if err := gate(); err != nil {
			return nil, err
		}
		return create(name)
	}
	writeFileAt = func(name string, data []byte, perm os.FileMode) error {
		if err := gate(); err != nil {
			return err
		}
		return write(name, data, perm)
	}
	makeDir = func(path string, perm os.FileMode) error {
		if err := gate(); err != nil {
			return err
		}
		return mkdir(path, perm)
	}
	return func() { createFile, writeFileAt, makeDir = create, write, mkdir }
}

// Every file operation of every writer is checked: a failure at that operation
// is reported, so no writer ignores a file it could not write.
func TestWritersReportEveryFailedFileOperation(t *testing.T) {
	writers := map[string]func(string) error{
		"ad selection":        writeAdSelection,
		"drift":               writeDrift,
		"cart-pole":           writeCartPole,
		"shop":                writeShop,
		"bandit example":      writeBanditExample,
		"pricing":             writePricing,
		"churn":               writeChurn,
		"inventory":           writeInventory,
		"maintenance":         writeMaintenance,
		"hvac":                writeHVAC,
		"memory":              writeMemory,
		"pendulum log":        writePendulumLog,
		"mountain car log":    writeMountainCarLog,
		"pool returns":        writePoolReturns,
		"sum tree":            writeSumTree,
		"recurrent gradients": writeRecurrentGradients,
		"onnx":                writeONNX,
		"recurrent onnx":      writeRecurrentONNX,
	}
	for name, w := range writers {
		const big = 1 << 30
		left := big
		restore := faultAfter(&left)
		err := w(t.TempDir())
		restore()
		if err != nil {
			t.Fatalf("%s without faults: %v", name, err)
		}
		ops := big - left
		for k := range ops {
			n := k
			restore := faultAfter(&n)
			err := w(t.TempDir())
			restore()
			if !errors.Is(err, errFault) {
				t.Errorf("%s: failure at operation %d of %d reported as %v", name, k+1, ops, err)
			}
		}
	}
}

// readOnlyAt makes the file of the (n+1)-th create read-only, so its writes fail
// while the earlier files are written normally.
func readOnlyAt(n *int) func() {
	create := createFile
	createFile = func(name string) (*os.File, error) {
		f, err := create(name)
		if err != nil {
			return nil, err
		}
		if *n == 0 {
			_ = f.Close()
			return os.Open(name)
		}
		*n--
		return f, nil
	}
	return func() { createFile = create }
}

// A write that fails after the file was created is reported by every writer.
func TestWritersReportWritesThatFail(t *testing.T) {
	writers := map[string]func(string) error{
		"ad selection":        writeAdSelection,
		"drift":               writeDrift,
		"cart-pole":           writeCartPole,
		"shop":                writeShop,
		"bandit example":      writeBanditExample,
		"pricing":             writePricing,
		"churn":               writeChurn,
		"inventory":           writeInventory,
		"maintenance":         writeMaintenance,
		"hvac":                writeHVAC,
		"memory":              writeMemory,
		"pendulum log":        writePendulumLog,
		"mountain car log":    writeMountainCarLog,
		"pool returns":        writePoolReturns,
		"sum tree":            writeSumTree,
		"recurrent gradients": writeRecurrentGradients,
	}
	for name, w := range writers {
		const big = 1 << 30
		left := big
		restore := readOnlyAt(&left)
		err := w(t.TempDir())
		restore()
		files := big - left
		if err != nil {
			t.Fatalf("%s without faults: %v", name, err)
		}
		for k := range files {
			n := k
			restore := readOnlyAt(&n)
			err := w(t.TempDir())
			restore()
			if err == nil {
				t.Errorf("%s: a read-only file number %d of %d was written", name, k+1, files)
			}
		}
	}
}

// The network exports refuse a target that is a folder.
func TestONNXWritersReportTargetsThatCannotBeWritten(t *testing.T) {
	cases := map[string]struct {
		write  func(string) error
		target string
	}{
		"network": {writeONNX, "network.onnx"},
		"gru":     {writeRecurrentONNX, "gru.onnx"},
		"lstm":    {writeRecurrentONNX, "lstm.onnx"},
	}
	for name, c := range cases {
		dir := t.TempDir()
		if err := os.Mkdir(filepath.Join(dir, c.target), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := c.write(dir); err == nil {
			t.Errorf("%s: a folder in place of the model accepted", name)
		}
	}
}

// The sum tree replay reports rows it cannot read, values it refuses and
// lookups that disagree with the brute force.
func TestReplayTreeReportsMalformedRows(t *testing.T) {
	bad := map[string][][]string{
		"unreadable set":    {{"set", "", "bad", ""}},
		"negative priority": {{"set", "", "0,-1", ""}},
		"wrong lookup":      {{"set", "", "0,1", ""}, {"find", "0.5", "", "7"}},
	}
	for name, rows := range bad {
		if err := replayTree(rows); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
