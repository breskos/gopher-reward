// Command examplesets runs the examples of gopher-reward with the flags of their
// example sets and writes the output of each run to expected-output.txt in the
// data repository. With -check it runs them again and compares, without writing.
//
//	go run ./internal/cmd/examplesets -out ../gopher-reward-data/examples
//	go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples
package main

import (
	"bytes"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/exec"
	"path/filepath"
)

// example is one example set: the example's package and the flags its README
// gives. The run happens in a scratch folder, so only the output is kept.
type example struct {
	folder string
	pkg    string
	args   []string
}

var examples = []example{
	{"reward-shaping", "reward-shaping", nil},
	{"bandit-ope", "bandit-ope", nil},
	{"cartpole", "cartpole", []string{"-episodes", "10", "-out", "transitions.json"}},
	{"pricing", "pricing", nil},
	{"churn", "churn", nil},
	{"inventory", "inventory", nil},
	{"maintenance", "maintenance", nil},
	{"hvac", "hvac", nil},
	{"policy-gradient", "policy-gradient", nil},
	{"dqn", "dqn", nil},
	{"sac", "sac", nil},
	{"agent", "agent", nil},
	{"recurrent", "recurrent", nil},
	{"ars", "ars", nil},
	{"her", "her", nil},
	{"td3", "td3", nil},
	{"offline", "offline", nil},
	{"masks", "masks", nil},
	{"export", "export", nil},
	{"constraints", "constraints", nil},
	{"structured", "structured", nil},
	{"crossq", "crossq", nil},
	{"neural-bandit", "neural-bandit", nil},
}

// fatal reports an error and ends the program; tests replace it.
var fatal = log.Fatal

func main() {
	if err := run(os.Args[1:], os.Stdout, exec.Command); err != nil {
		fatal(err)
	}
}

// run builds and runs the example sets with command, which tests replace, and
// writes or checks their outputs. Progress is reported on stdout.
func run(args []string, stdout io.Writer, command func(name string, args ...string) *exec.Cmd) error {
	fs := flag.NewFlagSet("examplesets", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("out", "../gopher-reward-data/examples", "examples folder of the data repository")
	check := fs.Bool("check", false, "compare the runs with the files instead of writing them")
	only := fs.String("only", "", "run only the example set with this folder name")
	if err := fs.Parse(args); err != nil {
		return err
	}

	scratch, err := os.MkdirTemp("", "examplesets")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(scratch) }()

	failed := false
	for _, ex := range examples {
		if *only != "" && ex.folder != *only {
			continue
		}
		bin := filepath.Join(scratch, ex.pkg)
		build := command("go", "build", "-o", bin, "./examples/"+ex.pkg)
		build.Stderr = os.Stderr
		if err := build.Run(); err != nil {
			return fmt.Errorf("build %s: %w", ex.pkg, err)
		}
		cmd := command(bin, ex.args...)
		cmd.Dir = scratch
		var buf bytes.Buffer
		cmd.Stdout, cmd.Stderr = &buf, &buf
		if err := cmd.Run(); err != nil {
			return fmt.Errorf("run %s: %w\n%s", ex.pkg, err, buf.String())
		}
		path := filepath.Join(*out, ex.folder, "expected-output.txt")
		if *check {
			want, err := os.ReadFile(path)
			if err != nil && !os.IsNotExist(err) {
				return err
			}
			if !bytes.Equal(want, buf.Bytes()) {
				failed = true
				if _, err := fmt.Fprintf(stdout, "%s: output differs from %s\n", ex.folder, path); err != nil {
					return err
				}
				continue
			}
			if _, err := fmt.Fprintf(stdout, "%s: same\n", ex.folder); err != nil {
				return err
			}
			continue
		}
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(stdout, "%s: written\n", ex.folder); err != nil {
			return err
		}
	}
	if failed {
		return errors.New("some example outputs differ")
	}
	return nil
}
