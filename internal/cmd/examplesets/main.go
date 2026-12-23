// Command examplesets runs the examples of gopher-reward with the flags of their
// example sets and writes the output of each run to expected-output.txt in the
// data repository. With -check it runs them again and compares, without writing.
//
//	go run ./internal/cmd/examplesets -out ../gopher-reward-data/examples
//	go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples
package main

import (
	"bytes"
	"flag"
	"fmt"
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
}

func main() {
	out := flag.String("out", "../gopher-reward-data/examples", "examples folder of the data repository")
	check := flag.Bool("check", false, "compare the runs with the files instead of writing them")
	only := flag.String("only", "", "run only the example set with this folder name")
	flag.Parse()

	scratch, err := os.MkdirTemp("", "examplesets")
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = os.RemoveAll(scratch) }()

	failed := false
	for _, ex := range examples {
		if *only != "" && ex.folder != *only {
			continue
		}
		bin := filepath.Join(scratch, ex.pkg)
		build := exec.Command("go", "build", "-o", bin, "./examples/"+ex.pkg)
		build.Stderr = os.Stderr
		if err := build.Run(); err != nil {
			log.Fatalf("build %s: %v", ex.pkg, err)
		}
		run := exec.Command(bin, ex.args...)
		run.Dir = scratch
		var buf bytes.Buffer
		run.Stdout, run.Stderr = &buf, &buf
		if err := run.Run(); err != nil {
			log.Fatalf("run %s: %v\n%s", ex.pkg, err, buf.String())
		}
		path := filepath.Join(*out, ex.folder, "expected-output.txt")
		if *check {
			want, err := os.ReadFile(path)
			if err != nil && !os.IsNotExist(err) {
				log.Fatal(err)
			}
			if !bytes.Equal(want, buf.Bytes()) {
				failed = true
				fmt.Printf("%s: output differs from %s\n", ex.folder, path)
				continue
			}
			fmt.Printf("%s: same\n", ex.folder)
			continue
		}
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			log.Fatal(err)
		}
		if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s: written\n", ex.folder)
	}
	if failed {
		os.Exit(1)
	}
}
