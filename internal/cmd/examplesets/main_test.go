package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// fakeCommand builds the example and runs it as an echo, so no example is compiled.
func fakeCommand(name string, args ...string) *exec.Cmd {
	if name == "go" {
		return exec.Command("true")
	}
	return exec.Command("echo", "output of", filepath.Base(name))
}

func TestRunWritesAndChecksTheOutputs(t *testing.T) {
	out := t.TempDir()
	var stdout bytes.Buffer
	if err := run([]string{"-out", out}, &stdout, fakeCommand); err != nil {
		t.Fatal(err)
	}
	for _, ex := range examples {
		data, err := os.ReadFile(filepath.Join(out, ex.folder, "expected-output.txt"))
		if err != nil {
			t.Fatalf("%s: %v", ex.folder, err)
		}
		if !strings.Contains(string(data), "output of") {
			t.Errorf("%s: output %q", ex.folder, data)
		}
	}
	if err := run([]string{"-check", "-out", out}, &stdout, fakeCommand); err != nil {
		t.Fatalf("check of unchanged outputs: %v", err)
	}

	// A changed file is reported by the check.
	if err := os.WriteFile(filepath.Join(out, "sac", "expected-output.txt"), []byte("changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	if err := run([]string{"-check", "-out", out}, &stdout, fakeCommand); err == nil {
		t.Error("changed output accepted")
	}
	if !strings.Contains(stdout.String(), "sac: output differs") {
		t.Errorf("report %q does not name the set", stdout.String())
	}
}

func TestRunOnlyWritesTheChosenSet(t *testing.T) {
	out := t.TempDir()
	if err := run([]string{"-only", "sac", "-out", out}, &bytes.Buffer{}, fakeCommand); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(out, "sac", "expected-output.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(out, "dqn")); !os.IsNotExist(err) {
		t.Errorf("another set was written: %v", err)
	}
}

func TestRunReportsFailures(t *testing.T) {
	out := t.TempDir()
	failing := func(name string, args ...string) *exec.Cmd { return exec.Command("false") }
	if err := run([]string{"-out", out}, &bytes.Buffer{}, failing); err == nil || !strings.Contains(err.Error(), "build") {
		t.Errorf("failed build: %v", err)
	}
	runFails := func(name string, args ...string) *exec.Cmd {
		if name == "go" {
			return exec.Command("true")
		}
		return exec.Command("false")
	}
	if err := run([]string{"-out", out}, &bytes.Buffer{}, runFails); err == nil || !strings.Contains(err.Error(), "run") {
		t.Errorf("failed run: %v", err)
	}
	if err := run([]string{"-unknown"}, &bytes.Buffer{}, fakeCommand); err == nil {
		t.Error("unknown flag accepted")
	}

	// The output folder cannot be created below a regular file.
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-out", filepath.Join(file, "x")}, &bytes.Buffer{}, fakeCommand); err == nil {
		t.Error("folder below a file accepted")
	}

	// The expected file cannot be read when it is a folder.
	blocked := t.TempDir()
	if err := os.MkdirAll(filepath.Join(blocked, "sac", "expected-output.txt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-check", "-only", "sac", "-out", blocked}, &bytes.Buffer{}, fakeCommand); err == nil {
		t.Error("unreadable expected output accepted")
	}
}

func TestMainReportsErrorsThroughFatal(t *testing.T) {
	savedArgs, savedFatal := os.Args, fatal
	defer func() { os.Args, fatal = savedArgs, savedFatal }()
	var reported error
	fatal = func(v ...any) { reported = v[0].(error) }

	os.Args = []string{"examplesets", "-unknown"}
	main()
	if reported == nil {
		t.Fatal("bad flag not reported")
	}
}

// failingWriter stands in for a stdout that cannot be written to.
type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("stdout is closed") }

// A report that cannot be written is an error, in both the write and the check mode.
func TestRunReportsStdoutWriteErrors(t *testing.T) {
	out := t.TempDir()
	if err := run([]string{"-only", "sac", "-out", out}, failingWriter{}, fakeCommand); err == nil {
		t.Error("write mode ignores a stdout that cannot be written to")
	}
	if err := run([]string{"-only", "sac", "-out", out}, &bytes.Buffer{}, fakeCommand); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-check", "-only", "sac", "-out", out}, failingWriter{}, fakeCommand); err == nil {
		t.Error("check mode ignores a stdout that cannot be written to")
	}
}

// The remaining error returns: a scratch folder that cannot be made, an output
// file that cannot be written, and a differing output that cannot be reported.
func TestRunReportsFileAndScratchErrors(t *testing.T) {
	blocker := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(blocker, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("TMPDIR", blocker)
	if err := run([]string{"-only", "sac", "-out", t.TempDir()}, &bytes.Buffer{}, fakeCommand); err == nil {
		t.Error("a scratch folder that cannot be made is accepted")
	}
	t.Setenv("TMPDIR", t.TempDir())

	out := t.TempDir()
	if err := os.MkdirAll(filepath.Join(out, "sac", "expected-output.txt"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-only", "sac", "-out", out}, &bytes.Buffer{}, fakeCommand); err == nil {
		t.Error("an output that cannot be written is accepted")
	}

	out = t.TempDir()
	if err := os.MkdirAll(filepath.Join(out, "sac"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(out, "sac", "expected-output.txt"), []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-check", "-only", "sac", "-out", out}, failingWriter{}, fakeCommand); err == nil {
		t.Error("a differing output is reported to a stdout that cannot be written to")
	}
}
