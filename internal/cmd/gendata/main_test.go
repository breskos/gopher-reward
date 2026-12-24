package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRunWritesTheDataSets(t *testing.T) {
	out := filepath.Join(t.TempDir(), "data")
	var stdout bytes.Buffer
	if err := run([]string{"-out", out}, &stdout); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(stdout.String(), out) {
		t.Errorf("report %q does not name the folder", stdout.String())
	}
}

func TestRunReportsBadFlagsAndFolders(t *testing.T) {
	if err := run([]string{"-unknown"}, &bytes.Buffer{}); err == nil {
		t.Error("unknown flag accepted")
	}
	// A folder below a regular file cannot be created.
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-out", filepath.Join(file, "data")}, &bytes.Buffer{}); err == nil {
		t.Error("folder below a file accepted")
	}
}

func TestMainReportsErrorsThroughFatal(t *testing.T) {
	savedArgs, savedFatal := os.Args, fatal
	defer func() { os.Args, fatal = savedArgs, savedFatal }()
	var reported error
	fatal = func(v ...any) { reported = v[0].(error) }

	os.Args = []string{"gendata", "-unknown"}
	main()
	if reported == nil {
		t.Fatal("bad flag not reported")
	}

	reported = nil
	os.Args = []string{"gendata", "-out", t.TempDir()}
	main()
	if reported != nil {
		t.Fatalf("good run reported %v", reported)
	}
}
