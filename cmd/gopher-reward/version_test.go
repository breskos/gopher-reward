package main

import (
	"bytes"
	"runtime/debug"
	"strings"
	"testing"
)

func TestVersionReportsTheModules(t *testing.T) {
	defer func(f func() (*debug.BuildInfo, bool)) { readBuildInfo = f }(readBuildInfo)
	readBuildInfo = func() (*debug.BuildInfo, bool) {
		return &debug.BuildInfo{
			GoVersion: "go1.24.0",
			Main:      debug.Module{Path: "github.com/breskos/gopher-reward", Version: "v1.0.0"},
			Deps:      []*debug.Module{{Path: "github.com/breskos/gopher-learn", Version: "v0.21.0"}},
		}, true
	}
	var out bytes.Buffer
	if err := run([]string{"version"}, &out, &out); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"gopher-reward v1.0.0", "gopher-learn  v0.21.0", "go1.24.0"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("output %q lacks %q", out.String(), want)
		}
	}
	readBuildInfo = func() (*debug.BuildInfo, bool) {
		return &debug.BuildInfo{Main: debug.Module{Version: "(devel)"}, Deps: []*debug.Module{
			{Path: "github.com/breskos/gopher-learn", Version: "v0.21.0", Replace: &debug.Module{Path: "../gopher-learn"}}}}, true
	}
	out.Reset()
	_ = run([]string{"--version"}, &out, &out)
	if !strings.Contains(out.String(), "(devel)") || !strings.Contains(out.String(), "=> ../gopher-learn") {
		t.Fatalf("output %q", out.String())
	}
	readBuildInfo = func() (*debug.BuildInfo, bool) { return nil, false }
	out.Reset()
	_ = run([]string{"version"}, &out, &out)
	if !strings.Contains(out.String(), "unknown version") {
		t.Fatalf("output %q", out.String())
	}
}
