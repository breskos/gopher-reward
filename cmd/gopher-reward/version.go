package main

import (
	"fmt"
	"io"
	"runtime/debug"
)

// readBuildInfo reads the module versions of the binary; tests replace it.
var readBuildInfo = debug.ReadBuildInfo

// versionCommand prints the version of gopher-reward the binary was built
// from, the version of gopher-learn it uses and the Go version. A binary built
// with go install module@version reports that version; one built from a
// checkout reports (devel).
func versionCommand(stdout io.Writer) error {
	info, ok := readBuildInfo()
	if !ok {
		_, _ = fmt.Fprintln(stdout, "gopher-reward (unknown version: built without module information)")
		return nil
	}
	learn := "unknown"
	for _, d := range info.Deps {
		if d.Path == "github.com/breskos/gopher-learn" {
			learn = d.Version
			if d.Replace != nil {
				learn += " => " + d.Replace.Path + " " + d.Replace.Version
			}
		}
	}
	_, _ = fmt.Fprintf(stdout, "gopher-reward %s\ngopher-learn  %s\n%s\n", info.Main.Version, learn, info.GoVersion)
	return nil
}
