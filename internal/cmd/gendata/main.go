// Command gendata writes the data sets of gopher-reward-data.
//
//	go run ./internal/cmd/gendata -out ../gopher-reward-data
package main

import (
	"flag"
	"fmt"
	"io"
	"log"
	"os"

	"github.com/breskos/gopher-reward/internal/datagen"
)

// fatal reports an error and ends the program; tests replace it.
var fatal = log.Fatal

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fatal(err)
	}
}

// run writes the data sets to the folder given by -out and reports it on stdout.
func run(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("gendata", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	out := fs.String("out", "../gopher-reward-data", "root folder of the data repository")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if err := datagen.Write(*out); err != nil {
		return err
	}
	_, err := fmt.Fprintln(stdout, "data written to", *out)
	return err
}
