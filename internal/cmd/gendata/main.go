// Command gendata writes the data sets of gopher-reward-data.
//
//	go run ./internal/cmd/gendata -out ../gopher-reward-data
package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/internal/datagen"
)

func main() {
	out := flag.String("out", "../gopher-reward-data", "root folder of the data repository")
	flag.Parse()
	if err := datagen.Write(*out); err != nil {
		log.Fatal(err)
	}
	fmt.Println("data written to", *out)
}
