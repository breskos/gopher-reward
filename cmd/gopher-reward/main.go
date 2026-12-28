// Command gopher-reward evaluates saved bandit policies offline on a log of
// decisions and serves an agent over HTTP.
//
//	gopher-reward eval  -policy policy.json -log decisions.csv
//	gopher-reward serve -state agent.json -actions 2 -dim 3 -addr :8080
//	gopher-reward train -env cartpole -algo dqn -out net.json
//	gopher-reward version
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
)

const usage = `usage:
  gopher-reward eval  -policy FILE -log FILE [-bootstrap N] [-seed N] [-maxweight W] [-lambda L]
  gopher-reward serve -state FILE [-actions N] [-dim N] [-addr ADDR] [-epsilon E] [-floor M] [-seed N]
  gopher-reward train -env cartpole|pendulum -algo dqn|sac -out FILE [-steps N] [-seed N] [-episodes N] [-onnx FILE]
  gopher-reward version

eval reads a saved bandit policy (bandit.Write) and a CSV log with columns
x1..xd, action, reward and propensity, and prints off-policy estimates of the
policy's value. serve runs an agent over HTTP; its state is loaded from FILE
when it exists and saved there on shutdown. train learns DQN on cart-pole or SAC
on the pendulum, prints the greedy return and writes the network. version
prints the versions of gopher-reward, gopher-learn and Go the binary was built
with.
`

// exit ends the program with the status; tests replace it.
var exit = os.Exit

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			_, _ = fmt.Fprintln(os.Stderr, "gopher-reward:", err)
		}
		exit(2)
	}
}

// run dispatches to a subcommand.
func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		_, _ = fmt.Fprint(stderr, usage)
		return errors.New("no command given; use train, eval, serve or version, or help")
	}
	switch args[0] {
	case "eval":
		return evalCommand(args[1:], stdout, stderr)
	case "serve":
		return serveCommand(args[1:], stdout, stderr)
	case "train":
		return trainCommand(args[1:], stdout, stderr)
	case "version", "-version", "--version":
		return versionCommand(stdout)
	case "help", "-h", "--help":
		_, _ = fmt.Fprint(stdout, usage)
		return nil
	}
	_, _ = fmt.Fprint(stderr, usage)
	return fmt.Errorf("unknown command %q; use train, eval, serve or version, or help", args[0])
}
