// Package env defines the interface of an environment, the agent interacts
// with, and wrappers that change an environment without changing its code.
//
// An environment starts an episode with [Env.Reset] and advances it with
// [Env.Step]. An episode ends when a step reports Terminated (the goal was
// reached or the system failed) or Truncated (a limit was hit). Environments
// are not safe for concurrent use.
package env
