package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/breskos/gopher-reward/agent"
)

// maxBody bounds a request body.
const maxBody = 1 << 20

// serveCommand runs an agent over HTTP until interrupted, then saves its state.
func serveCommand(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	statePath := fs.String("state", "", "agent state file: loaded if it exists, saved on shutdown")
	addr := fs.String("addr", ":8080", "address to listen on")
	actions := fs.Int("actions", 0, "number of actions (needed when there is no state file)")
	dim := fs.Int("dim", 0, "features of a context (needed when there is no state file)")
	epsilon := fs.Float64("epsilon", 0.1, "exploration rate of the default learner")
	floor := fs.Float64("floor", 0, "minimum probability of every action (MinProbability)")
	seed := fs.Uint64("seed", 1, "seed of the agent")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *statePath == "" {
		return errors.New("serve needs -state: an agent state saved with agent.Save; see gopher-reward help")
	}
	cfg := agent.Config{Actions: *actions, Dim: *dim, Epsilon: *epsilon, MinProbability: *floor, Seed: *seed}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return serve(ctx, stdout, *addr, *statePath, cfg)
}

// serve listens on addr until ctx is done, then shuts down and saves the state.
func serve(ctx context.Context, stdout io.Writer, addr, statePath string, cfg agent.Config) error {
	a, err := loadOrNew(statePath, cfg)
	if err != nil {
		return err
	}
	srv := &http.Server{Addr: addr, Handler: newHandler(a), ReadHeaderTimeout: 5 * time.Second}
	errc := make(chan error, 1)
	go func() { errc <- srv.ListenAndServe() }()
	_, _ = fmt.Fprintf(stdout, "serving on %s, state in %s\n", addr, statePath)

	select {
	case err := <-errc:
		if !errors.Is(err, http.ErrServerClosed) {
			return err
		}
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdown); err != nil {
			return fmt.Errorf("shutdown: %w", err)
		}
	}
	if err := saveState(statePath, a); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "state saved to %s\n", statePath)
	return nil
}

// loadOrNew returns the agent saved at path, or a new agent when there is no file yet.
func loadOrNew(path string, cfg agent.Config) (*agent.Agent, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return agent.New(cfg)
	}
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	a, err := agent.Read(f, cfg)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return a, nil
}

// saveState writes the agent to path through a temporary file, so a failed
// save leaves the previous state in place.
func saveState(path string, a *agent.Agent) error {
	tmp := path + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if err := a.Write(f); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

// newHandler serves an agent: POST /act for a decision, POST /reward for the
// reward of a decision, GET /status for the version and the drift flag.
func newHandler(a *agent.Agent) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /act", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			X []float64 `json:"x"`
		}
		if !decode(w, r, &in) {
			return
		}
		d, err := a.Act(in.X)
		if err != nil {
			writeError(w, http.StatusBadRequest, err)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"id": d.ID, "action": d.Action, "probability": d.Probability})
	})
	mux.HandleFunc("POST /reward", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			ID     string  `json:"id"`
			Reward float64 `json:"reward"`
		}
		if !decode(w, r, &in) {
			return
		}
		err := a.Reward(in.ID, in.Reward)
		switch {
		case errors.Is(err, agent.ErrUnknownEvent):
			writeError(w, http.StatusNotFound, err)
		case err != nil:
			writeError(w, http.StatusBadRequest, err)
		default:
			w.WriteHeader(http.StatusNoContent)
		}
	})
	mux.HandleFunc("GET /status", func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"version": a.Version(), "drifted": a.Drifted()})
	})
	return mux
}

// decode reads a JSON body of at most maxBody bytes. It writes the error and
// returns false when the body is not valid.
func decode(w http.ResponseWriter, r *http.Request, v any) bool {
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBody))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		writeError(w, http.StatusBadRequest, fmt.Errorf("body: %w", err))
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v) // the status is already sent
}

func writeError(w http.ResponseWriter, status int, err error) {
	writeJSON(w, status, map[string]string{"error": err.Error()})
}
