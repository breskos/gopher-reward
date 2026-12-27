package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/agent"
	"github.com/breskos/gopher-reward/bandit"
)

// writePolicy saves an ε-greedy learner that has learned that action 1 pays.
func writePolicy(t *testing.T, dir string) string {
	t.Helper()
	l, err := bandit.NewEpsilonGreedy(bandit.Config{Actions: 2, Dim: 1, Seed: 1}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 200 {
		a := i % 2
		r := 0.0
		if a == 1 {
			r = 1
		}
		if err := l.Update([]float64{1}, a, r); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(dir, "policy.json")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := bandit.Write(f, l); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeLog(t *testing.T, dir, name, body string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestEvalPrintsEstimates(t *testing.T) {
	dir := t.TempDir()
	policy := writePolicy(t, dir)
	log := writeLog(t, dir, "log.csv", "x1,action,reward,propensity\n"+
		"1,0,0,0.5\n1,1,1,0.5\n1,0,0,0.5\n1,1,1,0.5\n")
	var out, errOut bytes.Buffer
	if err := run([]string{"eval", "-policy", policy, "-log", log, "-bootstrap", "50"}, &out, &errOut); err != nil {
		t.Fatalf("eval: %v (%s)", err, errOut.String())
	}
	text := out.String()
	for _, want := range []string{"decisions 4", "logged mean reward 0.5000", "IPS", "SNIPS", "DR"} {
		if !strings.Contains(text, want) {
			t.Errorf("output lacks %q:\n%s", want, text)
		}
	}
}

func TestEvalRejectsBadLogs(t *testing.T) {
	dir := t.TempDir()
	policy := writePolicy(t, dir)
	cases := map[string]string{
		"no state columns": "action,reward,propensity\n0,1,0.5\n",
		"no propensity":    "x1,action,reward\n1,0,1\n",
		"action range":     "x1,action,reward,propensity\n1,5,1,0.5\n",
		"propensity zero":  "x1,action,reward,propensity\n1,0,1,0\n",
		"empty":            "x1,action,reward,propensity\n",
		"not a number":     "x1,action,reward,propensity\n1,0,abc,0.5\n",
		"gap in states":    "x1,x3,action,reward,propensity\n1,1,0,1,0.5\n",
	}
	for name, body := range cases {
		log := writeLog(t, dir, "bad.csv", body)
		var out, errOut bytes.Buffer
		if err := run([]string{"eval", "-policy", policy, "-log", log}, &out, &errOut); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestEvalNeedsFlags(t *testing.T) {
	var out, errOut bytes.Buffer
	if err := run([]string{"eval"}, &out, &errOut); err == nil {
		t.Fatal("eval without flags accepted")
	}
}

func TestRunDispatch(t *testing.T) {
	var out, errOut bytes.Buffer
	if err := run(nil, &out, &errOut); err == nil {
		t.Error("no command accepted")
	}
	if err := run([]string{"train"}, &out, &errOut); err == nil {
		t.Error("unknown command accepted")
	}
	out.Reset()
	if err := run([]string{"help"}, &out, &errOut); err != nil || !strings.Contains(out.String(), "eval") {
		t.Errorf("help: %v %q", err, out.String())
	}
}

func newTestAgent(t *testing.T) *agent.Agent {
	t.Helper()
	a, err := agent.New(agent.Config{Actions: 2, Dim: 1, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// The server serves a decision, takes its reward once, and answers unknown IDs
// with 404.
func TestServeHTTPRoundTrip(t *testing.T) {
	srv := httptest.NewServer(newHandler(newTestAgent(t)))
	defer srv.Close()

	resp := post(t, srv.URL+"/act", `{"x":[1]}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("act: status %d", resp.StatusCode)
	}
	var d struct {
		ID          string  `json:"id"`
		Action      int     `json:"action"`
		Probability float64 `json:"probability"`
	}
	decodeBody(t, resp, &d)
	if d.ID == "" || d.Probability <= 0 {
		t.Fatalf("decision %+v", d)
	}

	if s := post(t, srv.URL+"/reward", `{"id":"`+d.ID+`","reward":1}`).StatusCode; s != http.StatusNoContent {
		t.Fatalf("reward: status %d", s)
	}
	if s := post(t, srv.URL+"/reward", `{"id":"`+d.ID+`","reward":1}`).StatusCode; s != http.StatusNotFound {
		t.Fatalf("second reward: status %d, want 404", s)
	}
	if s := post(t, srv.URL+"/reward", `{"id":"nope","reward":1}`).StatusCode; s != http.StatusNotFound {
		t.Fatalf("unknown id: status %d, want 404", s)
	}
}

func TestServeRejectsBadRequests(t *testing.T) {
	srv := httptest.NewServer(newHandler(newTestAgent(t)))
	defer srv.Close()
	bad := map[string]string{
		"not json":          `{`,
		"unknown field":     `{"x":[1],"y":2}`,
		"wrong feature cnt": `{"x":[1,2]}`,
	}
	for name, body := range bad {
		if s := post(t, srv.URL+"/act", body).StatusCode; s != http.StatusBadRequest {
			t.Errorf("%s: status %d, want 400", name, s)
		}
	}
	if s := post(t, srv.URL+"/reward", `{"id":"e1","reward":"x"}`).StatusCode; s != http.StatusBadRequest {
		t.Errorf("reward not a number: status %d, want 400", s)
	}
	resp, err := http.Get(srv.URL + "/status")
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("status endpoint: %d", resp.StatusCode)
	}
}

// The state survives: a saved agent is loaded again with the same version and
// a decision that was waiting can still be rewarded.
func TestStateFileRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "agent.json")
	cfg := agent.Config{Actions: 2, Dim: 1, Seed: 1}

	a, err := loadOrNew(path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	d, err := a.Act([]float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if err := saveState(path, a); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Fatal("temporary file left behind")
	}

	b, err := loadOrNew(path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Reward(d.ID, 1); err != nil {
		t.Fatalf("waiting decision lost across the state file: %v", err)
	}
	if _, err := loadOrNew(path, agent.Config{Actions: 3, Dim: 1, Seed: 1}); err == nil {
		t.Fatal("loaded with a different number of actions")
	}
}

func TestServeNeedsState(t *testing.T) {
	var out, errOut bytes.Buffer
	if err := run([]string{"serve", "-actions", "2", "-dim", "1"}, &out, &errOut); err == nil {
		t.Fatal("serve without -state accepted")
	}
}

func post(t *testing.T, url, body string) *http.Response {
	t.Helper()
	resp, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = resp.Body.Close() })
	return resp
}

func decodeBody(t *testing.T, resp *http.Response, v any) {
	t.Helper()
	buf := new(bytes.Buffer)
	if _, err := buf.ReadFrom(resp.Body); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(buf.Bytes(), v); err != nil {
		t.Fatalf("body %q: %v", buf.String(), err)
	}
}

// serve listens, answers, and on cancel saves the state to the file, from which
// the agent loads again with the waiting decision intact.
func TestServeUntilCancelledSavesState(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "agent.json")
	cfg := agent.Config{Actions: 2, Dim: 1, Seed: 1}
	ctx, cancel := context.WithCancel(context.Background())
	var out bytes.Buffer
	addr := freeAddr(t)
	done := make(chan error, 1)
	go func() { done <- serve(ctx, &out, addr, path, cfg) }()

	var resp *http.Response
	for range 100 {
		r, err := http.Post("http://"+addr+"/act", "application/json", strings.NewReader(`{"x":[1]}`))
		if err == nil {
			resp = r
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if resp == nil {
		cancel()
		t.Fatal("the server did not answer")
	}
	var d struct {
		ID string `json:"id"`
	}
	decodeBody(t, resp, &d)
	_ = resp.Body.Close()

	cancel()
	if err := <-done; err != nil {
		t.Fatalf("serve: %v", err)
	}
	if !strings.Contains(out.String(), "state saved") {
		t.Fatalf("no save reported: %q", out.String())
	}
	b, err := loadOrNew(path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Reward(d.ID, 1); err != nil {
		t.Fatalf("decision made before the shutdown is lost: %v", err)
	}
}

// serve reports a listen error, here a port that is already in use.
func TestServeReportsListenError(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()
	var out bytes.Buffer
	cfg := agent.Config{Actions: 2, Dim: 1, Seed: 1}
	err = serve(context.Background(), &out, ln.Addr().String(), filepath.Join(t.TempDir(), "a.json"), cfg)
	if err == nil {
		t.Fatal("serving on a busy port did not fail")
	}
}

// freeAddr returns an address on localhost that is free for the test.
func freeAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr
}

// The command rejects a missing state file flag and an unknown flag.
func TestServeCommandFlags(t *testing.T) {
	var out, errOut bytes.Buffer
	if err := serveCommand([]string{"-bogus"}, &out, &errOut); err == nil {
		t.Error("unknown flag accepted")
	}
	if err := serveCommand([]string{}, &out, &errOut); err == nil {
		t.Error("missing -state accepted")
	}
}

func TestLoadPolicyErrors(t *testing.T) {
	dir := t.TempDir()
	if _, err := loadPolicy(filepath.Join(dir, "missing.json")); err == nil {
		t.Error("a missing policy file was accepted")
	}
	bad := writeLog(t, dir, "bad.json", "not a policy")
	if _, err := loadPolicy(bad); err == nil {
		t.Error("a file that is not a policy was accepted")
	}
}

func TestSaveStateErrors(t *testing.T) {
	a := newTestAgent(t)
	if err := saveState(filepath.Join(t.TempDir(), "missing-dir", "a.json"), a); err == nil {
		t.Error("saving into a missing directory succeeded")
	}
}

func TestStateIndex(t *testing.T) {
	for name, want := range map[string]bool{"x1": true, "x12": true, "x0": false, "xa": false, "y1": false, "x": false} {
		if _, ok := stateIndex(name); ok != want {
			t.Errorf("stateIndex(%q) ok = %v, want %v", name, ok, want)
		}
	}
}

func TestEvalCommandErrors(t *testing.T) {
	dir := t.TempDir()
	policy := writePolicy(t, dir)
	var out, errOut bytes.Buffer
	if err := evalCommand([]string{"-bogus"}, &out, &errOut); err == nil {
		t.Error("unknown flag accepted")
	}
	if err := evalCommand([]string{"-policy", filepath.Join(dir, "none.json"), "-log", "x.csv"}, &out, &errOut); err == nil {
		t.Error("a missing policy was accepted")
	}
	if err := evalCommand([]string{"-policy", policy, "-log", filepath.Join(dir, "none.csv")}, &out, &errOut); err == nil {
		t.Error("a missing log was accepted")
	}
}

func TestMainExitsWithStatusTwoOnErrors(t *testing.T) {
	savedArgs, savedExit := os.Args, exit
	defer func() { os.Args, exit = savedArgs, savedExit }()
	status := 0
	exit = func(code int) { status = code }

	os.Args = []string{"gopher-reward", "bogus"}
	main()
	if status != 2 {
		t.Fatalf("exit status %d, want 2", status)
	}
	status = 0
	os.Args = []string{"gopher-reward", "help"}
	main()
	if status != 0 {
		t.Fatalf("help exited with %d", status)
	}
}

func TestOrDefault(t *testing.T) {
	if orDefault(0, 7) != 7 || orDefault(3, 7) != 3 {
		t.Fatal("orDefault does not pick the fallback for zero only")
	}
}
