package cfgerr

import (
	"errors"
	"testing"
)

func TestWrapKeepsTheMessageAndMatchesBoth(t *testing.T) {
	sentinel := errors.New("x: invalid configuration")
	inner := errors.New("x: Rate must be positive")
	err := Wrap(sentinel, inner)
	if err.Error() != inner.Error() {
		t.Fatalf("message %q, want %q", err, inner)
	}
	if !errors.Is(err, sentinel) || !errors.Is(err, inner) {
		t.Fatal("the wrapped error does not match the sentinel and the cause")
	}
	if Wrap(sentinel, nil) != nil {
		t.Fatal("a nil error was wrapped")
	}
}
