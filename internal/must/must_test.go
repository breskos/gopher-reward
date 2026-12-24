package must

import (
	"errors"
	"strings"
	"testing"
)

func TestOKAcceptsNil(t *testing.T) {
	OK(nil)
}

func TestOKPanicsWithTheError(t *testing.T) {
	defer func() {
		r := recover()
		msg, ok := r.(string)
		if !ok || !strings.Contains(msg, "shape") {
			t.Fatalf("panic %v, want a message with the error", r)
		}
	}()
	OK(errors.New("shape mismatch"))
	t.Fatal("OK did not panic")
}
