// Package cfgerr marks the errors of a rejected configuration, so that a
// package's ErrConfig matches them with errors.Is while their message stays
// the package's own.
package cfgerr

// Wrap returns err marked with sentinel: errors.Is matches both, and the
// message is err's. A nil err gives nil.
func Wrap(sentinel, err error) error {
	if err == nil {
		return nil
	}
	return marked{sentinel, err}
}

type marked struct{ sentinel, err error }

func (m marked) Error() string   { return m.err.Error() }
func (m marked) Unwrap() []error { return []error{m.sentinel, m.err} }
