package recurrent

import "errors"

// ErrConfig is matched, with errors.Is, by every error of a configuration that
// the package rejects. The error's own message says which field to change.
var ErrConfig = errors.New("recurrent: invalid configuration")
