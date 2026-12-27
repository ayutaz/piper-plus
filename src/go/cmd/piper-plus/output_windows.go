//go:build windows

package main

import (
	"errors"
	"syscall"
)

// Windows has no SIGPIPE: a write to a closed pipe fails with an error.
func ignoreSIGPIPE() {}

// errorNoData is ERROR_NO_DATA ("The pipe is being closed").
const errorNoData = syscall.Errno(232)

func isPlatformBrokenPipe(err error) bool {
	return errors.Is(err, syscall.ERROR_BROKEN_PIPE) || errors.Is(err, errorNoData)
}
