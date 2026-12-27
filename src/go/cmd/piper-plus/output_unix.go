//go:build !windows

package main

import (
	"os/signal"
	"syscall"
)

// ignoreSIGPIPE makes a write to a closed stdout / stderr return EPIPE
// instead of killing the process (the Go runtime raises SIGPIPE for fd 1 and
// 2 otherwise), so the CLI can stop and exit 0 ([std_device] broken_pipe).
func ignoreSIGPIPE() { signal.Ignore(syscall.SIGPIPE) }

func isPlatformBrokenPipe(error) bool { return false }
