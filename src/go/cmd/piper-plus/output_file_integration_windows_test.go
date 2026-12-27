//go:build integration && windows

package main

import (
	"os"
	"testing"
)

// Windows stand-ins of the POSIX helpers of output_file_integration_test.go.
// The cases that use them (fifo, socket) are posix-only, so these are never
// reached on Windows.

func ofMkfifo(t *testing.T, path string) {
	t.Helper()
	t.Fatalf("named pipe %s: not on Windows", path)
}

func ofUnblockFifo(string) {}

func ofSocketpair(t *testing.T) (parent, child *os.File) {
	t.Helper()
	t.Fatal("socketpair: not on Windows")
	return nil, nil
}
