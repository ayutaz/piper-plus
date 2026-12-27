//go:build integration && !windows

package main

import (
	"os"
	"syscall"
	"testing"
)

// POSIX helpers of output_file_integration_test.go.

func ofMkfifo(t *testing.T, path string) {
	t.Helper()
	if err := syscall.Mkfifo(path, 0o644); err != nil {
		t.Fatal(err)
	}
}

// ofUnblockFifo ends a reader still waiting in open() on path (the CLI never
// opened it): opening the write end lets the open return, and closing it at
// once gives the reader EOF. When no reader is waiting the open fails
// (ENXIO), which is fine.
func ofUnblockFifo(path string) {
	if f, err := os.OpenFile(path, os.O_WRONLY|syscall.O_NONBLOCK, 0); err == nil {
		_ = f.Close()
	}
}

// ofSocketpair returns the two ends of a Unix stream socketpair: the
// parent's end to read and the child's end to pass as fd 1.
func ofSocketpair(t *testing.T) (parent, child *os.File) {
	t.Helper()
	fds, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM, 0)
	if err != nil {
		t.Fatal(err)
	}
	return os.NewFile(uintptr(fds[0]), "stdout-parent"), os.NewFile(uintptr(fds[1]), "stdout-child")
}
