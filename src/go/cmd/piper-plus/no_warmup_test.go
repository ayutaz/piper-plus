package main

import (
	"testing"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

// --no-warmup is a persistent flag (synthesis and serve both load a model),
// off by default, with the same meaning as in the Rust, C# and C++ CLIs.
func TestNoWarmupFlag_DefinedPersistentAndOffByDefault(t *testing.T) {
	f := rootCmd.PersistentFlags().Lookup("no-warmup")
	if f == nil {
		t.Fatal("--no-warmup is not a persistent flag")
	}
	if f.DefValue != "false" {
		t.Errorf("--no-warmup default = %q, want \"false\"", f.DefValue)
	}
	if f.Value.Type() != "bool" {
		t.Errorf("--no-warmup type = %q, want bool", f.Value.Type())
	}
}

func TestAppendWarmupOption(t *testing.T) {
	for _, noWarmup := range []bool{false, true} {
		o := &piperplus.LoadOptions{}
		for _, opt := range appendWarmupOption(nil, noWarmup) {
			opt(o)
		}
		if o.NoWarmup != noWarmup {
			t.Errorf("appendWarmupOption(nil, %v): LoadOptions.NoWarmup = %v", noWarmup, o.NoWarmup)
		}
	}
}
