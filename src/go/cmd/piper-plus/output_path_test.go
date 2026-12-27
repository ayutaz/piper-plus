package main

import (
	"encoding/json"
	"os"
	"runtime"
	"testing"
)

// stdDevice classifies the strings of path_classification in
// tests/fixtures/output_file/output_file_cases.json as the fixture does for
// this OS (docs/spec/output-file-contract.toml [std_device]: exact string;
// on Windows only "-").
func TestStdDeviceMatchesFixture(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile(repoFixturePath(t, "tests/fixtures/output_file/output_file_cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fx struct {
		PathClassification []struct {
			Path    string `json:"path"`
			Posix   string `json:"posix"`
			Windows string `json:"windows"`
		} `json:"path_classification"`
	}
	if err := json.Unmarshal(raw, &fx); err != nil {
		t.Fatal(err)
	}
	if len(fx.PathClassification) == 0 {
		t.Fatal("no path_classification")
	}
	names := map[int]string{0: "regular", 1: "stdout", 2: "stderr"}
	for _, c := range fx.PathClassification {
		want := c.Posix
		if runtime.GOOS == "windows" {
			want = c.Windows
		}
		if got := names[stdDevice(c.Path)]; got != want {
			t.Errorf("stdDevice(%q) = %s, want %s", c.Path, got, want)
		}
	}
}
