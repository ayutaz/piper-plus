// Package parallelism provides Phase 1 helpers for issue #383: a small
// resolver that picks an effective worker count for parallel G2P, and a
// generic ordered mapper that runs a function over each sentence with
// optional concurrency.
//
// It is intentionally an internal subpackage so it can be unit-tested
// without depending on the parent piperplus package's CGO transitive
// requirements (onnxruntime_go).
package parallelism

import (
	"context"
	"log/slog"
	"math"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
)

// AutoParallelismCap caps automatic G2P parallelism. The Python side picks
// 4 for the same reason: the ORT session uses ~4 intra-op threads we do not
// want to oversubscribe, and the Japanese G2P engine serializes on a mutex
// around MeCab, so high parallelism degrades to lock contention. Setting
// PIPER_PLUS_G2P_PARALLELISM=1 restores the strictly-serial path.
const AutoParallelismCap = 4

// EnvVarName is the environment variable consulted by Resolve.
const EnvVarName = "PIPER_PLUS_G2P_PARALLELISM"

// Resolve returns the effective worker count for parallel G2P across
// nSentences sentences. Mirrors voice.py:_resolve_g2p_parallelism.
//
// Resolution order:
//   - PIPER_PLUS_G2P_PARALLELISM=1     → 1 (serial, zero-overhead path)
//   - PIPER_PLUS_G2P_PARALLELISM=N≥2   → N (capped at nSentences)
//   - unset / invalid             → auto = min(nSentences, max(2, cores/2),
//     AutoParallelismCap)
//   - nSentences ≤ 1              → 1
func Resolve(nSentences int) int {
	// ParseEnvInt trims surrounding whitespace ("  4", or a trailing newline
	// left by a shell rc) and reads a 64-bit base-10 integer, the grammar of
	// [env_vars.parsing] in docs/spec/ort-session-contract.toml shared by
	// every runtime. An empty or blank value is auto without a warning.
	if raw := os.Getenv(EnvVarName); strings.TrimSpace(raw) != "" {
		n, ok := ParseEnvInt(raw)
		if !ok {
			slog.Warn("ignoring invalid PIPER_PLUS_G2P_PARALLELISM; falling back to auto",
				"value", raw)
		} else {
			// <= 1 is serial; >= 2 is capped at the sentence count.
			hi := math.MaxInt
			if nSentences > 0 {
				hi = nSentences
			}
			return ClampInt64ToInt(n, 1, hi)
		}
	}

	if nSentences <= 1 {
		return 1
	}

	cores := runtime.NumCPU()
	if cores < 2 {
		cores = 2
	}
	auto := cores / 2
	if auto < 2 {
		auto = 2
	}
	if auto > AutoParallelismCap {
		auto = AutoParallelismCap
	}
	if auto > nSentences {
		auto = nSentences
	}
	return auto
}

// ParseEnvInt reads an integer environment value as every runtime does
// ([env_vars.parsing] of docs/spec/ort-session-contract.toml): surrounding
// whitespace is trimmed, then the rest must be a base-10 integer with an
// optional leading '+' or '-' that fits in 64 bits. "2.5", "3abc", "0x5",
// "1 2" and "" are not integers (ok is false). It uses ParseInt with
// bitSize 64 rather than strconv.Atoi, whose range is that of int and so
// rejects 99999999999 on 32-bit platforms.
func ParseEnvInt(raw string) (int64, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return 0, false
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, false
	}
	return n, true
}

// ClampInt64ToInt clamps n to [lo, hi] and returns it as an int, so a
// 64-bit value never wraps when int is 32 bits wide. hi is a thread count;
// a value above math.MaxInt32, the largest an int holds on every platform,
// is returned as math.MaxInt32 even if hi is larger.
func ClampInt64ToInt(n int64, lo, hi int) int {
	if n < int64(lo) {
		return lo
	}
	if n > int64(hi) {
		return hi
	}
	if n > math.MaxInt32 {
		return math.MaxInt32
	}
	return int(n)
}

// Map applies fn to each sentence and returns the results in input order.
// When parallelism ≤ 1 (or len(sentences) ≤ 1) it takes a strictly-serial
// path with no goroutine overhead. Otherwise up to parallelism workers run
// concurrently.
//
// Errors short-circuit: the first error encountered is returned, and other
// in-flight workers are signaled to skip their fn call where possible. The
// returned slice is nil on error.
//
// Map honors ctx cancellation between iterations. Each worker also re-checks
// ctx.Err() before invoking fn to avoid wasted work after a late cancel.
func Map[T any](
	ctx context.Context,
	sentences []string,
	parallelism int,
	fn func(string) (T, error),
) ([]T, error) {
	if len(sentences) == 0 {
		var empty []T
		return empty, nil
	}

	out := make([]T, len(sentences))

	if parallelism <= 1 || len(sentences) == 1 {
		for i, s := range sentences {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			v, err := fn(s)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}

	if parallelism > len(sentences) {
		parallelism = len(sentences)
	}

	sem := make(chan struct{}, parallelism)
	var wg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error

	setErr := func(e error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = e
		}
		errMu.Unlock()
	}
	hasErr := func() bool {
		errMu.Lock()
		defer errMu.Unlock()
		return firstErr != nil
	}

	for i, s := range sentences {
		if err := ctx.Err(); err != nil {
			setErr(err)
			break
		}
		if hasErr() {
			break
		}
		wg.Add(1)
		sem <- struct{}{}
		go func(idx int, sentence string) {
			defer wg.Done()
			defer func() { <-sem }()
			if hasErr() {
				return
			}
			if err := ctx.Err(); err != nil {
				setErr(err)
				return
			}
			v, err := fn(sentence)
			if err != nil {
				setErr(err)
				return
			}
			out[idx] = v
		}(i, s)
	}
	wg.Wait()

	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}
