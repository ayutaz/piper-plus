package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/spf13/cobra"

	"github.com/ayutaz/piper-plus/src/go/phonemize"
	"github.com/ayutaz/piper-plus/src/go/piperplus"
	"github.com/ayutaz/piper-plus/src/go/piperplus/ssml"
)

// CLI flags.
var (
	modelPath       string
	configPath      string
	textInput       string
	language        string
	speakerID       int64
	outputFile      string
	outputDir       string
	noiseScale      float32
	lengthScale     float32
	noiseW          float32
	sentenceSilence float64
	device          string
	streaming       bool
	batchFile       string
	timingOutput    string
	timingFormat    string
	debug           bool
	customDictPaths []string // --custom-dict (repeatable)

	// Additional CLI flags matching C++ implementation.
	showVersion    bool     // --version
	quiet          bool     // -q, --quiet
	outputRaw      bool     // --output-raw
	jsonInput      bool     // --json-input
	listModels     bool     // --list-models
	downloadModel  string   // --download-model NAME
	modelDir       string   // --model-dir DIR
	phonemeSilence []string // --phoneme-silence (repeatable, "phoneme:seconds" format)
	noWarmup       bool     // --no-warmup

	// Voice cloning flags
	referenceAudio      string // --reference-audio PATH
	speakerEmbedding    string // --speaker-embedding PATH
	speakerEncoderModel string // --speaker-encoder-model PATH

	// Resolved speaker embedding, populated during runSynthesize.
	resolvedSpeakerEmbedding []float32
)

// jsonlInput represents a single line of JSONL input from stdin or batch file.
// It is the library's JSONLInput, so the CLI decodes prosody_features (object,
// [a1, a2, a3] or null elements, validated against phoneme_ids) the same way
// as piperplus.ReadJSONL.
type jsonlInput = piperplus.JSONLInput

// parseJSONLInput decodes one JSONL line. A malformed prosody_features field
// is reported with its contract code ("piper-plus: prosody_features: <code>").
func parseJSONLInput(line string) (*jsonlInput, error) {
	var input jsonlInput
	if err := json.Unmarshal([]byte(line), &input); err != nil {
		var perr *piperplus.ProsodyFeaturesError
		var iderr *piperplus.JSONLIDError
		if errors.As(err, &perr) || errors.As(err, &iderr) {
			return nil, err
		}
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	return &input, nil
}

var rootCmd = &cobra.Command{
	Use:          "piper-plus",
	Short:        "Neural text-to-speech synthesis",
	SilenceUsage: true,
	// main prints the error itself, as one "piper-plus: " line
	// (formatCLIError).
	SilenceErrors: true,
	RunE:          runSynthesize,
}

func init() {
	// Persistent flags shared across subcommands (synthesize + serve).
	pf := rootCmd.PersistentFlags()
	pf.StringVarP(&modelPath, "model", "m", "", "ONNX model file, catalog name (e.g. tsukuyomi; downloaded when not cached) or cached model name (or $PIPER_PLUS_DEFAULT_MODEL)")
	pf.StringVarP(&configPath, "config", "c", "", "path to config.json (auto-detected if omitted)")
	pf.StringVar(&device, "device", "cpu", "inference device (cpu, cuda, coreml, directml)")
	pf.BoolVar(&debug, "debug", false, "enable debug logging")
	pf.BoolVarP(&quiet, "quiet", "q", false, "disable all logging")
	pf.StringArrayVar(&customDictPaths, "custom-dict", nil, "custom dictionary JSON file paths (repeatable)")
	pf.StringVar(&modelDir, "model-dir", "", "model cache directory override")
	pf.BoolVar(&noWarmup, "no-warmup", false, "skip ORT warmup (dummy inference at startup); PIPER_PLUS_DISABLE_WARMUP=1 does the same")

	// Local flags for synthesis mode only.
	f := rootCmd.Flags()
	f.StringVarP(&textInput, "text", "t", "", "text to synthesize (single utterance mode)")
	f.StringVar(&language, "language", "", "language code (e.g. ja, en, zh, ko)")
	f.Int64VarP(&speakerID, "speaker", "s", 0, "speaker ID for multi-speaker models")
	f.StringVarP(&outputFile, "output-file", "f", "", "output WAV path (- for stdout)")
	f.StringVarP(&outputDir, "output-dir", "d", ".", "output directory for generated files")
	f.Float32Var(&noiseScale, "noise-scale", 0.4, "generation noise scale")
	f.Float32Var(&lengthScale, "length-scale", 1.0, "speech rate (length scale)")
	f.Float32Var(&noiseW, "noise-w", 0.5, "duration predictor noise scale")
	f.Float64Var(&sentenceSilence, "sentence-silence", 0.2, "silence between sentences in seconds")
	f.BoolVar(&streaming, "streaming", false, "synthesize sentence by sentence and write each sentence to stdout as raw PCM int16 as soon as it is synthesized (no WAV header); not with --output-file, --output-dir or --output-timing")
	f.StringVar(&batchFile, "batch", "", "batch file with one text line per utterance")
	f.StringVar(&timingOutput, "output-timing", "", "write phoneme timing to file")
	f.StringVar(&timingFormat, "timing-format", "json", "timing output format (json, tsv, or srt)")
	f.BoolVar(&showVersion, "version", false, "print version and exit")
	f.BoolVar(&outputRaw, "output-raw", false, "output raw PCM audio to stdout (no WAV header)")
	f.BoolVar(&jsonInput, "json-input", false, "read stdin as JSON lines")
	f.BoolVar(&listModels, "list-models", false, "list downloaded models in cache directory")
	f.StringVar(&downloadModel, "download-model", "", "download a catalog model by name (e.g. tsukuyomi) or a model file by URL into the cache directory")
	f.StringArrayVar(&phonemeSilence, "phoneme-silence", nil, "per-phoneme silence (format: phoneme:seconds, repeatable)")

	// Voice cloning flags
	f.StringVar(&referenceAudio, "reference-audio", "", "reference audio file for voice cloning (WAV)")
	f.StringVar(&speakerEmbedding, "speaker-embedding", "", "pre-computed speaker embedding file (.npy, or raw float32 little-endian)")
	f.StringVar(&speakerEncoderModel, "speaker-encoder-model", "", "speaker encoder ONNX model path")

	rootCmd.AddCommand(serveCmd)
}

// appendWarmupOption adds piperplus.WithNoWarmup when --no-warmup is set.
func appendWarmupOption(opts []piperplus.LoadOption, noWarmup bool) []piperplus.LoadOption {
	if noWarmup {
		opts = append(opts, piperplus.WithNoWarmup())
	}
	return opts
}

func main() {
	if err := rootCmd.Execute(); err != nil {
		_, _ = fmt.Fprintln(os.Stderr, formatCLIError(err))
		os.Exit(1)
	}
}

// formatCLIError renders err as the one stderr line of a failed run
// (docs/spec/onnx-io-signature.toml [runtime_feed.cli]): it starts with
// "piper-plus: ", has no stack trace and no line breaks. When the chain
// holds a contract error ("piper-plus: <field>: <code> ..."), the line
// starts with it and the CLI's context ("synthesis failed on line 2")
// follows in brackets.
func formatCLIError(err error) string {
	const prefix = "piper-plus: "
	msg := err.Error()
	var contract error
	for e := err; e != nil; e = errors.Unwrap(e) {
		if strings.HasPrefix(e.Error(), prefix) {
			contract = e
		}
	}
	var line string
	switch {
	case contract != nil:
		line = contract.Error()
		if ctx := strings.TrimSuffix(strings.TrimSuffix(msg, contract.Error()), ": "); ctx != "" && ctx != msg {
			line += " [" + ctx + "]"
		}
	case strings.HasPrefix(msg, prefix):
		line = msg
	default:
		line = prefix + strings.TrimPrefix(msg, "piperplus: ")
	}
	return strings.Join(strings.Fields(line), " ")
}

// modelNoticeMu and modelNoticeShown keep the model usage notice to one print
// per process (docs/reference/model-resolution.md section 9). Tests reset
// modelNoticeShown.
var (
	modelNoticeMu    sync.Mutex
	modelNoticeShown bool
)

// printModelNotice writes the usage notice of the first input that has one
// (model name, path, or URL) to w, followed by the footer. It prints at most
// once per process, and not at all when PIPER_PLUS_DISABLE_MODEL_NOTICE is
// set. --quiet does not hide it.
func printModelNotice(w io.Writer, inputs ...string) {
	if piperplus.ModelNoticeDisabled() {
		return
	}
	var lines []string
	for _, in := range inputs {
		if lines = piperplus.ModelNotice(in); lines != nil {
			break
		}
	}
	if lines == nil {
		return
	}
	modelNoticeMu.Lock()
	defer modelNoticeMu.Unlock()
	if modelNoticeShown {
		return
	}
	modelNoticeShown = true
	for _, line := range lines {
		_, _ = fmt.Fprintln(w, line)
	}
	_, _ = fmt.Fprintln(w, piperplus.ModelNoticeFooter)
}

// stdinHasData reports whether stdin is connected to a pipe or file (i.e. not a
// terminal). This is used to detect whether JSONL is being piped in; an
// explicit --text or --batch takes precedence (see resolveStdinMode).
func stdinHasData() bool {
	fi, err := os.Stdin.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice == 0
}

// resolveStdinMode decides whether stdin JSONL is the input and rejects
// conflicting explicit modes. --text, --batch and --json-input are explicit;
// a piped stdin is only a fallback used when none of --text / --batch is
// given, so callers that always attach a pipe (docker -i,
// subprocess(stdin=PIPE), Node spawnSync) can still use --text or --batch.
// The Rust and C# CLIs behave the same (issue #1032).
func resolveStdinMode(hasText, hasBatch, jsonInputFlag, stdinPiped bool) (bool, error) {
	explicit := 0
	for _, on := range []bool{hasText, hasBatch, jsonInputFlag} {
		if on {
			explicit++
		}
	}
	if explicit > 1 {
		return false, fmt.Errorf("input modes are mutually exclusive: specify only one of --text, --batch, or --json-input")
	}
	return jsonInputFlag || (!hasText && !hasBatch && stdinPiped), nil
}

func runSynthesize(cmd *cobra.Command, args []string) error {
	if len(phonemeSilence) > 0 && timingOutput != "" {
		return fmt.Errorf("--phoneme-silence cannot be combined with --output-timing: segmented synthesis has no aligned timing output")
	}
	// --noise-scale / --length-scale / --noise-w are checked when the flags
	// are read, before a model is resolved or downloaded
	// (docs/spec/inference-input-contract.toml [scales]).
	if err := validateScaleFlags(); err != nil {
		return err
	}
	if err := checkStreamingFlags(streaming, cmd.Flags().Changed); err != nil {
		return err
	}

	// --version: print version and exit immediately.
	if showVersion {
		_, err := fmt.Fprintln(cmd.OutOrStdout(), versionLine())
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// Configure logging.
	level := slog.LevelInfo
	if debug {
		level = slog.LevelDebug
	}
	if quiet {
		level = slog.LevelError + 1 // suppress all output
	}
	logger := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level}))
	// Library code that logs through the default logger (the G2P's
	// "unknown phoneme token" warning) follows the same level, so --quiet
	// silences it too.
	slog.SetDefault(logger)

	// --list-models: list downloaded models and exit.
	if listModels {
		mgr := piperplus.NewModelManager(modelDir, logger)
		models, err := mgr.ListModels()
		if err != nil {
			return fmt.Errorf("failed to list models: %w", err)
		}
		if len(models) == 0 {
			fmt.Fprintf(os.Stderr, "no models found in %s\n", mgr.CacheDir())
			return nil
		}
		for _, m := range models {
			fmt.Printf("%-40s %6.1f MB  %s\n", m.Name, m.SizeMB, m.Path)
		}
		return nil
	}

	// --download-model: download a catalog model by name, or a model by URL, and exit.
	if downloadModel != "" {
		printModelNotice(cmd.ErrOrStderr(), downloadModel)
		mgr := piperplus.NewModelManager(modelDir, logger)
		path, err := downloadModelArg(ctx, mgr, downloadModel)
		if err != nil {
			return fmt.Errorf("download failed: %w", err)
		}
		fmt.Println(path)
		return nil
	}

	// Resolve model path: flag > env.
	if modelPath == "" {
		modelPath = os.Getenv("PIPER_PLUS_DEFAULT_MODEL")
	}
	if modelPath == "" {
		return fmt.Errorf("model path required: specify --model /path/to/model.onnx or set $PIPER_PLUS_DEFAULT_MODEL")
	}

	// Resolve a catalog name (downloading it when not cached) or a cached name.
	modelInput := modelPath
	resolved, err := resolveModelArg(ctx, piperplus.NewModelManager(modelDir, logger), modelPath)
	if err != nil {
		return err
	}
	modelPath = resolved
	printModelNotice(cmd.ErrOrStderr(), modelInput, modelPath)

	// Parse --phoneme-silence flags ("phoneme:seconds" format).
	var phonemeSilenceMap map[string]float64
	if len(phonemeSilence) > 0 {
		var err error
		phonemeSilenceMap, err = parsePhonemeSilenceArgs(phonemeSilence)
		if err != nil {
			return err
		}
	}

	// Validate mutually exclusive input modes (fix #3).
	hasText := textInput != ""
	hasBatch := batchFile != ""
	hasStdin, err := resolveStdinMode(hasText, hasBatch, jsonInput, stdinHasData())
	if err != nil {
		return err
	}

	// Validate voice-cloning flags. --reference-audio and --speaker-embedding
	// are mutually exclusive (matches Rust CLI behavior). When either is
	// specified, an explicit --speaker is also rejected: a flag rule, as in
	// the Rust and C# CLIs. The library and a JSONL line accept a speaker id
	// with an embedding (sid gets the id, the embedding goes beside it;
	// docs/spec/onnx-io-signature.toml [runtime_feed]).
	if referenceAudio != "" && speakerEmbedding != "" {
		return fmt.Errorf("--reference-audio and --speaker-embedding are mutually exclusive")
	}
	if (referenceAudio != "" || speakerEmbedding != "") && cmd.Flags().Changed("speaker") {
		return fmt.Errorf("--speaker and --reference-audio/--speaker-embedding are mutually exclusive (speaker_id and speaker_embedding cannot both be specified)")
	}

	// Initialize ONNX Runtime.
	if err := piperplus.Init(""); err != nil {
		return fmt.Errorf("failed to initialize ONNX Runtime: %w", err)
	}
	defer piperplus.Shutdown() //nolint:errcheck

	// Load voice.
	var loadOpts []piperplus.LoadOption
	if configPath != "" {
		loadOpts = append(loadOpts, piperplus.WithConfig(configPath))
	}
	loadOpts = append(loadOpts, piperplus.WithDevice(device))
	loadOpts = append(loadOpts, piperplus.WithLogger(logger))
	if len(customDictPaths) > 0 {
		loadOpts = append(loadOpts, piperplus.WithCustomDict(customDictPaths...))
	}
	if phonemeSilenceMap != nil {
		loadOpts = append(loadOpts, piperplus.WithPhonemeSilenceLoad(phonemeSilenceMap))
	}
	loadOpts = appendWarmupOption(loadOpts, noWarmup)
	if timingOutput != "" {
		// Unusable durations are reported by writeTimingFile, one
		// "piper-plus: durations:" line per timing file not written; the
		// engine's per-synthesis wrong-dtype warning would repeat it.
		loadOpts = append(loadOpts, piperplus.WithoutDurationsWarning())
	}

	// Read the --speaker-embedding file before the model: a missing or
	// unreadable file is "piper-plus: speaker_embedding: file-not-found" /
	// "...: unreadable".
	var embeddingFile []float32
	if speakerEmbedding != "" {
		emb, err := piperplus.LoadSpeakerEmbeddingFile(speakerEmbedding)
		if err != nil {
			return fmt.Errorf("failed to load speaker embedding: %w", err)
		}
		logger.Info("loaded speaker embedding", "path", speakerEmbedding, "dims", len(emb))
		embeddingFile = emb
	}

	voice, err := piperplus.LoadVoice(ctx, modelPath, loadOpts...)
	if err != nil {
		return fmt.Errorf("failed to load voice: %w", err)
	}
	defer voice.Close() //nolint:errcheck

	// Load speaker embedding from flags (--speaker-embedding takes priority over
	// --reference-audio + --speaker-encoder-model).
	if speakerEmbedding != "" {
		emb := embeddingFile
		resolvedSpeakerEmbedding = fitSpeakerEmbeddingForModel(emb, voice.IsZeroShot(), voice.SpeakerEmbeddingDim(), logger)
	} else if referenceAudio != "" {
		encoderPath := speakerEncoderModel
		if encoderPath == "" {
			return fmt.Errorf("--reference-audio requires --speaker-encoder-model")
		}
		enc, err := piperplus.NewSpeakerEncoder(encoderPath)
		if err != nil {
			return fmt.Errorf("failed to load speaker encoder: %w", err)
		}
		defer enc.Close()
		emb, err := enc.EncodeFile(referenceAudio)
		if err != nil {
			return fmt.Errorf("failed to encode reference audio: %w", err)
		}
		resolvedSpeakerEmbedding = emb
		logger.Info("extracted speaker embedding", "audio", referenceAudio, "dims", len(emb))
	}

	// Dispatch to the appropriate input mode.
	switch {
	case hasText:
		return runTextMode(ctx, voice, logger)
	case hasBatch:
		return runBatchMode(ctx, voice, logger)
	case hasStdin:
		return runJSONLMode(ctx, voice, logger)
	default:
		return fmt.Errorf("no input provided: use --text, --batch, or pipe JSONL to stdin")
	}
}

func parsePhonemeSilenceArgs(values []string) (map[string]float64, error) {
	parsed := make(map[string]float64, len(values))
	for _, value := range values {
		phoneme, secondsText := "", ""
		if strings.ContainsAny(value, " \t") {
			parts := strings.Fields(value)
			if len(parts) < 2 {
				return nil, fmt.Errorf("invalid --phoneme-silence format %q (expected phoneme:seconds or legacy phoneme seconds)", value)
			}
			phoneme, secondsText = parts[0], parts[1]
		} else {
			parts := strings.SplitN(value, ":", 2)
			if len(parts) != 2 {
				return nil, fmt.Errorf("invalid --phoneme-silence format %q (expected phoneme:seconds or legacy phoneme seconds)", value)
			}
			phoneme, secondsText = parts[0], parts[1]
		}
		if phoneme == "" || secondsText == "" {
			return nil, fmt.Errorf("invalid --phoneme-silence format %q (empty phoneme or duration)", value)
		}
		seconds, err := strconv.ParseFloat(secondsText, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid silence duration in %q: %w", value, err)
		}
		parsed[phoneme] = seconds
	}
	return parsed, nil
}

// validateScaleFlags rejects out-of-range --noise-scale / --length-scale /
// --noise-w values with the library's "piper-plus: scales: <code>" error.
func validateScaleFlags() error {
	o := piperplus.SynthesisOptions{NoiseScale: noiseScale, LengthScale: lengthScale, NoiseW: noiseW}
	return o.Validate()
}

// buildSynthOpts constructs functional SynthesisOption values from CLI flags.
func buildSynthOpts() []piperplus.SynthesisOption {
	var opts []piperplus.SynthesisOption
	if language != "" {
		opts = append(opts, piperplus.WithLanguage(language))
	}
	opts = append(opts, piperplus.WithSpeakerID(speakerID))
	opts = append(opts, piperplus.WithNoiseScale(noiseScale))
	opts = append(opts, piperplus.WithLengthScale(lengthScale))
	opts = append(opts, piperplus.WithNoiseW(noiseW))
	opts = append(opts, piperplus.WithSentenceSilence(sentenceSilence))
	if len(resolvedSpeakerEmbedding) > 0 {
		opts = append(opts, piperplus.WithSpeakerEmbedding(resolvedSpeakerEmbedding))
	}
	return opts
}

// synthesizeText runs text-level synthesis using Voice.Synthesize with CLI options.
func synthesizeText(ctx context.Context, voice *piperplus.Voice, text string) (*piperplus.SynthesisResult, error) {
	opts := buildSynthOpts()
	return voice.Synthesize(ctx, text, opts...)
}

// synthesizeJSONL dispatches a JSONL entry: if it has phoneme_ids, use
// SynthesizeFromIDs; if it has text, use Synthesize; otherwise error.
func synthesizeJSONL(ctx context.Context, voice *piperplus.Voice, input *jsonlInput) (*piperplus.SynthesisResult, error) {
	if len(input.PhonemeIDs) > 0 {
		req := buildRequest(input)
		return voice.SynthesizeFromIDs(ctx, req)
	}
	if input.Text != "" {
		opts := buildSynthOptsFromJSONL(input)
		return voice.Synthesize(ctx, input.Text, opts...)
	}
	return nil, fmt.Errorf("JSONL entry must contain \"phoneme_ids\" or \"text\"")
}

// buildSynthOptsFromJSONL builds SynthesisOption values by merging JSONL fields
// over CLI flag defaults.
func buildSynthOptsFromJSONL(input *jsonlInput) []piperplus.SynthesisOption {
	opts := buildSynthOpts()
	if input.Language != "" {
		opts = append(opts, piperplus.WithLanguage(input.Language))
	}
	if input.SpeakerID != nil {
		opts = append(opts, piperplus.WithSpeakerID(*input.SpeakerID))
	}
	if len(input.SpeakerEmbedding) > 0 {
		opts = append(opts, piperplus.WithSpeakerEmbedding(input.SpeakerEmbedding))
	}
	return opts
}

// runTextMode synthesizes a single --text utterance (fix #1).
func runTextMode(ctx context.Context, voice *piperplus.Voice, logger *slog.Logger) error {
	if streaming {
		if err := streamText(ctx, voice, os.Stdout, textInput, buildSynthOpts()...); err != nil {
			return fmt.Errorf("synthesis failed: %w", err)
		}
		logger.Info("streamed")
		return nil
	}

	result, err := synthesizeText(ctx, voice, textInput)
	if err != nil {
		return fmt.Errorf("synthesis failed: %w", err)
	}

	logger.Info(
		"synthesized",
		"duration", result.Duration,
		"infer_time", result.InferTime,
		"rtf", fmt.Sprintf("%.3f", result.RTF()),
	)

	if err := writeResult(ctx, result, outputFile, outputDir, "output.wav", textTrailingSilence(textInput)); err != nil {
		return err
	}

	return writeTiming(result, voice, logger)
}

// runBatchMode reads a batch file line by line and synthesizes each (fix #2).
// Each line is treated as either plain text or JSONL (if it starts with '{').
func runBatchMode(ctx context.Context, voice *piperplus.Voice, logger *slog.Logger) error {
	f, err := os.Open(batchFile)
	if err != nil {
		return fmt.Errorf("failed to open batch file: %w", err)
	}
	defer func() { _ = f.Close() }()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	lineNum := 0
	for scanner.Scan() {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		if streaming {
			if err := streamLine(ctx, voice, os.Stdout, line); err != nil {
				return fmt.Errorf("synthesis failed on line %d: %w", lineNum, err)
			}
			logger.Info("streamed", "line", lineNum)
			continue
		}

		result, err := synthesizeLine(ctx, voice, line)
		if err != nil {
			return fmt.Errorf("synthesis failed on line %d: %w", lineNum, err)
		}

		filename := fmt.Sprintf("line_%03d.wav", lineNum)
		if err := writeResult(ctx, result, "", outputDir, filename, lineTrailingSilence(line)); err != nil {
			return err
		}

		logger.Info(
			"synthesized",
			"line", lineNum,
			"duration", result.Duration,
			"rtf", fmt.Sprintf("%.3f", result.RTF()),
		)
		if err := writeTimingFile(result, voice, logger, timingPathForLine(timingOutput, lineNum)); err != nil {
			return err
		}
	}
	return scanner.Err()
}

// runJSONLMode reads JSONL from stdin and synthesizes each entry.
func runJSONLMode(ctx context.Context, voice *piperplus.Voice, logger *slog.Logger) error {
	scanner := bufio.NewScanner(os.Stdin)
	// Allow up to 1 MB per line.
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)

	lineNum := 0
	for scanner.Scan() {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		input, err := parseJSONLInput(line)
		if err != nil {
			return fmt.Errorf("line %d: %w", lineNum, err)
		}

		if streaming {
			if err := streamJSONL(ctx, voice, os.Stdout, input); err != nil {
				return fmt.Errorf("synthesis failed on line %d: %w", lineNum, err)
			}
			logger.Info("streamed", "line", lineNum)
			continue
		}

		result, err := synthesizeJSONL(ctx, voice, input)
		if err != nil {
			return fmt.Errorf("synthesis failed on line %d: %w", lineNum, err)
		}

		filename := fmt.Sprintf("line_%03d.wav", lineNum)
		if err := writeResult(ctx, result, "", outputDir, filename, jsonlTrailingSilence(input)); err != nil {
			return err
		}

		logger.Info(
			"synthesized",
			"line", lineNum,
			"duration", result.Duration,
			"rtf", fmt.Sprintf("%.3f", result.RTF()),
		)
		if err := writeTimingFile(result, voice, logger, timingPathForLine(timingOutput, lineNum)); err != nil {
			return err
		}
	}
	return scanner.Err()
}

// synthesizeLine dispatches a single line from batch mode: if the line looks
// like JSON (starts with '{'), parse as JSONL; otherwise treat as plain text.
func synthesizeLine(ctx context.Context, voice *piperplus.Voice, line string) (*piperplus.SynthesisResult, error) {
	if strings.HasPrefix(line, "{") {
		input, err := parseJSONLInput(line)
		if err != nil {
			return nil, err
		}
		return synthesizeJSONL(ctx, voice, input)
	}
	return synthesizeText(ctx, voice, line)
}

// buildRequest constructs a SynthesisRequest from CLI flags and optional JSONL input.
// Used only for the phoneme-ID path (SynthesizeFromIDs).
func buildRequest(input *jsonlInput) *piperplus.SynthesisRequest {
	req := &piperplus.SynthesisRequest{
		SpeakerID:        speakerID,
		NoiseScale:       noiseScale,
		LengthScale:      lengthScale,
		NoiseW:           noiseW,
		SpeakerEmbedding: resolvedSpeakerEmbedding,
	}

	if input != nil {
		// Use phoneme IDs from JSONL if provided.
		if len(input.PhonemeIDs) > 0 {
			req.PhonemeIDs = input.PhonemeIDs
		}
		// Override speaker ID from JSONL.
		if input.SpeakerID != nil {
			req.SpeakerID = *input.SpeakerID
		}
		// Override language ID from JSONL.
		if input.LanguageID != nil {
			req.LanguageID = *input.LanguageID
		}
		// Set prosody features from JSONL.
		if input.ProsodyFeatures != nil {
			req.ProsodyFeatures = input.ProsodyFeatures
		}
		// JSONL-level embedding overrides CLI flag embedding.
		if len(input.SpeakerEmbedding) > 0 {
			req.SpeakerEmbedding = input.SpeakerEmbedding
		}
	}

	return req
}

// withSentenceSilence returns a copy of result that ends with seconds of
// silence. The Rust, C# and C++ CLIs end every utterance with
// --sentence-silence (default 0.2 s); Voice.Synthesize does not add it, as
// the Rust library's synthesize_with_params does not. result is not changed.
func withSentenceSilence(result *piperplus.SynthesisResult, seconds float64) *piperplus.SynthesisResult {
	n := int(seconds * float64(result.SampleRate))
	if n <= 0 {
		return result
	}
	padded := *result
	padded.Audio = make([]int16, len(result.Audio)+n)
	copy(padded.Audio, result.Audio)
	padded.Duration = time.Duration(int64(len(padded.Audio)) * int64(time.Second) / int64(result.SampleRate))
	return &padded
}

// textTrailingSilence is the silence the CLI adds after synthesizing text:
// --sentence-silence for plain text, none for SSML, whose sentence silence
// Voice.Synthesize already adds (docs/spec/ssml-contract.toml [synthesis],
// sentence_silence_added_by = "library"; #1080). The check is the one
// Voice.Synthesize makes: control characters removed, then ssml.IsSSML.
func textTrailingSilence(text string) float64 {
	if ssml.IsSSML(phonemize.StripControlChars(text)) {
		return 0
	}
	return sentenceSilence
}

// jsonlTrailingSilence is textTrailingSilence for a JSONL entry; phoneme
// IDs are synthesized as they are and get --sentence-silence.
func jsonlTrailingSilence(input *jsonlInput) float64 {
	if len(input.PhonemeIDs) > 0 {
		return sentenceSilence
	}
	return textTrailingSilence(input.Text)
}

// lineTrailingSilence is textTrailingSilence for a batch line, which is
// JSONL when it starts with '{' (as in synthesizeLine).
func lineTrailingSilence(line string) float64 {
	if strings.HasPrefix(line, "{") {
		if input, err := parseJSONLInput(line); err == nil {
			return jsonlTrailingSilence(input)
		}
		return sentenceSilence
	}
	return textTrailingSilence(line)
}

// writeResult writes a SynthesisResult, followed by silenceSeconds of
// silence (--sentence-silence, or 0 after SSML), to the appropriate output
// target. --streaming does not reach it (streamText / streamJSONL write to
// stdout themselves); the streaming check is kept so raw PCM never goes to a
// file under it.
func writeResult(_ context.Context, result *piperplus.SynthesisResult, outFile, outDir, defaultName string, silenceSeconds float64) error {
	result = withSentenceSilence(result, silenceSeconds)
	if streaming || outputRaw {
		_, err := io.Copy(os.Stdout, result.RawPCMReader())
		return err
	}

	if outFile == "-" {
		return result.WriteWAV(os.Stdout)
	}

	path := outFile
	if path == "" {
		path = filepath.Join(outDir, defaultName)
	}

	// Ensure output directory exists.
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("failed to create output directory %s: %w", dir, err)
	}

	return writeFileAtomic(path, result.WriteWAV)
}

// writeFileAtomic writes path through a temporary file in the same
// directory that is renamed over path once write succeeded. A failed write
// leaves no file behind and does not touch an existing path
// (docs/spec/onnx-io-signature.toml [runtime_feed.cli]
// leave_output_on_failure = false).
func writeFileAtomic(path string, write func(io.Writer) error) (err error) {
	if st, statErr := os.Stat(path); statErr == nil && !st.Mode().IsRegular() {
		// A device or pipe (/dev/stdout, a FIFO) cannot be replaced by a
		// rename: write to it directly.
		f, openErr := os.OpenFile(path, os.O_WRONLY, 0)
		if openErr != nil {
			return fmt.Errorf("failed to open output %s: %w", path, openErr)
		}
		defer func() { _ = f.Close() }()
		if err = write(f); err != nil {
			return fmt.Errorf("failed to write WAV to %s: %w", path, err)
		}
		return nil
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return fmt.Errorf("failed to create output file %s: %w", path, err)
	}
	defer func() {
		if err != nil {
			_ = tmp.Close()
			_ = os.Remove(tmp.Name())
		}
	}()
	if err = write(tmp); err != nil {
		return fmt.Errorf("failed to write WAV to %s: %w", path, err)
	}
	if err = tmp.Chmod(0o644); err != nil {
		return fmt.Errorf("failed to write WAV to %s: %w", path, err)
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("failed to write WAV to %s: %w", path, err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("failed to write WAV to %s: %w", path, err)
	}
	return nil
}

// writeTiming writes phoneme timing data if --output-timing is set and durations are available.
func writeTiming(result *piperplus.SynthesisResult, voice *piperplus.Voice, logger *slog.Logger) error {
	return writeTimingFile(result, voice, logger, timingOutput)
}

func timingPathForLine(path string, line int) string {
	if path == "" || path == "-" {
		return path
	}
	ext := filepath.Ext(path)
	return strings.TrimSuffix(path, ext) + fmt.Sprintf("_%03d", line) + ext
}

func writeTimingFile(result *piperplus.SynthesisResult, voice *piperplus.Voice, logger *slog.Logger, path string) error {
	if path == "" {
		return nil
	}
	if result.Durations == nil {
		// The audio is written; the timing is not. One warning line, exit 0
		// (wrong-dtype / missing durations output, or a segmented SSML
		// synthesis without aligned durations).
		reason := voice.DurationsUnavailable()
		if reason == nil {
			reason = &piperplus.DurationsError{
				Code:   piperplus.DurationsErrUnavailable,
				Detail: "this synthesis has no aligned durations",
			}
		}
		_, _ = fmt.Fprintf(os.Stderr, "%s; no timing written to %s\n", reason, path)
		return nil
	}

	// Resolve phoneme names from the model's phoneme_id_map (issue #656).
	// Previously this emitted `p0`, `p1`, ... positional placeholders, so the
	// timing output could not identify phonemes and was unusable for lip-sync.
	//
	// result.PhonemeIDs is the sequence actually fed to the model, so it lines
	// up with Durations index-for-index. Re-phonemizing the input text would
	// not: Strategy A padding inserts pad tokens at the front.
	tokens, resolved := piperplus.ResolveTimingTokens(
		result.PhonemeIDs,
		len(result.Durations),
		voice.Config().PhonemeIDMap,
		nil,
	)
	if !resolved {
		logger.Warn("phoneme id count differs from durations; using positional labels",
			"ids", len(result.PhonemeIDs), "durations", len(result.Durations))
	}

	hopLength := piperplus.DefaultHopLength
	timing, err := piperplus.DurationsToTiming(result.Durations, tokens, result.SampleRate, hopLength)
	if err != nil {
		return fmt.Errorf("failed to compute timing: %w", err)
	}

	// Drop PAD / BOS / EOS entries (contract [calculation.special_ids]).
	// Applied after the walk, so the surviving entries keep their positions.
	piperplus.DropSpecialIDEntries(timing, result.PhonemeIDs)

	// total is the length of the stream the caller receives, not the cursor
	// sum -- the cursor also counts padding and EOS regions that were trimmed
	// OUT of the audio, so it overshoots the real WAV (measured 105.3% in the
	// Rust CLI, same arithmetic). C++ moved to this basis in #662 and Python
	// in #660.
	if result.SampleRate > 0 {
		timing.TotalDurationMs = float64(len(result.Audio)) / float64(result.SampleRate) * 1000.0
	}

	var data []byte
	switch strings.ToLower(timingFormat) {
	case "tsv":
		data = []byte(timing.ToTSV())
	case "srt":
		data = []byte(timing.ToSRT())
	case "json", "":
		data, err = timing.ToJSON()
		if err != nil {
			return fmt.Errorf("failed to marshal timing JSON: %w", err)
		}
		data = append(data, '\n')
	default:
		return fmt.Errorf("unknown timing format: %q (expected json, tsv, or srt)", timingFormat)
	}

	if path == "-" {
		_, err = os.Stdout.Write(data)
		return err
	}

	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("failed to write timing to %s: %w", path, err)
	}

	logger.Info("timing written", "path", path, "format", timingFormat)
	return nil
}

// fitSpeakerEmbeddingForModel returns a --speaker-embedding file's values as
// the model takes them. A zero-shot model (speaker_embedding input, no
// speaker_embedding_mask) takes dim values (Voice.SpeakerEmbeddingDim: the
// width resolved when the voice was loaded, the graph's, else the config's
// speaker_embedding_dim), so a shorter embedding is padded with
// zeros and a longer one truncated, with a warning, as the Rust / C# / C++
// CLIs do (Issue #1422). Any other model gets emb unchanged; a size it does
// not take is refused before inference with
// "piper-plus: speaker_embedding: wrong-dim".
func fitSpeakerEmbeddingForModel(emb []float32, zeroShot bool, dim int, logger *slog.Logger) []float32 {
	if !zeroShot || dim <= 0 || len(emb) == dim {
		return emb
	}
	logger.Warn(fmt.Sprintf("Speaker embedding has %d values, expected %d; padding/truncating", len(emb), dim))
	return piperplus.FitSpeakerEmbedding(emb, dim)
}
