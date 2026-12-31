package main

import (
	"bufio"
	"context"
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
	modelPath  string
	configPath string
	textInput  string
	language   string
	speakerID  int64
	outputFile string
	outputDir  string
	// The scale flags have no default: an unset flag falls back to
	// config.json's "inference" section, then to the fallback scales
	// (piperplus.ResolveSynthesisOptions, #1071).
	noiseScale      optionalFloat32
	lengthScale     optionalFloat32
	noiseW          optionalFloat32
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

// parseJSONLInput decodes one JSONL line with piperplus.ParseJSONLLine: a
// line that is not a UTF-8 JSON object, a malformed phoneme_ids /
// speaker_embedding / speaker_id / language_id / prosody_features field and
// a line with neither phoneme_ids nor text are reported with their contract
// line ("piper-plus: <field>: <code> (...)"; docs/spec/
// inference-input-contract.toml [jsonl], [phoneme_ids.jsonl]).
func parseJSONLInput(line string) (*jsonlInput, error) {
	return piperplus.ParseJSONLLine([]byte(line))
}

// withoutContextIfContract returns err as it is when it carries a contract
// line ("piper-plus: <field>: <code> ..."), so the CLI prints that line
// alone, and wraps it in context otherwise.
func withoutContextIfContract(context string, err error) error {
	for e := err; e != nil; e = errors.Unwrap(e) {
		if strings.HasPrefix(e.Error(), "piper-plus: ") {
			return err
		}
	}
	return fmt.Errorf("%s: %w", context, err)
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
	f.StringVar(&language, "language", "", "language code (e.g. ja, en, zh, ko, pt, pt-PT); must be in the model's language_id_map when it has one")
	f.Int64VarP(&speakerID, "speaker", "s", 0, "speaker ID for multi-speaker models")
	f.StringVarP(&outputFile, "output-file", "f", "", "output WAV path (- for stdout)")
	f.StringVarP(&outputDir, "output-dir", "d", ".", "output directory for generated files")
	f.Var(&noiseScale, "noise-scale", "generation noise scale (unset: config inference.noise_scale, else 0.4)")
	f.Var(&lengthScale, "length-scale", "speech rate (length scale) (unset: config inference.length_scale, else 1.0)")
	f.Var(&noiseW, "noise-w", "duration predictor noise scale (unset: config inference.noise_w, else 0.5)")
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
	ignoreSIGPIPE()
	if err := rootCmd.Execute(); err != nil {
		if errors.Is(err, errBrokenPipe) {
			// The reader of stdout went away: stop, no message, exit 0
			// (docs/spec/output-file-contract.toml [std_device]).
			os.Exit(0)
		}
		_, _ = fmt.Fprintln(os.Stderr, cliErrorLine(err))
		os.Exit(1)
	}
}

// cliErrorLine is the one stderr line of a failed run. An output that could
// not be written and a synthesis that failed inside ONNX Runtime print the
// line of docs/spec/output-file-contract.toml [error_line] as it is
// ("piper-plus: <subsystem>: <code> (<path>)"), with no context after it;
// every other error goes through formatCLIError.
func cliErrorLine(err error) string {
	var oe *outputError
	if errors.As(err, &oe) {
		return oe.Error()
	}
	if line, ok := inferenceRunFailedLine(err); ok {
		return line
	}
	return formatCLIError(err)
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

// newCLILogger is the logger of the CLI and of the Voice it loads, writing to
// w (the command's stderr). --debug adds debug messages. --quiet drops every
// message, warnings included (the warning for --language on a model without a
// language_id_map among them); errors still stop the command and cobra still
// prints them, since they are returned, not logged.
func newCLILogger(w io.Writer) *slog.Logger {
	level := slog.LevelInfo
	if debug {
		level = slog.LevelDebug
	}
	if quiet {
		level = slog.LevelError + 1 // suppress all output
	}
	return slog.New(slog.NewTextHandler(w, &slog.HandlerOptions{Level: level}))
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
	// A negative --speaker is refused before a model is resolved or loaded
	// ("piper-plus: speaker_id: out-of-range"; docs/spec/
	// cli-flag-contract.toml [speaker_resolution] negative). The upper
	// bound needs the config: Voice checks it before inference.
	if err := checkSpeakerFlag(speakerID); err != nil {
		return err
	}

	// --version: print version and exit immediately.
	if showVersion {
		_, err := fmt.Fprintln(cmd.OutOrStdout(), versionLine())
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	// diag is where the log, the model usage notice and the durations line
	// go. When the audio or the timing goes to stderr nothing else is
	// written there (docs/spec/output-file-contract.toml [std_device]
	// nothing_else_on_that_stream); the error line of a failed run is still
	// printed, as no WAV is written then.
	diag := cmd.ErrOrStderr()
	if stderrCarriesOutput(outputFile, timingOutput) {
		diag = io.Discard
	}
	logger := newCLILogger(diag)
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
		printModelNotice(diag, downloadModel)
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
	printModelNotice(diag, modelInput, modelPath)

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
	// are mutually exclusive (matches Rust CLI behavior). --speaker may be
	// given with either: sid gets the id when the graph declares it, and the
	// embedding goes beside it (docs/spec/cli-flag-contract.toml
	// [speaker_resolution] speaker_with_embedding = "both-fed").
	if referenceAudio != "" && speakerEmbedding != "" {
		return fmt.Errorf("--reference-audio and --speaker-embedding are mutually exclusive")
	}
	// The voice cloning files are checked before ONNX Runtime and the model
	// are loaded, the reference recording first
	// ("piper-plus: speaker_audio: missing", then
	// "piper-plus: speaker_encoder: missing";
	// docs/spec/inference-input-contract.toml [speaker_audio]).
	if referenceAudio != "" {
		if err := piperplus.CheckSpeakerAudioFile(referenceAudio); err != nil {
			return err
		}
		if speakerEncoderModel != "" {
			if err := piperplus.CheckSpeakerEncoderFile(speakerEncoderModel); err != nil {
				return err
			}
		}
	}

	// Read --speaker-embedding before ONNX Runtime and the model are loaded:
	// a missing file is "piper-plus: speaker_embedding: file-not-found", one
	// that cannot be read or holds no values "...: unreadable" (one line,
	// exit 1). It is fitted to the model's width below.
	var speakerEmbeddingValues []float32
	if speakerEmbedding != "" {
		speakerEmbeddingValues, err = loadSpeakerEmbeddingFlag(speakerEmbedding)
		if err != nil {
			return err
		}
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

	voice, err := piperplus.LoadVoice(ctx, modelPath, loadOpts...)
	if err != nil {
		// A missing / unreadable config, a missing or non-ONNX model:
		// the contract line alone ("piper-plus: config: missing (...)").
		return withoutContextIfContract("failed to load voice", err)
	}
	defer voice.Close() //nolint:errcheck

	// A --language the model does not take stops here, before any output
	// (Issue #1019). A model without a language_id_map takes any code; the
	// library warns once on the first synthesis.
	if err := checkLanguageFlag(voice.Config(), language); err != nil {
		return err
	}

	// Load speaker embedding from flags (--speaker-embedding takes priority over
	// --reference-audio + --speaker-encoder-model).
	if speakerEmbedding != "" {
		emb := speakerEmbeddingValues
		logger.Info("loaded speaker embedding", "path", speakerEmbedding, "dims", len(emb))
		resolvedSpeakerEmbedding = fitSpeakerEmbeddingForModel(emb, voice.IsZeroShot(), voice.SpeakerEmbeddingDim(), logger)
	} else if referenceAudio != "" {
		encoderPath := speakerEncoderModel
		if encoderPath == "" {
			return fmt.Errorf("--reference-audio requires --speaker-encoder-model")
		}
		enc, err := piperplus.NewSpeakerEncoder(encoderPath)
		if err != nil {
			return withoutContextIfContract("failed to load speaker encoder", err)
		}
		defer enc.Close()
		emb, err := enc.EncodeFile(referenceAudio)
		if err != nil {
			return withoutContextIfContract("failed to encode reference audio", err)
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

// optionalFloat32 is a float32 flag that remembers whether it was given.
// Its default is "unset" (empty), so the help shows no fixed value and an
// unset flag leaves the config's value in place. Set("") unsets it.
type optionalFloat32 struct {
	value float32
	set   bool
}

func (o *optionalFloat32) String() string {
	if o == nil || !o.set {
		return ""
	}
	return strconv.FormatFloat(float64(o.value), 'g', -1, 32)
}

func (o *optionalFloat32) Set(s string) error {
	if s == "" {
		*o = optionalFloat32{}
		return nil
	}
	v, err := strconv.ParseFloat(s, 32)
	if err != nil {
		return err
	}
	*o = optionalFloat32{value: float32(v), set: true}
	return nil
}

func (o *optionalFloat32) Type() string { return "float32" }

// scaleSynthOpts returns the options of the scale flags that were given.
func scaleSynthOpts() []piperplus.SynthesisOption {
	var opts []piperplus.SynthesisOption
	if noiseScale.set {
		opts = append(opts, piperplus.WithNoiseScale(noiseScale.value))
	}
	if lengthScale.set {
		opts = append(opts, piperplus.WithLengthScale(lengthScale.value))
	}
	if noiseW.set {
		opts = append(opts, piperplus.WithNoiseW(noiseW.value))
	}
	return opts
}

// checkSpeakerFlag refuses a negative --speaker with the library's
// "piper-plus: speaker_id: out-of-range" error.
func checkSpeakerFlag(id int64) error {
	so := piperplus.ResolveSynthesisOptions(nil, piperplus.WithSpeakerID(id))
	if err := so.Validate(); err != nil {
		return fmt.Errorf("--speaker: %w", err)
	}
	return nil
}

// checkLanguageFlag rejects a --language code that is not in the model's
// language_id_map, naming the code and the codes the model takes
// ("piper-plus: language_id: unknown-language-code (...) [--language]"). The
// Portuguese codes pt-BR / pt-br / pt-PT / pt-pt take the ID of "pt"
// (docs/spec/pt-dialect-contract.toml [language_codes]). On a model without
// a language_id_map, a code no phonemizer reads ("xx") is the same error,
// before any inference (docs/spec/cli-flag-contract.toml
// [language_resolution] no_map_unknown_text_code); any other code goes on
// and the library warns once. An empty code is not an error. The language of
// a JSONL line is checked when the line is synthesized (buildJSONLRequest
// for a phoneme_ids line, the library for a text line).
func checkLanguageFlag(cfg *piperplus.VoiceConfig, code string) error {
	if _, _, err := cfg.ResolveTextLanguageID(code); err != nil {
		return fmt.Errorf("--language: %w", err)
	}
	return nil
}

// validateScaleFlags rejects out-of-range --noise-scale / --length-scale /
// --noise-w values with the library's "piper-plus: scales: <code>" error.
// Only the given flags are checked here; an unset flag takes the config's
// value, which Voice.Synthesize checks once the model is loaded.
func validateScaleFlags() error {
	o := piperplus.ResolveSynthesisOptions(nil, scaleSynthOpts()...)
	return o.Validate()
}

// buildSynthOpts constructs functional SynthesisOption values from CLI flags.
// Scale flags that were not given are left out, so Voice.Synthesize takes
// them from the config (#1071).
func buildSynthOpts() []piperplus.SynthesisOption {
	var opts []piperplus.SynthesisOption
	if language != "" {
		opts = append(opts, piperplus.WithLanguage(language))
	}
	opts = append(opts, piperplus.WithSpeakerID(speakerID))
	opts = append(opts, scaleSynthOpts()...)
	opts = append(opts, piperplus.WithSentenceSilence(sentenceSilence))
	if resolvedSpeakerEmbedding != nil {
		opts = append(opts, piperplus.WithSpeakerEmbedding(resolvedSpeakerEmbedding))
	}
	return opts
}

// cliVoice is the part of *piperplus.Voice that the --text, --batch and
// JSONL modes use, so tests can run those modes on a fake model.
type cliVoice interface {
	jsonlStreamer
	Synthesize(ctx context.Context, text string, opts ...piperplus.SynthesisOption) (*piperplus.SynthesisResult, error)
	DurationsUnavailable() error
}

// synthesizeText runs text-level synthesis using Voice.Synthesize with CLI
// options. The library reads plain text one sentence at a time and ends
// every sentence with --sentence-silence (WithSentenceSilence), so the
// result is written as it is (docs/spec/streaming-api-contract.toml
// [non_streaming], #1503).
func synthesizeText(ctx context.Context, voice cliVoice, text string) (*piperplus.SynthesisResult, error) {
	opts := buildSynthOpts()
	return voice.Synthesize(ctx, text, opts...)
}

// synthesizeJSONL dispatches a JSONL entry: if it has phoneme_ids, use
// SynthesizeFromIDs; if it has text, use Synthesize; otherwise error.
func synthesizeJSONL(ctx context.Context, voice cliVoice, input *jsonlInput) (*piperplus.SynthesisResult, error) {
	if len(input.PhonemeIDs) > 0 {
		req, err := buildJSONLRequest(voice, input)
		if err != nil {
			return nil, err
		}
		return voice.SynthesizeFromIDs(ctx, req)
	}
	if input.Text != "" {
		opts := buildSynthOptsFromJSONL(input)
		return voice.Synthesize(ctx, input.Text, opts...)
	}
	return nil, fmt.Errorf("JSONL entry must contain \"phoneme_ids\" or \"text\"")
}

// buildSynthOptsFromJSONL builds SynthesisOption values by merging JSONL fields
// over CLI flag defaults. The line's language (docs/spec/cli-flag-contract.toml
// [language_resolution] jsonl_text_line): "language_id" is checked against
// the model's language set by the library (out-of-range before inference),
// fed as lid and, with a map, picks the map's code for the G2P, winning over
// the line's "language" and --language; else the line's "language" picks
// the G2P and the lid, as --language does; else --language.
func buildSynthOptsFromJSONL(input *jsonlInput) []piperplus.SynthesisOption {
	opts := buildSynthOpts()
	switch {
	case input.LanguageID != nil:
		opts = append(opts, piperplus.WithLanguageID(*input.LanguageID))
	case input.Language != "":
		opts = append(opts, piperplus.WithLanguage(input.Language))
	}
	// The line's speaker_id / speaker_embedding win over the flags; only a
	// missing key or null takes the flag's value, and [] is wrong-dim
	// (docs/spec/onnx-io-signature.toml [runtime_feed.jsonl_speaker_embedding]).
	if input.SpeakerID != nil {
		opts = append(opts, piperplus.WithSpeakerID(*input.SpeakerID))
	}
	if input.SpeakerEmbedding != nil {
		opts = append(opts, piperplus.WithSpeakerEmbedding(input.SpeakerEmbedding))
	}
	return opts
}

// runTextMode synthesizes a single --text utterance (fix #1).
func runTextMode(ctx context.Context, voice cliVoice, logger *slog.Logger) error {
	if streaming {
		if err := streamText(ctx, voice, stdout, textInput, buildSynthOpts()...); err != nil {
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

	// Voice.Synthesize has already ended every sentence (plain text) or the
	// document (SSML) with the sentence silence.
	if err := writeResult(ctx, result, outputFile, outputDir, "output.wav", 0); err != nil {
		return err
	}

	return writeTiming(result, voice, logger)
}

// runBatchMode reads a batch file line by line and synthesizes each (fix #2).
// Each line is treated as either plain text or JSONL (if it starts with '{').
func runBatchMode(ctx context.Context, voice cliVoice, logger *slog.Logger) error {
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
			if err := streamLine(ctx, voice, stdout, line); err != nil {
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
func runJSONLMode(ctx context.Context, voice cliVoice, logger *slog.Logger) error {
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

		// N in "[JSONL line N]" is the physical stdin line, blank lines
		// counted (docs/spec/inference-input-contract.toml [jsonl]).
		input, err := parseJSONLInput(line)
		if err != nil {
			return fmt.Errorf("JSONL line %d: %w", lineNum, err)
		}

		if streaming {
			if err := streamJSONL(ctx, voice, stdout, input); err != nil {
				return fmt.Errorf("JSONL line %d: %w", lineNum, err)
			}
			logger.Info("streamed", "line", lineNum)
			continue
		}

		result, err := synthesizeJSONL(ctx, voice, input)
		if err != nil {
			return fmt.Errorf("JSONL line %d: %w", lineNum, err)
		}

		// The line's output_file names its WAV, else --output-file, else
		// line_NNN.wav in --output-dir (docs/spec/output-file-contract.toml
		// [scope] jsonl_output_file). Several lines with --output-file and
		// no output_file write the same path, one after the other.
		outFile := input.OutputFile
		if outFile == "" {
			outFile = outputFile
		}
		filename := fmt.Sprintf("line_%03d.wav", lineNum)
		if err := writeResult(ctx, result, outFile, outputDir, filename, jsonlTrailingSilence(input)); err != nil {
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
func synthesizeLine(ctx context.Context, voice cliVoice, line string) (*piperplus.SynthesisResult, error) {
	if strings.HasPrefix(line, "{") {
		input, err := parseJSONLInput(line)
		if err != nil {
			return nil, err
		}
		return synthesizeJSONL(ctx, voice, input)
	}
	return synthesizeText(ctx, voice, line)
}

// jsonlRequester is the part of *piperplus.Voice that builds the request of
// a phoneme_ids JSONL entry.
type jsonlRequester interface {
	Config() *piperplus.VoiceConfig
	ResolveInputLanguageID(id int64) (int64, error)
	ResolveInputLanguageCode(code string) (int64, error)
}

// buildJSONLRequest builds the request of a phoneme_ids JSONL entry
// (buildRequest) and checks its language as every entry point does
// (docs/spec/cli-flag-contract.toml [language_resolution]):
//
//   - "language_id": an ID outside the model's language set stops the entry
//     before inference, and on a model without a language_id_map (and
//     num_languages <= 1) the ID is dropped (lid 0) with one warning that
//     --quiet hides.
//   - "language" (when the line has no "language_id", which wins): read
//     like --language (jsonl_language_code). With a map, a code it lacks
//     ("xx", "ja-en") is "piper-plus: language_id: unknown-language-code"
//     before inference; without one, lid 0 with the same one warning.
//
// Voice.SynthesizeFromIDs itself feeds the ID unchanged.
func buildJSONLRequest(voice jsonlRequester, input *jsonlInput) (*piperplus.SynthesisRequest, error) {
	req := buildRequest(voice.Config(), input)
	switch {
	case input.LanguageID != nil:
		id, err := voice.ResolveInputLanguageID(*input.LanguageID)
		if err != nil {
			return nil, err
		}
		req.LanguageID = id
	case input.Language != "":
		id, err := voice.ResolveInputLanguageCode(input.Language)
		if err != nil {
			return nil, err
		}
		req.LanguageID = id
	}
	return req, nil
}

// buildRequest constructs a SynthesisRequest from CLI flags and optional JSONL input.
// Used only for the phoneme-ID path (SynthesizeFromIDs). The scales resolve
// as on the text path: given flags > config's "inference" > fallback (#1071).
func buildRequest(config *piperplus.VoiceConfig, input *jsonlInput) *piperplus.SynthesisRequest {
	so := piperplus.ResolveSynthesisOptions(config, scaleSynthOpts()...)
	req := &piperplus.SynthesisRequest{
		SpeakerID:        speakerID,
		NoiseScale:       so.NoiseScale,
		LengthScale:      so.LengthScale,
		NoiseW:           so.NoiseW,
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
		// The line's embedding wins over the flag's; [] stays [] and is
		// refused as wrong-dim, null / no key takes the flag's.
		if input.SpeakerEmbedding != nil {
			req.SpeakerEmbedding = input.SpeakerEmbedding
		}
	}

	return req
}

// withSentenceSilence returns a copy of result that ends with seconds of
// silence: trunc(seconds * sample_rate) zero samples. The CLI adds it only
// after a phoneme_ids entry (one utterance, synthesized as it is by
// SynthesizeFromIDs); Voice.Synthesize already ends every plain-text
// sentence and every SSML document with it. result is not changed.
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

// textTrailingSilence is the silence --streaming (streamText) adds after the
// last chunk of a text: --sentence-silence for plain text, whose last
// sentence Voice.SynthesizeStream leaves without it, none for SSML, whose
// sentence silence the library already adds (docs/spec/ssml-contract.toml
// [synthesis], sentence_silence_added_by = "library"; #1080). The check is
// the one the library makes: control characters removed, then ssml.IsSSML.
// The non-streaming text path adds nothing: Voice.Synthesize ends every
// sentence with the silence itself (#1503).
func textTrailingSilence(text string) float64 {
	if ssml.IsSSML(phonemize.StripControlChars(text)) {
		return 0
	}
	return sentenceSilence
}

// jsonlTrailingSilence is the silence the CLI adds after a non-streaming
// JSONL entry: --sentence-silence after phoneme IDs, which are synthesized
// as they are (one utterance), none after text, which Voice.Synthesize ends
// with the sentence silence itself (plain text per sentence, SSML once).
func jsonlTrailingSilence(input *jsonlInput) float64 {
	if len(input.PhonemeIDs) > 0 {
		return sentenceSilence
	}
	return 0
}

// lineTrailingSilence is jsonlTrailingSilence for a batch line, which is
// JSONL when it starts with '{' (as in synthesizeLine); a text line gets
// none.
func lineTrailingSilence(line string) float64 {
	if strings.HasPrefix(line, "{") {
		if input, err := parseJSONLInput(line); err == nil {
			return jsonlTrailingSilence(input)
		}
		return sentenceSilence
	}
	return 0
}

// writeResult writes a SynthesisResult, followed by silenceSeconds of
// silence (--sentence-silence, or 0 after SSML), to the appropriate output
// target: outFile (--output-file, a JSONL line's output_file) when given,
// else defaultName in outDir (--output-dir, created when missing), by the
// rules of docs/spec/output-file-contract.toml (writeOutput). It runs after
// the synthesis, so a failed synthesis leaves no file. --streaming does not
// reach it (streamText / streamJSONL write to stdout themselves); the
// streaming check is kept so raw PCM never goes to a file under it.
func writeResult(_ context.Context, result *piperplus.SynthesisResult, outFile, outDir, defaultName string, silenceSeconds float64) error {
	result = withSentenceSilence(result, silenceSeconds)
	if streaming || outputRaw {
		_, err := io.Copy(stdout, result.RawPCMReader())
		return err
	}

	if outFile != "" {
		return writeOutput(subsystemOutputFile, outFile, result.WriteWAV)
	}
	if err := ensureOutputDir(outDir); err != nil {
		return err
	}
	return writeOutput(subsystemOutputDir, filepath.Join(outDir, defaultName), result.WriteWAV)
}

// writeTiming writes phoneme timing data if --output-timing is set and durations are available.
func writeTiming(result *piperplus.SynthesisResult, voice cliVoice, logger *slog.Logger) error {
	return writeTimingFile(result, voice, logger, timingOutput)
}

func timingPathForLine(path string, line int) string {
	if path == "" || stdDevice(path) != 0 {
		return path
	}
	ext := filepath.Ext(path)
	return strings.TrimSuffix(path, ext) + fmt.Sprintf("_%03d", line) + ext
}

// hasAlignedDurations reports whether every sentence of result has
// durations (SynthesisResult.SentenceSpans). A sentence without them (a
// model without a float32 durations output, a sentence split by phoneme
// silence) leaves the whole result without timing: entries with a gap would
// not tell the reader that a sentence is missing.
func hasAlignedDurations(result *piperplus.SynthesisResult) bool {
	for _, span := range result.SentenceSpans() {
		if span.Durations == nil {
			return false
		}
	}
	return true
}

// buildTiming turns the durations of result into the phoneme timing the
// CLI writes: names from cfg's phoneme_id_map, frames of cfg's hop size.
// Each sentence of a plain-text result (SynthesisResult.SentenceSpans) is
// walked on its own and shifted by the PCM samples before its speech, the
// sentence silence and Strategy C's silence included
// (docs/spec/phoneme-timing-contract.toml [concatenation]), less the
// samples its post-trim cut from the front ([calculation.post_trim_offset]).
func buildTiming(result *piperplus.SynthesisResult, cfg *piperplus.VoiceConfig, logger *slog.Logger) (*piperplus.TimingResult, error) {
	// Frames are audio.hop_size samples long, as in the trims (#1084).
	hopLength := cfg.Audio.ResolvedHopSize()
	out := &piperplus.TimingResult{SampleRate: result.SampleRate}
	for _, span := range result.SentenceSpans() {
		timing, err := sentenceTiming(span, result.SampleRate, hopLength, cfg, logger)
		if err != nil {
			return nil, err
		}
		out.SampleRate = timing.SampleRate
		// The PCM samples before the sentence's speech, less what its
		// post-trim cut from the start of the model's audio: the walk
		// counts from the model's first sample
		// ([calculation.post_trim_offset], Issue #1447).
		offsetMs := 0.0
		if result.SampleRate > 0 {
			offsetMs = float64(span.TimingOffset()) / float64(result.SampleRate) * 1000.0
		}
		for _, p := range timing.Phonemes {
			p.StartMs += offsetMs
			p.EndMs += offsetMs
			out.Phonemes = append(out.Phonemes, p)
		}
	}

	// total is the length of the stream the caller receives, not the cursor
	// sum -- the cursor also counts padding and EOS regions that were trimmed
	// OUT of the audio, so it overshoots the real WAV (measured 105.3% in the
	// Rust CLI, same arithmetic). C++ moved to this basis in #662 and Python
	// in #660. It includes the silence after the last sentence.
	if result.SampleRate > 0 {
		out.TotalDurationMs = float64(len(result.Audio)) / float64(result.SampleRate) * 1000.0
	}

	return out, nil
}

// sentenceTiming is the 0-based phoneme timing of one inference.
func sentenceTiming(span piperplus.SentenceSpan, sampleRate, hopLength int, cfg *piperplus.VoiceConfig, logger *slog.Logger) (*piperplus.TimingResult, error) {
	// Resolve phoneme names from the model's phoneme_id_map (issue #656).
	// Previously this emitted `p0`, `p1`, ... positional placeholders, so the
	// timing output could not identify phonemes and was unusable for lip-sync.
	//
	// span.PhonemeIDs is the sequence actually fed to the model, so it lines
	// up with Durations index-for-index. Re-phonemizing the input text would
	// not: Strategy A padding inserts pad tokens at the front.
	tokens, resolved := piperplus.ResolveTimingTokens(
		span.PhonemeIDs,
		len(span.Durations),
		// Without the phoneme_id_aliases keys, so an id is named by its
		// canonical key (docs/spec/phoneme-alias-contract.toml [reverse_map]).
		cfg.CanonicalPhonemeIDMap(),
		nil,
	)
	if !resolved {
		logger.Warn("phoneme id count differs from durations; using positional labels",
			"ids", len(span.PhonemeIDs), "durations", len(span.Durations))
	}

	timing, err := piperplus.DurationsToTiming(span.Durations, tokens, sampleRate, hopLength)
	if err != nil {
		return nil, fmt.Errorf("failed to compute timing: %w", err)
	}

	// Drop PAD / BOS / EOS entries (contract [calculation.special_ids]).
	// Applied after the walk, so the surviving entries keep their positions.
	piperplus.DropSpecialIDEntries(timing, span.PhonemeIDs)
	return timing, nil
}

func writeTimingFile(result *piperplus.SynthesisResult, voice cliVoice, logger *slog.Logger, path string) error {
	if path == "" {
		return nil
	}
	if !hasAlignedDurations(result) {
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
		// Not printed when stderr carries the audio or the timing
		// ([std_device] nothing_else_on_that_stream).
		if !stderrCarriesOutput(outputFile, timingOutput) {
			_, _ = fmt.Fprintf(os.Stderr, "%s; no timing written to %s\n", reason, path)
		}
		return nil
	}

	timing, err := buildTiming(result, voice.Config(), logger)
	if err != nil {
		return err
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

	// Written after the WAV, by the rules of the WAV
	// (docs/spec/output-file-contract.toml [timing]).
	if err := writeOutput(subsystemOutputTiming, path, func(w io.Writer) error {
		_, err := w.Write(data)
		return err
	}); err != nil {
		return err
	}

	logger.Info("timing written", "path", path, "format", timingFormat)
	return nil
}

// loadSpeakerEmbeddingFlag reads a --speaker-embedding file. A missing file
// is "piper-plus: speaker_embedding: file-not-found"; one that cannot be read
// or parsed is "...: unreadable", and so is a file with no values: padding it
// would synthesize an all-zero speaker and hide the broken file, so only an
// embedding with at least one value is fitted to a zero-shot model's width
// (piperplus.LoadSpeakerEmbeddingFile, *piperplus.SpeakerEmbeddingFileError).
func loadSpeakerEmbeddingFlag(path string) ([]float32, error) {
	emb, err := piperplus.LoadSpeakerEmbeddingFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to load speaker embedding: %w", err)
	}
	return emb, nil
}

// fitSpeakerEmbeddingForModel returns a --speaker-embedding file's values as
// the model takes them. A zero-shot model (speaker_embedding input, no
// speaker_embedding_mask) takes dim values (Voice.SpeakerEmbeddingDim: the
// width resolved when the voice was loaded, the graph's, else the config's
// speaker_embedding_dim), so a shorter embedding is padded with
// zeros and a longer one truncated, with a warning, as the Rust / C# / C++
// CLIs do (Issue #1422). Any other model gets emb unchanged; a size it does
// not take is refused before inference with
// "piper-plus: speaker_embedding: wrong-dim" (#1082), as is an embedding
// given through JSONL or the library API.
func fitSpeakerEmbeddingForModel(emb []float32, zeroShot bool, dim int, logger *slog.Logger) []float32 {
	if !zeroShot || dim <= 0 || len(emb) == dim {
		return emb
	}
	logger.Warn(fmt.Sprintf("Speaker embedding has %d values, expected %d; padding/truncating", len(emb), dim))
	return piperplus.FitSpeakerEmbedding(emb, dim)
}
