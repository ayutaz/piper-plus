package main

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/spf13/cobra"

	"github.com/ayutaz/piper-plus/src/go/piperplus"
)

var serveAddr string

// editorconfig-checker-disable (the help text below is a raw string)
var serveCmd = &cobra.Command{
	Use:   "serve",
	Short: "Start HTTP TTS server",
	Long: `Start an HTTP server that exposes TTS synthesis via REST API.

Endpoints:
  GET/POST /synthesize  Synthesize text to WAV audio
  GET      /health      Health check
  GET      /info        Model information`,
	RunE: runServe,
}

// editorconfig-checker-enable

func init() {
	serveCmd.Flags().StringVar(&serveAddr, "addr", ":8080", "listen address (host:port)")
}

func runServe(cmd *cobra.Command, args []string) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	logger := newCLILogger(cmd.ErrOrStderr())

	// Resolve model path: flag > env.
	resolvedModel := modelPath
	if resolvedModel == "" {
		resolvedModel = os.Getenv("PIPER_PLUS_DEFAULT_MODEL")
	}
	if resolvedModel == "" {
		return fmt.Errorf("model path required: specify --model or set $PIPER_PLUS_DEFAULT_MODEL")
	}

	// Resolve a catalog name (downloading it when not cached) or a cached name.
	modelInput := resolvedModel
	resolved, err := resolveModelArg(ctx, piperplus.NewModelManager(modelDir, logger), resolvedModel)
	if err != nil {
		return err
	}
	resolvedModel = resolved
	printModelNotice(cmd.ErrOrStderr(), modelInput, resolvedModel)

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
	loadOpts = appendWarmupOption(loadOpts, noWarmup)

	voice, err := piperplus.LoadVoice(ctx, resolvedModel, loadOpts...)
	if err != nil {
		// A config.json or model error stops the server at startup with
		// the contract line alone, as the synthesis command does
		// ("piper-plus: config: wrong-dtype (...) [<path>]").
		return withoutContextIfContract("failed to load voice", err)
	}
	defer voice.Close() //nolint:errcheck

	// Start server.
	ttsServer := piperplus.NewServer(voice, logger)
	fmt.Fprintf(os.Stderr, "Starting TTS server on %s\n", serveAddr)
	fmt.Fprintln(os.Stderr, "Endpoints:")
	fmt.Fprintln(os.Stderr, "  GET/POST /synthesize?text=...&lang=...")
	fmt.Fprintln(os.Stderr, "  GET      /health")
	fmt.Fprintln(os.Stderr, "  GET      /info")

	httpServer := &http.Server{
		Addr:    serveAddr,
		Handler: ttsServer.Handler(),
	}

	errCh := make(chan error, 1)
	go func() {
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case err := <-errCh:
		return err
	case <-ctx.Done():
		logger.Info("shutting down server")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		return httpServer.Shutdown(shutdownCtx)
	}
}
