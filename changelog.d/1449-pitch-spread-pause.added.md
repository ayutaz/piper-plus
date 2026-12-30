- Training (`--aux-pitch-spread`, `--pause-loss`, #1449): two optional training-only losses.
  `--aux-pitch-spread` (needs `--aux-f0`) matches each utterance's spread of log F0 over its
  voiced frames, the auxiliary F0 head's prediction against the recording, so the contour is not
  flattened. `--pause-loss` trains the duration predictor's length of each pause candidate
  (punctuation, word boundary, Japanese pau; never the interleaved PAD, BOS or EOS) against the
  aligned frames, with candidates whose silence is ambiguous left out (`--pause-silence-db`,
  `--pause-min-ms`); it cannot be combined with `--freeze-dp`. With the built-in phoneme tables
  only Japanese has pause candidates; other languages need preprocessing with `--phoneme-aliases`. Weights `--c-aux-pitch-spread` /
  `--c-pause` (default 1.0). Both off by default (training unchanged); they add no parameters
  and the ONNX inputs and outputs do not change. See `docs/guides/training/training-guide.md`.
