- ONNX export (`piper_train.export_onnx`, `piper_train.export_onnx_streaming`, #1442): every artifact the exporters write
  is now compared with its kind in `docs/spec/onnx-io-signature.toml` (input / output names, dtype, rank, fixed and
  dynamic axes, output order) before the ORT check: the TTS model before and after FP16, and the streaming
  `encoder.onnx` / `decoder.onnx`. An export that does not match fails with `Export does not match
  onnx-io-signature.toml` instead of writing a model a runtime cannot feed. Outside a repository checkout (a
  non-editable install, such as the Docker images) the spec is absent and the export logs that the signature was not
  checked.
