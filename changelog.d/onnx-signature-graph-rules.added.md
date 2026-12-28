- ONNX signature rules (`scripts/check_onnx_inputs.py --signature` / `--variant`, #1442): besides the tensors of each
  model kind, the checker now applies graph rules that do not depend on the kind, kept in
  `docs/spec/onnx-io-signature.toml` `[graph]` and `[precision]`: the default-domain opset, the highest IR version
  (8), the operator domains (`ai.onnx` only), the allowlist of operators the exporters write, the default-valued
  inputs a kind declares, and the precision of weights and graph I/O (float32 I/O; float16 audio output and
  int8 / uint8 weights are rejected). A new operator or IR version fails until it has run on every runtime and is
  added to the spec.
