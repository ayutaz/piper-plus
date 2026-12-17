"""Constants"""

PAD = "_"  # padding (0)
BOS = "^"  # beginning of sentence
EOS = "$"  # end of sentence

# Seconds of silence after each sentence when the caller gives none. Shared by
# the CLI, the HTTP server, InferenceConfig and the PiperVoice methods, and
# pinned to the other runtimes by docs/spec/cli-flag-contract.toml (#1074).
DEFAULT_SENTENCE_SILENCE = 0.2
