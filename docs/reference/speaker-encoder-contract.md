# Speaker Encoder Contract

Cross-runtime contract for the speaker encoders used by piper-plus voice cloning
(`--reference-audio` / `--speaker-embedding`). This document retains the legacy
ECAPA-TDNN 256-dimensional contract below and records the public v2 CAM++
192-dimensional contract separately.

## Public v2 Zero-Shot CAM++ encoder

The public `zs-v1` bundle uses the CAM++ speaker encoder for the v7 epoch32
experimental Zero-Shot base. The bundle is available without a gate at the
pinned Hugging Face revision
`3620ed788667cb76f08bd6cf2db8152c1f4c8bd1` under
`ayousanz/piper-plus-base/releases/zs-v1/`:

| Artifact | Contract |
|---|---|
| TTS graph | `base.onnx` with its matching `base.onnx.json` |
| Encoder | `campplus.onnx` |
| Embedding | 192-dimensional, L2-normalized `float32` `speaker_embedding` |
| Encoder SHA-256 | `a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73` |
| Verification scope | Released package: Python `piper-plus==2.0.0` functional inference only. Source/runtime CI: [run 38189966578](https://github.com/ayutaz/piper-plus/actions/runs/38189966578) ran Python/Rust/Go/C#/C++/WASM jobs on source; this is not a claim for released packages of the other runtimes |

The CAM++ encoder and the TTS graph are a matched generation. Do not feed a
legacy 256-dimensional ECAPA embedding into `base.onnx`, and do not treat the
Zero-Shot base as an ordinary reference-free API voice. The public bundle is an
experimental functional release; the embedding path has no new quality approval.

### CAM++ front end in the runtimes

The zs-v1 embedding recipe (`scripts/public_base_runtime.py`,
`huggingface-space/zero_shot.py`) is: mono, resample to 16 kHz with torchaudio
`sinc_interp_kaiser` (kaiser_best), `torchaudio.compliance.kaldi.fbank`
(80 bins, 25 ms / 10 ms frames, povey window, DC removal, preemphasis 0.97,
512-point FFT, mel 20 Hz to Nyquist, dither 0), subtract each bin's mean over
time, run CAM++, L2-normalize. The legacy mel front end of Layer 1 below
differs in every one of these steps; on the real `campplus.onnx` it gives a
cosine of 0.18 to the Python embedding.

| Runtime | Selection | Explicit choice |
|---|---|---|
| Rust | `SpeakerEncoder::new` reads the encoder's output dimension: 192 selects the Kaldi fbank front end, anything else keeps the legacy mel front end | `SpeakerEncoder::with_front_end(path, SpeakerFrontEnd::KaldiFbank \| Mel)` |
| Go | same rule in `NewSpeakerEncoder` | `NewSpeakerEncoderWithFrontEnd(path, SpeakerFrontEndKaldiFbank \| SpeakerFrontEndMel)` |
| C# | same rule in `new SpeakerEncoder(path)` | `new SpeakerEncoder(path, SpeakerFrontEnd.KaldiFbank \| Mel)` |
| WASM / npm | `frontEnd` option, default `"mel"` | `SpeakerEncoder.initialize({ frontEnd: "kaldi-fbank" })` |

Every runtime averages the channels of a multi-channel reference to mono before
resampling (the npm `encode(AudioBuffer)` used the first channel only before
Issue #1522).

The Python paths that build a CAM++ embedding use the same resampler, with its
arguments in one place (`src/python/piper_train/campplus_frontend.py`,
`KAISER_BEST`; `test/generate_zs_campplus_golden.py` reads them too). Before
Issue #1522 the inference path resampled with soxr HQ and the training paths
with the torchaudio default (hann, width 6), a cosine of about 0.99 to each
other.

| Python path | Entry point |
|---|---|
| Inference (`infer_onnx --reference-audio`) | `extract_speaker_embedding.preprocess_audio` |
| Training data (`extract_speaker_embedding --per-utterance`) | `_load_audio_from_pt` and the worker `_FbankDataset` (the preprocessed 22.05 kHz `.pt`) |
| Speaker consistency loss | `vits/lightning.py` `CamPPSpeakerEncoder` |
| Public base check | `scripts/public_base_runtime.py` `campplus_waveform` |

`src/python/tests/test_campplus_resample.py` checks the fbank each of them
feeds CAM++ against an explicit kaiser_best resample, and, with the pinned
`campplus.onnx` (`python-tests` on Linux), the embeddings against
`zs_campplus_golden.json`. The training paths still embed the preprocessed
audio (normalized and silence-trimmed), not the original WAV.

The CLIs' `--reference-audio` uses the automatic rule, so `campplus.onnx`
gets the zs-v1 recipe. The Kaldi fbank front end L2-normalizes the embedding
and rejects a zero or non-finite one; the mel front end returns the raw
encoder output as before.

The Kaldi fbank front end runs CAM++ with ONNX Runtime graph optimizations
disabled. With ONNX Runtime 1.24 to 1.28, any optimization level (including
basic) changes the CAM++ output to a cosine of 0.998 to 0.9998 against the
Python embedding; 1.29 and later, and optimizations disabled, reproduce it.
Go CI runs 1.24.4, the C# package depends on 1.24.3, and the npm package
accepts `onnxruntime-web` from 1.22. Disabling them costs about 10 % (one encoder
run per reference clip).

Tests share two fixtures generated with torchaudio and onnxruntime:

- `test/fixtures/kaldi_fbank_golden.json` (`test/generate_kaldi_fbank_golden.py`):
  resampler and fbank values, max abs error 5e-5 (resample) and 1e-2 / mean
  1e-3 (fbank). Runs without a model.
- `test/fixtures/zs_campplus_golden.json` (`test/generate_zs_campplus_golden.py`):
  CAM++ embeddings of synthetic voices at 16, 22.05, 24 and 48 kHz; each
  runtime must reach cosine ≥ 0.9999 and max abs ≤ 5e-4, and two distinct
  voices must stay below cosine 0.95. Needs the pinned `campplus.onnx` in
  `PIPER_PLUS_CAMPPLUS_ONNX`; CI downloads and checks it with
  `.github/actions/fetch-campplus`.

| Runtime | Fbank golden | CAM++ parity (CI job) |
|---|---|---|
| Rust | `src/rust/piper-core/tests/test_kaldi_fbank_golden.rs` | `tests/test_campplus_parity.rs` (`rust-tests`, 3 OSes) |
| Go | `src/go/piperplus/kaldi_fbank_test.go` | `campplus_parity_test.go`, `integration` tag (`go-ci` integration-test) |
| C# | `src/csharp/PiperPlus.Core.Tests/KaldiFbankTests.cs` | `CampplusParityTests.cs` (`csharp-ci`, 4 OS images) |
| WASM / npm | `test/js/test-kaldi-fbank-golden.js` | `test/js/test-zs-campplus-parity.js` (`ci.yml`, onnxruntime-node) |

The remainder of this document is the retained legacy ECAPA-TDNN 256-dimensional
contract used by pre-v2 exports. New v2 Zero-Shot exports use the CAM++ contract
above; runtimes must inspect the ONNX input dimension instead of assuming 256.

This spec governs **two** layers of cross-runtime parity:

1. **Mel parity** — every runtime computes the *same* mel spectrogram from
   the *same* WAV samples (deterministic, reproducible without an ONNX model).
2. **E2E cosine gate for the legacy encoder** — every runtime, given the same
   mel + the same legacy ECAPA-TDNN ONNX encoder, produces a 256-dim embedding
   within `cosine ≥ 0.999` of the Python reference (allows for ORT EP /
   float-precision drift, but rules out shape / axis / scaling bugs).

Byte-equality at layer 2 is **explicitly out of scope** because ONNX Runtime
execution providers introduce tiny float32 differences that vary by host
(CUDA EP vs CPU EP, AVX-512 vs ARM NEON, FP16 vs FP32, …). Cosine ≥ 0.999 is
the canonical cross-EP gate used by SpeechBrain and other ECAPA-TDNN consumers.
This fixture does not claim a CAM++/192-dimensional v2 E2E gate; the public v2
bundle is described separately at the top of this document.

## Layer 1 — Mel parity (canonical)

| Parameter | Value | Locked at |
|---|---|---|
| `sample_rate` | 16000 | `test/generate_speaker_encoder_golden.py` |
| `n_fft` | 400 (Kaldi 25ms @ 16kHz) | `test/generate_speaker_encoder_golden.py` |
| `hop_length` | 160 (10ms @ 16kHz) | `test/generate_speaker_encoder_golden.py` |
| `n_mels` | 80 | `test/generate_speaker_encoder_golden.py` |
| `fmin` | 20.0 | `test/generate_speaker_encoder_golden.py` |
| `fmax` | 7600.0 | `test/generate_speaker_encoder_golden.py` |
| Window | Hann | `hann_window` |
| Mel scale | HTK 2595·log10 | `hz_to_mel` |
| Filterbank center | always `≥ 1.0` | `create_mel_filterbank` |
| FFT semantics | manual DFT, **float32** (Python / Rust); f64-angle / f32-cos cast (Go / JS) | `compute_mel_spectrogram` |
| Tensor layout | **frame-major** `[batch, T, n_mels]` (CAM++ Fbank convention) | `compute_mel_spectrogram` |
| Post-processing | per-band CMVN (subtract per-band mean across all frames) | `compute_mel_spectrogram` |
| Resampling | linear interpolation, float32 | `resample_linear` |

Fixture: `test/fixtures/speaker_encoder_golden.json`. Includes:

- `hann_window` (length, first_5, last_5, mid_value, sha-256 checksum)
- `mel_filterbank` (shape, per-band sums, total sum, checksum)
- 4 deterministic test cases (sine 440Hz, sine 1000Hz, multitone, resample
  48k→16k) — each with mel checksum + sampled values + corner values

### Not the ECAPA-TDNN front end

`piper_train.speaker_encoder.audio_utils` computes the input of the
ECAPA-TDNN in `piper_train.speaker_encoder`, not this front end: `n_fft` 512,
symmetric Hann (`np.hanning`), `np.fft.rfft`, layout `(n_mels, T)`, no mean
subtraction, and scipy resampling with a linear fallback. `ECAPATDNN.forward`
takes `(batch, n_mels, time)` and `export_encoder` declares the ONNX `mel`
input as `[B, 80, T]`, while the runtimes feed this front end as
`[1, T, 80]`. #579 moved this fixture and the runtimes to the front end above
and left the ECAPA path as it was. No trained ECAPA-TDNN weights are
published (`docs/spec/model-sha256-manifest.toml` lists the artifact as
`publish_status = "pending"`).

Keep the two separate. Aligning `audio_utils` to this fixture would change the
input of the model it serves (#857).
`src/python/tests/test_speaker_encoder_golden.py` pins both: it checks the
fixture against the generator and that `audio_utils` keeps `n_fft` 512 and
`(n_mels, T)`.

### Layer 1 — runtime status

The rows live in `docs/spec/speaker-encoder-contract.toml` (`[[mel_consumers]]`,
one per runtime of `scripts/runtime_registry.py`), and
`scripts/check_speaker_encoder_contract.py` checks them. A covered test calls
the production front-end functions the encoder runs (not a copy) and names
`hann_window`, `mel_filterbank` and `test_cases` in code. Go, C# and WASM/npm
are covered. Rust (the golden test re-implements the front end inline) and
C/C++ (no speaker encoder; the test checks an inline port) are gaps. The
Python reference (`test/generate_speaker_encoder_golden.py`, checked by
`src/python/tests/test_speaker_encoder_golden.py`) is listed under
`[reference]`.

## Layer 2 — E2E cosine gate

### Protocol

The fixture optionally contains an `e2e_cosine_gate` block:

```json
"e2e_cosine_gate": {
  "version": 1,
  "encoder_onnx": {
    "hf_repo": "ayousanz/piper-plus-speaker-encoder",
    "hf_filename": "encoder.onnx",
    "hf_revision": "v1.0.0",
    "sha256": "<sha256 of the pinned revision>"
  },
  "reference_wav": {
    "path": "test/fixtures/speaker_encoder/reference.wav",
    "sha256": "<sha256 of the WAV bytes>",
    "license": "CC0",
    "duration_s": 1.024,
    "sample_rate": 16000
  },
  "expected_embedding": {
    "dim": 256,
    "values": [/* 256 floats, L2-normalized */],
    "checksum": "<sha256 of the rounded embedding>"
  },
  "cosine_threshold": 0.999
}
```

### Test semantics (every runtime)

```text
if fixture has no e2e_cosine_gate block:
    skip                      # mel parity only — gate not yet activated
elif encoder ONNX is not locally available (env var or download cache):
    skip                      # opt-in test, do not block CI
else:
    compute embedding from reference_wav using local encoder
    cos = dot(actual, expected) / (norm(actual) * norm(expected))
    assert cos >= cosine_threshold
```

The skip path keeps the gate **opt-in** so it does not break PR CI before
the ONNX is actually published. Once published, CI lanes opt in via:

- **Python**: `PIPER_PLUS_SPEAKER_ENCODER_E2E=1 pytest test/test_speaker_encoder_e2e.py`
- **Rust**: `PIPER_PLUS_SPEAKER_ENCODER_E2E=1 cargo test --test test_speaker_encoder_e2e`
- **Go**: `PIPER_PLUS_SPEAKER_ENCODER_E2E=1 go test ./piperplus -run TestSpeakerEncoderE2ECosine`
- **C#**: `PIPER_PLUS_SPEAKER_ENCODER_E2E=1 dotnet test --filter SpeakerEncoderE2ECosine`

The path to a locally-cached encoder ONNX may be supplied via
`PIPER_PLUS_SPEAKER_ENCODER_ONNX_PATH` (overrides the HF download). This is the
canonical way to run the gate against a *different* encoder without
modifying the fixture.

### Legacy ECAPA-TDNN ONNX distribution policy

The legacy ECAPA-TDNN encoder ONNX is **not** committed to the repo (Git LFS quota, ~14MB).
Distribution is via Hugging Face Hub at `ayousanz/piper-plus-speaker-encoder`,
pinned by `revision` tag (e.g. `v1.0.0`) so the test is reproducible. Each
revision corresponds to a `[encoder_onnx].sha256` field in the fixture so a
silent upstream replacement cannot drift the gate.

This policy and the `ayousanz/piper-plus-speaker-encoder` fixture describe the
legacy 256-dimensional ECAPA path only. The public CAM++ 192-dimensional
encoder is distributed as `campplus.onnx` inside the pinned `zs-v1` bundle
described above; it is a separate model generation and must not be substituted
into the legacy 256-dimensional E2E fixture.

This mirrors the TTS model alias pattern (`hf_hub_download` in
`src/python/piper_train/model_manager.py`).

### Layer 2 — runtime status

The rows live in `docs/spec/speaker-encoder-contract.toml` (`[[consumers]]`).
A covered test calls the runtime's voice cloning entry (what
`--reference-audio` calls: Rust `SpeakerEncoder::new` + `encode_file`, Go
`NewSpeakerEncoder` + `EncodeFile`, C# `new SpeakerEncoder` + `EncodeFile`)
and names `e2e_cosine_gate` in code. WASM/npm is a gap (the test runs
`computeMelSpectrogram` and an onnxruntime session itself, not
`SpeakerEncoder.initialize` / `encode`), and so is C/C++ (the C API speaker
encoder is a stub; the test uses `Ort::Session` directly). The Python
reference is `test/test_speaker_encoder_e2e.py`.

Every E2E test shares the same skip semantics:

1. Skip when fixture lacks `e2e_cosine_gate` block.
2. Skip when `PIPER_PLUS_SPEAKER_ENCODER_ONNX_PATH` is unset (and Python's
   `PIPER_PLUS_SPEAKER_ENCODER_E2E=1` HF download path is also unset).
3. Skip when reference WAV not locally available.
4. Otherwise: verify encoder ONNX sha256, run inference, assert
   `cosine(actual, expected) >= cosine_threshold`.

## Activation procedure

Once the encoder ONNX is published:

1. **Generate fixture data**:

   ```bash
   uv run python test/generate_speaker_encoder_golden.py \
     --encoder-onnx /local/path/to/encoder.onnx \
     --reference-wav /local/path/to/reference.wav \
     --hf-repo ayousanz/piper-plus-speaker-encoder \
     --hf-revision v1.0.0
   ```

   Commit the updated `test/fixtures/speaker_encoder_golden.json`.

2. **Reference WAV** — commit a CC0 short reference WAV (mono 16kHz,
   ~1 second) at `test/fixtures/speaker_encoder/reference.wav` (path
   referenced by the fixture).

3. **CI lane activation** — add to each runtime workflow:

   ```yaml
   # Restore everywhere, save on dev only (docs/ci/actions-cache.md).
   - name: Restore speaker encoder ONNX
     id: speaker-encoder-cache
     uses: actions/cache/restore@v5.1.0
     with:
       path: ~/.cache/piper-plus/speaker-encoder.onnx
       key: speaker-encoder-onnx-${{ hashFiles('test/fixtures/speaker_encoder_golden.json') }}
   - name: Fetch encoder if cache miss
     run: |
       if [ ! -f ~/.cache/piper-plus/speaker-encoder.onnx ]; then
         huggingface-cli download ayousanz/piper-plus-speaker-encoder \
           encoder.onnx --revision v1.0.0 \
           --local-dir ~/.cache/piper-plus/
       fi
     env:
       HF_HUB_DISABLE_TELEMETRY: 1
   - name: Save speaker encoder ONNX (dev only)
     if: github.ref == 'refs/heads/dev' && steps.speaker-encoder-cache.outputs.cache-hit != 'true'
     uses: actions/cache/save@v5.1.0
     with:
       path: ~/.cache/piper-plus/speaker-encoder.onnx
       key: ${{ steps.speaker-encoder-cache.outputs.cache-primary-key }}
   - name: Run E2E gate
     env:
       PIPER_PLUS_SPEAKER_ENCODER_ONNX_PATH: ~/.cache/piper-plus/speaker-encoder.onnx
     run: <runtime-specific test command>
   ```

   Until that lane is added, the gate stays opt-in — local devs can run it
   by setting the env var, and PR CI continues to pass via the skip path.

## Closing notes

The two-layer split (mel parity is mandatory; E2E cosine gate is opt-in)
is intentional: layer 1 catches algorithm bugs without any external
dependency, while layer 2 catches the harder shape/axis/scaling drifts
that only manifest end-to-end with the real ONNX. Together they form the
complete cross-runtime contract for the speaker encoder.
