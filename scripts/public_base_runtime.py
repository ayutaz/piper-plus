"""Verify the pinned public base with real CAM++ conditioning in CI."""

import argparse
import hashlib
import http.client
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path


BASE_REPO = "ayousanz/piper-plus-base"
BASE_REVISION = "3620ed788667cb76f08bd6cf2db8152c1f4c8bd1"
REFERENCE_REVISION = "36b59c825c36bd386b8960cf3f604382f52f2a87"
FILES = {
    "base.onnx": "e9860701a941db02149c7cfbe19cfb578c235c5e25020f1f592131d9b3b30f84",
    "base.onnx.json": "d085681edaa5029c54ea8329f3f23ed347ba46ca15cd80e766de9a6a643dafc0",
    "campplus.onnx": "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73",
}
REFERENCE_SHA256 = "b934863e39a6053e638784b516e859c047df55b4186b0bdf48019a1e4f6bf7fa"
RUNTIMES = ("python", "rust", "go", "csharp", "cpp", "wasm")
TEXTS = [
    ("ja-1", "ja", "こんにちは。今日は良い天気ですね。"),
    ("ja-2", "ja", "これは公開モデルの音声を確認するための文章です。"),
    ("ja-3", "ja", "駅まで歩いてから、電車で会社に向かいます。"),
    ("en", "en", "Hello, today is a beautiful day."),
    ("zh", "zh", "你好，今天天气很好。"),
    ("es", "es", "Hola, hoy hace buen tiempo."),  # codespell:ignore hace
    ("fr", "fr", "Bonjour, le soleil brille."),
    ("pt", "pt", "Olá, hoje está um belo dia."),
]
BASE_KEY = "public/zs-v1-base"
BASE_CONTROL = ("sensitivity:speaker_embedding", "ja-1", "ja-conditioning-negative")
LANGUAGES = ["ja", "en", "zh", "es", "fr", "pt"]

# Published models synthesized besides the base on a push to dev and a
# dispatch (Issue #1442: existing ONNX files x the current runtimes). Each is
# pinned to an HF commit and the sha256 of the bytes (LFS oid for the ONNX,
# the downloaded file for the config; HF API, 2026-12-28). The ayousanz pins
# are those of docs/spec/model-sha256-manifest.toml; the upstream ONNX pins
# are the files docs/spec/onnx-io-signature.toml compared by hand.
# ``cases``: "languages" = one sentence per language of TEXTS, phonemized as
# for the base and mapped with the model's own phoneme_id_map; otherwise
# (key, espeak IPA, speaker_id) laid out by ``upstream_ids`` (no phonemizer
# runs in any runtime: the IDs go in through --json-input).
PUBLIC_MODELS = {
    "tsukuyomi-zs-v1": {
        "repo": "ayousanz/piper-plus-tsukuyomi-chan",
        "revision": "93c1fb6d67c29accc9ddf52326bb4582b1b52a3d",
        "model": (
            "releases/zs-v1/tsukuyomi.onnx",
            "5fcef335c2bd69a4d2b5512e46d971427a653bf252097e2fb73618e7a584f331",
        ),
        "config": (
            "releases/zs-v1/tsukuyomi.onnx.json",
            "055a837f6b77294789f8600ec0d0d6183b128e99023dca20f20f7f662b881b8b",
        ),
        "variant": "multilingual-prosody",
        "cases": "languages",
        "checks": {"fixed_ids": LANGUAGES},
        "control": None,
    },
    # The v1.12 export the voice catalog's `tsukuyomi` alias downloads:
    # speaker_embedding (256 wide) and its mask are declared; no embedding is
    # passed, so every runtime feeds zeros and mask 0 ([runtime_feed]).
    "tsukuyomi-6lang-v2-fp16": {
        "repo": "ayousanz/piper-plus-tsukuyomi-chan",
        "revision": "d15064792c4e4f2ffd66c10ecc2fd5a99ff0e16a",
        "model": (
            "tsukuyomi-chan-6lang-fp16.onnx",
            "5289e9b6eaf21080803b7fe1c4dc85b5491d4c216121207a41df18dd5f68e5d7",
        ),
        "config": (
            "config.json",
            "516058f405ec914140f34832a9d8bb5d8272ba62af9bc7ffb29349715a539780",
        ),
        "variant": "v1.12-voice-cloning-multilingual-prosody",
        "cases": "languages",
        "checks": {"fixed_ids": LANGUAGES},
        "control": None,
    },
    # Upstream piper (rhasspy/piper-voices tag v1.0.0 = this commit): no
    # durations output, audio [batch, 1, 1, samples], 16 kHz.
    "amy-low": {
        "repo": "rhasspy/piper-voices",
        "revision": "375a0fe641dea077c2a47b4e9a056d6da521eed3",
        "model": (
            "en/en_US/amy/low/en_US-amy-low.onnx",
            "a5a91abb7de0f104358a25aded480ddacf1ff0762886325886ec406a2e86aab3",
        ),
        "config": (
            "en/en_US/amy/low/en_US-amy-low.onnx.json",
            "2250a9a605b8dc35a116717fadc5056695dd809e34a15d02f72a0f52d53d3ebb",
        ),
        "variant": "legacy-upstream-single-speaker",
        "cases": [("en", "həlˈoʊ tədˈeɪ ɪz ɐ bjˈuːɾɪfəl dˈeɪ", None)],
        "checks": {"fixed_ids": ["en"]},
        "control": None,
    },
    # Upstream multi-speaker (sid of fixed size 1). Its config says
    # phoneme_type "espeak", which every runtime refuses to load (#1082), so
    # the runtimes get the config without that key (``derive_config``).
    "semaine": {
        "repo": "rhasspy/piper-voices",
        "revision": "375a0fe641dea077c2a47b4e9a056d6da521eed3",
        "model": (
            "en/en_GB/semaine/medium/en_GB-semaine-medium.onnx",
            "d6dab6f3b92db43ea3f78c7f20dc8eadb47a1f15d8a1c9d451cf3ccd201a2f66",
        ),
        "config": (
            "en/en_GB/semaine/medium/en_GB-semaine-medium.onnx.json",
            "6425dcb878684043b77d772b173ae006d86a583b110303edda48b8438ecee5ee",
        ),
        "variant": "legacy-upstream-multispeaker",
        "cases": [
            ("sid-0", "həlˈəʊ tədˈeɪ ɪz ɐ bjˈuːtɪfəl dˈeɪ", 0),
            ("sid-1", "həlˈəʊ tədˈeɪ ɪz ɐ bjˈuːtɪfəl dˈeɪ", 1),
        ],
        "checks": {"fixed_ids": ["sid-0"], "speaker": ["sid-1"]},
        "control": ("sensitivity:sid", "sid-0", "sid-1"),
    },
}
# The reference runtime of a cross-runtime cell, then the fallback order
# (the agreed order of onnx_compat_report.py).
REFERENCE_ORDER = ("python", "rust", "csharp", "go", "cpp", "wasm")
PRODUCER = "public-base-runtime:summarize"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_sibling(filename, name):
    """A script next to this one, by path.

    Works both as a script and as ``scripts.public_base_runtime`` (scripts/
    is not a package).
    """
    import importlib.util

    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def _load_campplus_frontend():
    """piper_train/campplus_frontend.py: the 16 kHz kaiser_best resample of a
    CAM++ input, shared with the training side (Issue #1522).

    Loaded by path: the CI environment installs piper-plus, not piper_train,
    and the module imports nothing.
    """
    import importlib.util

    path = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "python"
        / "piper_train"
        / "campplus_frontend.py"
    )
    name = "_campplus_frontend"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


def campplus_waveform(audio, rate):
    """Mono float32 ``audio`` at ``rate`` -> a [1, T] tensor at 16 kHz, resampled
    as the runtimes' speaker encoders do (kaiser_best)."""
    import numpy as np
    import torch
    import torchaudio

    frontend = _load_campplus_frontend()
    waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    if rate != frontend.CAMPPLUS_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform, rate, frontend.CAMPPLUS_SAMPLE_RATE, **frontend.KAISER_BEST
        )
    return waveform.unsqueeze(0)


def _load_wav_rules():
    """check_arm64_runtime: holds the audible rule every WAV check shares."""
    return _load_sibling("check_arm64_runtime.py", "_wav_rules")


def _load_audio_parity():
    """audio_parity: compare_pair / evaluate_control / load_contract."""
    return _load_sibling("audio_parity.py", "_audio_parity")


def public_case_keys(name):
    cases = PUBLIC_MODELS[name]["cases"]
    return list(LANGUAGES) if cases == "languages" else [key for key, _, _ in cases]


def upstream_ids(id_map, ipa):
    """Upstream piper's layout: ``^ _ (id _)... $`` (one id per IPA codepoint)."""
    missing = sorted({char for char in ipa if char not in id_map})
    require(not missing, f"Phonemes not in phoneme_id_map: {missing}")
    pad = id_map["_"][0]
    ids = [*id_map["^"], pad]
    for char in ipa:
        ids += [*id_map[char], pad]
    return ids + list(id_map["$"])


def derive_config(config):
    """The config the runtimes load: without phoneme_type "espeak".

    Every runtime refuses "espeak" at load (#1082) instead of phonemizing
    with something the model was not trained on; the IDs here are given
    directly, so no phonemizer runs and the rest of the config is unchanged.
    """
    if config.get("phoneme_type") != "espeak":
        return config
    return {k: v for k, v in config.items() if k != "phoneme_type"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


# Hugging Face answers bursts and short outages with these; 404 / 403 are final.
RETRY_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
DOWNLOAD_ATTEMPTS = 4
DOWNLOAD_BACKOFF_SECONDS = 5  # waits 5, 10, 20 s between the four attempts


def download(
    url,
    path,
    expected,
    *,
    attempts=DOWNLOAD_ATTEMPTS,
    backoff=DOWNLOAD_BACKOFF_SECONDS,
    sleep=time.sleep,
):
    """Fetch ``url`` into ``path``; retry transient errors with exponential backoff.

    A hash mismatch is not retried: the pinned revision serves fixed bytes, so
    a mismatch means the wrong file rather than a network fault. The body goes
    to ``<name>.part`` first, so a failed attempt never leaves ``path`` behind.
    """
    # urllib does not consult HF tokens or netrc; fixed public resolve URLs only.
    partial = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with (
                urllib.request.urlopen(url, timeout=120) as response,
                partial.open("wb") as output,
            ):
                while block := response.read(1024 * 1024):
                    output.write(block)
            break
        except urllib.error.HTTPError as error:
            last_error, failure = error, f"HTTP {error.code}"
            retry = error.code in RETRY_HTTP_CODES
        except (OSError, http.client.HTTPException) as error:
            # URLError, timeouts, resets and truncated bodies.
            last_error, failure = error, f"{type(error).__name__}: {error}"
            retry = True
        partial.unlink(missing_ok=True)
        if not retry or attempt == attempts:
            raise RuntimeError(
                f"Download failed after {attempt} attempt(s) ({failure}): {url}"
            ) from last_error
        delay = backoff * 2 ** (attempt - 1)
        print(
            f"warning: {path.name}: {failure}; retrying in {delay} s "
            f"({attempt}/{attempts})",
            file=sys.stderr,
        )
        sleep(delay)
    if digest(partial) != expected:
        partial.unlink()
        raise ValueError(f"Downloaded hash mismatch: {path.name}")
    partial.replace(path)


def verify_files(workspace):
    for name, expected in {**FILES, "reference.wav": REFERENCE_SHA256}.items():
        require(digest(workspace / name) == expected, f"Input hash mismatch: {name}")
    record = json.loads((workspace / "inputs.json").read_text(encoding="utf-8"))
    require(record["base_revision"] == BASE_REVISION, "Unexpected base revision")
    require(record["reference_revision"] == REFERENCE_REVISION, "Unexpected reference")
    for name, expected in record["generated_hashes"].items():
        require(name in {"embedding.npy", "cases.json"}, "Unexpected generated input")
        require(
            digest(workspace / name) == expected,
            f"Generated input hash mismatch: {name}",
        )
    require(
        set(record["generated_hashes"]) == {"embedding.npy", "cases.json"},
        "Missing input hash",
    )
    for name, entry in record.get("public_models", {}).items():
        require(name in PUBLIC_MODELS, f"Unexpected public model: {name}")
        spec = PUBLIC_MODELS[name]
        folder = workspace / "public" / name
        require(
            entry["revision"] == spec["revision"]
            and digest(folder / "model.onnx") == spec["model"][1]
            and digest(folder / "published.onnx.json") == spec["config"][1],
            f"Input hash mismatch: public model {name}",
        )
        require(
            set(entry["generated_hashes"]) == {"model.onnx.json", "cases.json"},
            f"Missing input hash: public model {name}",
        )
        for generated, expected in entry["generated_hashes"].items():
            require(
                digest(folder / generated) == expected,
                f"Generated input hash mismatch: {name}/{generated}",
            )
    return record


def _phonemize(voice, key, language, text):
    """Shared Python phoneme IDs of one sentence, as the base cases use them."""
    from piper_plus.phonemize.multilingual import MultilingualPhonemizer

    phonemizer = MultilingualPhonemizer(
        languages=list(LANGUAGES),
        default_latin_language=language
        if language in {"en", "es", "fr", "pt"}
        else "en",
    )
    phones = phonemizer.phonemize(text)
    phones = [p for p in phones if not p.isspace() and p not in ",.;:!¡¿…—–-«»"]
    missing = set(phones) - set(voice.config.phoneme_id_map)
    require(not missing, f"Untrained phonemes in {key}: {missing}")
    return voice.phonemes_to_ids(phones)


def prepare_public(workspace):
    """Download the pinned public models once; the runtimes get them as an artifact."""
    from piper_plus.voice import PiperVoice

    sentences = {}
    for key, language, text in TEXTS:
        sentences.setdefault(language, (key, text))
    records = {}
    for name, spec in PUBLIC_MODELS.items():
        folder = workspace / "public" / name
        folder.mkdir(parents=True)
        root = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
        download(root + spec["model"][0], folder / "model.onnx", spec["model"][1])
        download(
            root + spec["config"][0], folder / "published.onnx.json", spec["config"][1]
        )
        config = json.loads((folder / "published.onnx.json").read_text("utf-8"))
        write_json(folder / "model.onnx.json", derive_config(config))
        cases = []
        if spec["cases"] == "languages":
            voice = PiperVoice.load(
                str(folder / "model.onnx"), config_path=str(folder / "model.onnx.json")
            )
            for language in LANGUAGES:
                key, text = sentences[language]
                ids = _phonemize(voice, f"{name}/{language}", language, text)
                cases.append(
                    {
                        "key": language,
                        "text": text,
                        "language": language,
                        "language_id": config["language_id_map"][language],
                        "phoneme_ids": ids,
                        "prosody_features": [[0, 0, 0] for _ in ids],
                    }
                )
        else:
            for key, ipa, speaker_id in spec["cases"]:
                case = {
                    "key": key,
                    "text": ipa,
                    "phoneme_ids": upstream_ids(config["phoneme_id_map"], ipa),
                }
                if speaker_id is not None:
                    case["speaker_id"] = speaker_id
                cases.append(case)
        write_json(folder / "cases.json", cases)
        records[name] = {
            "repo": spec["repo"],
            "revision": spec["revision"],
            "model_sha256": spec["model"][1],
            "config_sha256": spec["config"][1],
            "variant": spec["variant"],
            "source": root + spec["model"][0],
            "config_derived": derive_config(config) is not config,
            "generated_hashes": {
                generated: digest(folder / generated)
                for generated in ["model.onnx.json", "cases.json"]
            },
        }
    return records


def prepare(workspace, public_models=False):
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf
    import torchaudio

    from piper_plus.voice import PiperVoice

    workspace.mkdir(parents=True, exist_ok=False)
    for name, expected in FILES.items():
        download(
            f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REVISION}/releases/zs-v1/{name}",
            workspace / name,
            expected,
        )
    download(
        "https://huggingface.co/ayousanz/piper-plus-tsukuyomi-chan/resolve/"
        f"{REFERENCE_REVISION}/samples/sample_ja.wav",
        workspace / "reference.wav",
        REFERENCE_SHA256,
    )
    audio, rate = sf.read(workspace / "reference.wav", dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    features = torchaudio.compliance.kaldi.fbank(
        campplus_waveform(audio, rate),
        sample_frequency=16000,
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
    )
    features -= features.mean(dim=0, keepdim=True)
    encoder = ort.InferenceSession(
        str(workspace / "campplus.onnx"), providers=["CPUExecutionProvider"]
    )
    embedding = encoder.run(None, {"input": features.unsqueeze(0).numpy()})[0].reshape(
        -1
    )
    require(
        embedding.shape == (192,) and np.isfinite(embedding).all(),
        "Invalid CAM++ embedding",
    )
    norm = float(np.linalg.norm(embedding))
    require(norm > 0, "Zero CAM++ embedding")
    embedding = (embedding / norm).astype(np.float32)
    np.save(workspace / "embedding.npy", embedding, allow_pickle=False)
    voice = PiperVoice.load(
        str(workspace / "base.onnx"), config_path=str(workspace / "base.onnx.json")
    )
    names = {item.name for item in voice.session.get_inputs()}
    require(
        "speaker_embedding" in names and "speaker_embedding_mask" not in names,
        "Unexpected base inputs",
    )
    cases = []
    for key, language, text in TEXTS:
        ids = _phonemize(voice, key, language, text)
        cases.append(
            {
                "key": key,
                "text": text,
                "language": language,
                "language_id": voice.config.language_id_map[language],
                "phoneme_ids": ids,
                "speaker_embedding": embedding.tolist(),
                "prosody_features": [[0, 0, 0] for _ in ids],
            }
        )
    # Functional conditioning check, not a plausible voice or quality comparison.
    cases.append(dict(cases[0], key="ja-conditioning-repeat"))
    cases.append(
        dict(
            cases[0],
            key="ja-conditioning-negative",
            speaker_embedding=(-embedding).tolist(),
        )
    )
    write_json(workspace / "cases.json", cases)
    record = {
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "model_sha256": FILES["base.onnx"],
        "reference_revision": REFERENCE_REVISION,
        "reference_sha256": REFERENCE_SHA256,
        "reference_kind": "public synthesized legacy sample; not an original corpus recording",
        "embedding_dimension": 192,
        "embedding_norm": float(np.linalg.norm(embedding)),
        "generated_hashes": {
            name: digest(workspace / name) for name in ["embedding.npy", "cases.json"]
        },
        "scope": "six-language inference from shared Python phoneme IDs; native G2P and listening quality excluded",
    }
    if public_models:
        record["public_models"] = prepare_public(workspace)
    write_json(workspace / "inputs.json", record)
    verify_files(workspace)
    print(json.dumps(record, ensure_ascii=False))


def inspect_wav(path, sample_rate):
    import array

    with wave.open(str(path), "rb") as stream:
        require(
            stream.getnchannels() == 1 and stream.getsampwidth() == 2,
            "Expected mono PCM16 WAV",
        )
        require(stream.getframerate() == sample_rate, "Unexpected sample rate")
        frames = stream.getnframes()
        require(frames >= sample_rate // 10, "Empty or implausibly short audio")
        samples = array.array("h", stream.readframes(frames))
    if sys.byteorder != "little":
        samples.byteswap()
    require(len(samples) == frames, "Truncated audio")
    _load_wav_rules().require_audible(samples)
    return {
        "sha256": digest(path),
        "frames": frames,
        "sample_rate": sample_rate,
        "seconds": frames / sample_rate,
        "rms": math.sqrt(sum(float(x) ** 2 for x in samples) / frames) / 32768,
        "peak": max(abs(x) for x in samples) / 32768,
    }


def command(runtime, executable, workspace, output, *, model=None, config=None):
    cmd = [
        executable,
        "--model",
        str(model or workspace / "base.onnx"),
        "--config",
        str(config or workspace / "base.onnx.json"),
    ]
    if runtime == "python":
        cmd = [executable, "-m", "piper_plus", *cmd[1:]]
    if runtime == "rust":
        cmd += ["--no-warmup"]
    else:
        cmd += ["--json-input"]
    if runtime == "go":
        cmd += ["--output-dir", str(output.parent)]
    else:
        cmd += ["--output-file", str(output)]
    # Disable random noise for the paired embedding influence check, and the
    # trailing --sentence-silence: in JSON input Rust / Go / C# end each
    # utterance with it and Python / C++ do not, so the default 0.2 s made
    # three runtimes 4410 frames longer. runtime-parity-deep.yml passes 0 too.
    return cmd + [
        "--noise-scale",
        "0",
        "--noise-w",
        "0",
        "--length-scale",
        "1",
        "--sentence-silence",
        "0",
    ]


def _synthesize(runtime, executable, workspace, case, case_dir, rate, **paths):
    """Run one case; return its report entry (``wav`` is relative to ``case_dir``'s report)."""
    case_dir.mkdir(parents=True)
    output = case_dir / ("line_001.wav" if runtime == "go" else "audio.wav")
    entry = {k: v for k, v in case.items() if k not in {"key", "text", "language"}}
    completed = subprocess.run(
        command(runtime, executable, workspace, output, **paths),
        input=json.dumps(entry) + "\n",
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    (case_dir / "stdout.log").write_text(completed.stdout, encoding="utf-8")
    (case_dir / "stderr.log").write_text(completed.stderr, encoding="utf-8")
    require(
        completed.returncode == 0,
        f"{runtime}/{case['key']} failed: {completed.stderr[-2000:]}",
    )
    return output, inspect_wav(output, rate)


def run(workspace, runtime, executable):
    require(runtime != "wasm", "Use the real ORT Web WASM runner")
    record = verify_files(workspace)
    cases = json.loads((workspace / "cases.json").read_text(encoding="utf-8"))
    rate = json.loads((workspace / "base.onnx.json").read_text(encoding="utf-8"))[
        "audio"
    ]["sample_rate"]
    output_dir = workspace / runtime
    output_dir.mkdir(exist_ok=False)
    results = []
    for case in cases:
        output, stats = _synthesize(
            runtime, executable, workspace, case, output_dir / case["key"], rate
        )
        results.append(
            {
                "key": case["key"],
                "language": case["language"],
                "status": "ok",
                "wav": output.relative_to(output_dir).as_posix(),
                **stats,
            }
        )
    require(
        results[0]["sha256"] == results[-2]["sha256"],
        "Zero-noise inference was not repeatable",
    )
    require(
        results[0]["sha256"] != results[-1]["sha256"],
        "Changing the speaker embedding had no effect",
    )
    # The public models (a push to dev and a dispatch): a failed case is
    # recorded and the rest still run, so summarize can give each model and
    # check its own verdict; the job fails after the report is written.
    public = {}
    failures = []
    for name, entry in record.get("public_models", {}).items():
        folder = workspace / "public" / name
        config = folder / "model.onnx.json"
        model_rate = json.loads(config.read_text(encoding="utf-8"))["audio"][
            "sample_rate"
        ]
        model_cases = []
        for case in json.loads((folder / "cases.json").read_text(encoding="utf-8")):
            case_dir = output_dir / "public" / name / case["key"]
            try:
                output, stats = _synthesize(
                    runtime,
                    executable,
                    workspace,
                    case,
                    case_dir,
                    model_rate,
                    model=folder / "model.onnx",
                    config=config,
                )
            except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                failures.append(f"{name}/{case['key']}: {str(error)[-300:]}")
                model_cases.append(
                    {
                        "key": case["key"],
                        "status": "failed",
                        "reason": str(error)[-2000:],
                    }
                )
                continue
            model_cases.append(
                {
                    "key": case["key"],
                    "status": "ok",
                    "wav": output.relative_to(output_dir).as_posix(),
                    **stats,
                }
            )
        public[name] = {
            **{
                k: entry[k]
                for k in (
                    "repo",
                    "revision",
                    "model_sha256",
                    "config_sha256",
                    "variant",
                )
            },
            "cases": model_cases,
        }
    report = {
        **record,
        "runtime": runtime,
        "provider": "native CPU",
        "cases": results,
        "conditioning_changes_audio": True,
    }
    if public:
        report["public_models"] = public
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False))
    require(
        not failures, f"{runtime}: public model cases failed: {'; '.join(failures)}"
    )


def _model_checks():
    """{model key: (checks {name: case keys}, control or None)}."""
    base = (
        {
            "fixed_ids": [key for key, _, _ in TEXTS]
            + ["ja-conditioning-repeat", "ja-conditioning-negative"]
        },
        BASE_CONTROL,
    )
    return {
        BASE_KEY: base,
        **{
            f"public/{n}": (s["checks"], s["control"]) for n, s in PUBLIC_MODELS.items()
        },
    }


def _check_wav(path, case, runtime):
    require(case.get("wav"), f"{runtime}/{case['key']}: no WAV in the report")
    wav = path.parent / case["wav"]
    require(
        wav.is_file() and digest(wav) == case["sha256"],
        f"{runtime}/{case['key']}: {case['wav']} does not match its report",
    )
    return wav


def _verdict_detail(result):
    return "; ".join(t.detail for t in result.tiers if not t.passed) or "failed"


def _pair_entry(model, case, a, b, result):
    metrics = dict(getattr(result, "metrics", None) or {})
    return {
        "model": model,
        "case": case,
        "a": a.runtime,
        "b": b.runtime,
        "passed": result.passed,
        **metrics,
        "frames": [a.num_frames, b.num_frames],
        "sha256_equal": a.sha256 == b.sha256,
    }


def _describe(entry):
    if entry["sha256_equal"]:
        return "identical"
    if entry.get("snr_db") is not None:
        return f"SNR {entry['snr_db']:.2f} dB"
    return "identical samples" if entry.get("identical") else "passed"


def compare_evidence(evidence, contract, audio_parity):
    """The cells and pairs of ``evidence`` {(model, case): {runtime: (status, wav, reason)}}.

    The samples of one case are held only while that case is compared (a
    snapshot keeps them as Python floats).
    """
    snaps = {}

    def snap(model, case, runtime):
        key = (model, case, runtime)
        if key not in snaps:
            snaps[key] = audio_parity.snapshot(
                runtime, evidence[(model, case)][runtime][1]
            )
        return snaps[key]

    results, pairs, controls = [], [], []
    for model, (checks, control) in _model_checks().items():
        present = {
            runtime
            for (m, _), by_runtime in evidence.items()
            if m == model
            for runtime in by_runtime
        }
        if not present:
            continue
        # Per case: runtime -> (passed, detail) against the reference.
        verdicts = {}
        for case in sorted({c for cs in checks.values() for c in cs}):
            by_runtime = evidence.get((model, case), {})
            ok = [r for r in REFERENCE_ORDER if by_runtime.get(r, ("",))[0] == "ok"]
            case_verdicts = verdicts.setdefault(case, {})
            for runtime, (status, _, reason) in by_runtime.items():
                if status == "failed":
                    case_verdicts[runtime] = (False, f"{case}: failed: {reason}")
            if len(ok) < 2:
                continue
            reference = ok[0]
            passed_any = []
            for other in ok[1:]:
                a, b = snap(model, case, reference), snap(model, case, other)
                result = audio_parity.compare_pair(a, b, contract, model=model)
                entry = _pair_entry(model, case, a, b, result)
                pairs.append(entry)
                passed_any.append((result.passed, other, entry))
                case_verdicts[other] = (
                    (True, f"{case}: {other} vs {reference} {_describe(entry)}")
                    if result.passed
                    else (
                        False,
                        f"{case}: {other} vs {reference}: {_verdict_detail(result)}",
                    )
                )
            snaps.clear()
            good = [(o, e) for passed, o, e in passed_any if passed]
            case_verdicts[reference] = (
                (True, f"{case}: {reference} vs {good[0][0]} {_describe(good[0][1])}")
                if good
                else (False, f"{case}: {reference} matched no other runtime")
            )
        for runtime in sorted(present, key=REFERENCE_ORDER.index):
            statuses = [
                by_runtime[runtime]
                for (m, _), by_runtime in evidence.items()
                if m == model and runtime in by_runtime
            ]
            failed = [s for s in statuses if s[0] == "failed"]
            if failed or any(s[0] == "ok" for s in statuses):
                results.append(
                    {
                        "model": model,
                        "runtime": runtime,
                        "check": "load",
                        "result": "fail" if failed else "pass",
                        "detail": failed[0][2] if failed else "every case synthesized",
                    }
                )
            for check, cases in checks.items():
                found = [verdicts.get(case, {}).get(runtime) for case in cases]
                bad = [v for v in found if v is not None and not v[0]]
                if bad:
                    result = ("fail", "; ".join(v[1] for v in bad))
                elif found and all(v is not None for v in found):
                    result = ("pass", "; ".join(v[1] for v in found))
                else:
                    continue  # skipped, or no other runtime to compare with
                results.append(
                    {
                        "model": model,
                        "runtime": runtime,
                        "check": check,
                        "result": result[0],
                        "detail": result[1],
                    }
                )
            if control is None:
                continue
            check, case_a, case_b = control
            a_state = evidence.get((model, case_a), {}).get(runtime, ("",))
            b_state = evidence.get((model, case_b), {}).get(runtime, ("",))
            if a_state[0] != "ok" or b_state[0] != "ok":
                continue
            a, b = snap(model, case_a, runtime), snap(model, case_b, runtime)
            outcome = audio_parity.evaluate_control(
                audio_parity.compare_pair(a, b, contract, model=model)
            )
            snaps.clear()
            controls.append(
                {
                    "model": model,
                    "runtime": runtime,
                    "check": check,
                    "a": case_a,
                    "b": case_b,
                    "outcome": outcome,
                }
            )
            results.append(
                {
                    "model": model,
                    "runtime": runtime,
                    "check": check,
                    "result": "pass" if outcome == "sensitive" else "insensitive",
                    "detail": f"{case_a} vs {case_b} in {runtime}: {outcome}",
                }
            )
    return results, pairs, controls


def summarize(
    reports,
    output,
    expected=RUNTIMES,
    *,
    public_models=False,
    results=None,
    contract=None,
):
    """Check the reports of exactly ``expected`` runtimes (all six by default).

    A pull request runs only the runtimes whose files changed and passes them
    here; a push to dev runs all six, and with ``public_models`` also needs
    the pinned public models in every report. Every case is compared across
    the runtimes with audio_parity.compare_pair (frames, then sha256 or peak
    RMS + SNR); ``results`` receives the cells as onnx-compat-results/1 for
    onnx_compat_report.py, written also when a cell fails.
    """
    expected = list(expected)
    require(
        bool(expected)
        and set(expected) <= set(RUNTIMES)
        and len(set(expected)) == len(expected),
        f"Invalid runtimes selection: {expected}",
    )
    audio_parity = _load_audio_parity()
    contract = contract or audio_parity.load_contract()
    errors = []
    found = {}
    evidence = {}
    for path in reports.rglob("report.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        runtime = report["runtime"]
        require(
            runtime in expected and runtime not in found,
            "Unexpected or duplicate runtime",
        )
        require(
            report["base_revision"] == BASE_REVISION
            and report["model_sha256"] == FILES["base.onnx"],
            "Wrong model",
        )
        require(report["reference_sha256"] == REFERENCE_SHA256, "Wrong reference")
        require(
            report["embedding_dimension"] == 192
            and report["conditioning_changes_audio"],
            "Missing conditioning evidence",
        )
        require(
            [case["key"] for case in report["cases"]]
            == [key for key, _, _ in TEXTS]
            + ["ja-conditioning-repeat", "ja-conditioning-negative"],
            "Missing cases",
        )
        require(
            report["cases"][0]["sha256"] == report["cases"][-2]["sha256"],
            "Non-repeatable inference",
        )
        require(
            report["cases"][0]["sha256"] != report["cases"][-1]["sha256"],
            "Embedding had no effect",
        )
        if runtime == "wasm":
            require(
                report["provider"].startswith("ORT Web WASM"),
                "WASM provider evidence is missing",
            )
        require(
            all(isinstance(case.get("frames"), int) for case in report["cases"]),
            f"{runtime}: a case has no frames",
        )
        for case in report["cases"]:
            wav = _check_wav(path, case, runtime)
            evidence.setdefault((BASE_KEY, case["key"]), {})[runtime] = (
                "ok",
                wav,
                None,
            )
        if public_models:
            models = report.get("public_models")
            if not models:
                errors.append(f"{runtime}: no public model evidence")
                models = {}
            for name, spec in PUBLIC_MODELS.items():
                model = models.get(name)
                if model is None:
                    if models:
                        errors.append(f"{runtime}: public model {name} missing")
                    continue
                require(
                    model["revision"] == spec["revision"]
                    and model["model_sha256"] == spec["model"][1]
                    and model["config_sha256"] == spec["config"][1],
                    f"Wrong model: {name} in {runtime}",
                )
                require(
                    [case["key"] for case in model["cases"]] == public_case_keys(name),
                    f"Missing cases: {name} in {runtime}",
                )
                for case in model["cases"]:
                    status = case.get("status")
                    require(
                        status in {"ok", "failed", "skipped"},
                        f"{runtime}/{name}/{case['key']}: unknown status {status!r}",
                    )
                    wav = _check_wav(path, case, runtime) if status == "ok" else None
                    evidence.setdefault((f"public/{name}", case["key"]), {})[
                        runtime
                    ] = (status, wav, case.get("reason"))
        found[runtime] = report
    if set(found) != set(expected):
        errors.append(f"Missing runtime evidence: {sorted(set(expected) - set(found))}")
    # Same IDs, no noise, the same trims and no trailing silence: every runtime
    # writes the same number of frames, as audio-parity-contract.toml requires
    # of runtime-parity-deep.yml. The case keys are in the same order in every
    # report (checked above).
    if found:
        first = next(iter(found.values()))
        for index, case in enumerate(first["cases"]):
            frames = {name: r["cases"][index]["frames"] for name, r in found.items()}
            if len(set(frames.values())) != 1:
                errors.append(f"Frame counts differ for {case['key']}: {frames}")
    cells, pairs, controls = compare_evidence(evidence, contract, audio_parity)
    errors += [
        f"{c['model']} {c['runtime']} {c['check']}: {c['result']}: {c['detail']}"
        for c in cells
        if c["result"] != "pass"
    ]
    models = {BASE_KEY: {"sha256": FILES["base.onnx"], "revision": BASE_REVISION}}
    if public_models:
        models.update(
            {
                f"public/{name}": {
                    "sha256": spec["model"][1],
                    "revision": spec["revision"],
                }
                for name, spec in PUBLIC_MODELS.items()
            }
        )
    if results is not None:
        write_json(
            results,
            {
                "schema": "onnx-compat-results/1",
                "producer": PRODUCER,
                "runtimes_ran": [r for r in RUNTIMES if r in expected],
                "models": models,
                "results": cells,
            },
        )
    require(not errors, "; ".join(errors))
    write_json(
        output,
        {
            "base_revision": BASE_REVISION,
            "models": models,
            "runtimes": found,
            "pairs": pairs,
            "controls": controls,
            "public_models": public_models,
            "quality_approval": False,
        },
    )
    print(
        f"Verified {len(found)} runtimes and {len(models)} models; "
        "listening quality remains unapproved"
    )


def variants(workspace):
    """``<signature variant>\t<model>`` of every model prepare fetched."""
    record = json.loads((workspace / "inputs.json").read_text(encoding="utf-8"))
    lines = [f"zero-shot-multilingual-prosody\t{workspace / 'base.onnx'}"]
    for name in record.get("public_models", {}):
        model = workspace / "public" / name / "model.onnx"
        lines.append(f"{PUBLIC_MODELS[name]['variant']}\t{model}")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "summarize", "variants"])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--runtime", choices=RUNTIMES)
    parser.add_argument("--executable")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--runtimes",
        help="summarize: JSON list of the runtimes that ran (default: all six)",
    )
    parser.add_argument(
        "--public-models",
        action="store_true",
        help="prepare: also fetch the pinned public models; summarize: require them",
    )
    parser.add_argument(
        "--results",
        type=Path,
        help="summarize: write the cells as onnx-compat-results/1 here",
    )
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.workspace, public_models=args.public_models)
    elif args.mode == "variants":
        variants(args.workspace)
    elif args.mode == "run":
        require(args.runtime and args.executable, "run needs runtime and executable")
        run(args.workspace, args.runtime, args.executable)
    else:
        require(args.output is not None, "summarize needs an output")
        expected = json.loads(args.runtimes) if args.runtimes else RUNTIMES
        summarize(
            args.workspace,
            args.output,
            expected,
            public_models=args.public_models,
            results=args.results,
        )


if __name__ == "__main__":
    main()
