# Cross-runtime audio parity fixtures

## phoneme_ids.jsonl

`docs/spec/audio-parity-contract.toml` の cross-runtime audio parity gate
(`scripts/audio_parity.py` + `.github/workflows/runtime-parity-deep.yml`) で
6 runtime (Python / Rust / Go / C# / C++ / WASM) に同一の入力を渡すための
canonical fixture。 G2P をバイパスして phoneme IDs を直接渡すので、 G2P
実装差 (loanword / SSML / 短文戦略 etc.) の影響を切り離して decoder /
後処理側の差分だけを計測できる。

1 行 1 utterance の JSONL。 各 field は `JsonlUtterance` 契約
(`src/rust/piper-core/src/input.rs` を canonical とし、各 parity runtime CLI
もこれに揃える):

| field | 型 | 役割 |
|-------|-----|------|
| `phoneme_ids` | `list[int]` | 必須。 BOS=1 / EOS=2 / PAD=0、 残りは model `phoneme_id_map` の整数 |
| `speaker_id` | `int?` | optional。 single-speaker model では省略 |
| `language_id` | `int?` | optional。 multilingual model では必須 (ja=0, en=1, zh=2, es=3, fr=4, pt=5) |
| `output_file` | `string?` | optional。 runtime が出力 WAV path を line ごとに上書きしたい場合 |
| `prosody_features` | `list?` | optional。 `phoneme_ids` と同じ数の要素。 各要素は `{"a1","a2","a3"}`・`[a1, a2, a3]`・`null` (= 0) のどれでもよい (`docs/spec/inference-input-contract.toml` `[prosody_features.jsonl]`) |

## 既存 fixture: `あいうえお` (ja)

`phoneme_ids.jsonl` は各 runtime の CLI smoke test が使う (Rust の
`test_cli_smoke.rs` など)。 parity の比較には使わない。

`[1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2]` は `test/models/multilingual-test-medium.onnx`
の `phoneme_id_map` で `^ a _ i _ u _ e _ o _ $` に相当する 12-ID 列。
BOS の直後に PAD が無い、 Issue #1068 より前の Python ランタイムの並べ方で、
学習側の並べ方 (`BOS, PAD, (id, PAD)..., EOS`) とは違う。 G2P を通さずに
渡す smoke 用の入力で、 同じ列を Rust / C++ / Python などのテストが
byte 単位で持っているため、 並べ方の変更は横断の golden (#1066) で行う。

## prosody_phoneme_ids.jsonl (JSONL の prosody_features、 #1086)

`phoneme_ids.jsonl` と同じ 12 ID の「あいうえお」に `prosody_features` を
付けた 3 行。 1 行目はオブジェクト形式、 2 行目は配列形式、 3 行目は
オブジェクト・配列・`null` を混ぜた形で、 どれも同じ (12, 3) の行列になる
(母音の位置に `[k, k+1, 5-k]`、 ほかは 0)。 各ランタイムの CLI テストは
`test/models/multilingual-test-medium.onnx` に noise 0 で流し、 3 行の音声が
byte 一致し、 同じ ID を prosody なしで流した音声とは違うことを確かめる。
パーサーのケース (エラーを含む) は `tests/fixtures/phoneme_input/jsonl_prosody_cases.json`。

## deterministic_phoneme_ids.jsonl (runtime-parity-deep の入力)

`runtime-parity-deep.yml` が 6 runtime に渡す fixture。「こんにちは、今日は
いい天気ですね。」(ja、 `language_id = 0`) の 70 ID で、 学習側の前処理
(`_post_process_ids`、 `BOS, PAD, (id, PAD)..., EOS`) が書く列と同じ
(`src/python/tests/test_runtime_phoneme_ids_parity.py` で確かめている)。
Issue #1068 より前は、 BOS の直後に PAD が無く、 読点のポーズの後に PAD が
重なる、 当時の Python ランタイムの列だった。 短文対策の padding
(`docs/spec/short-text-contract.toml` の `min_phoneme_ids = 15`) がかからない
長さにしてある。 12 ID の `phoneme_ids.jsonl` では padding と、 その trim の
runtime 差が decoder の差に混ざっていた。

各 runtime は `noise_scale = noise_w = 0`、 `length_scale = 1`、 sentence
silence 0 で合成する (既定の noise は runtime ごとに乱数を引くので一致しない)。
期待するフレーム数は 46,080 (EOS 領域の trim 後。 Issue #1068 より前の列では 46,592)。 判定は
`docs/spec/audio-parity-contract.toml` を参照。

## zero_shot_phoneme_ids.jsonl + test_speaker.npy

Zero-shot TTS (v7 multi-6lang) の speaker-embedding 入力契約を検証する
fixture。`speaker_id` の代わりに `speaker_embedding` (192-dim float32、L2
正規化済み) を渡す形式を Python 側の parity fixture test が検証する。
`runtime-parity-deep.yml` の音声比較ジョブは `deterministic_phoneme_ids.jsonl` を使用し、
この zero-shot fixture を全 runtime に配布するジョブではない。

| field | 型 | 役割 |
|-------|-----|------|
| `phoneme_ids` | `list[int]` | 上記 contract と同じ |
| `language_id` | `int` | multilingual 必須 |
| `speaker_embedding` | `list[float]` (192) | CAM++ 出力相当、L2 正規化 (`‖v‖₂ = 1`) |

`test_speaker.npy` は決定論的 (`np.random.default_rng(seed=42)` → L2 正規化) で
生成された 192-dim float32 ベクトル。 実モデルに対する音声品質は保証せず、
あくまで decoder 入力に同じ tensor 形状を渡せるかを検査する shape / dtype
canonical fixture。`src/python_run/tests/test_zero_shot_parity_fixture.py` が
`test/models/zero-shot-test.onnx` と組み合わせて読み込み、
`scripts/audio_parity.py` の `--speaker-embedding` オプションは別途 contract
validation に使える。

## onnx_compat_cases.json (#1442 のモデル種別 × ランタイムの比較)

`docs/spec/onnx-compat-matrix.toml` のセル (モデル × ランタイム × 検査) に結果を出す全ケース。
`scripts/build_onnx_compat_cases.py` が作る (手で編集しない。`--check` で drift を検査し、
`tests/scripts/test_build_onnx_compat_cases.py` が CI で回す)。各ランタイムは
`scripts/onnx_parity_driver.py` (Python / Rust / Go / C# / C++) と
`src/wasm/openjtalk-web/scripts/onnx-parity-runtime.mjs` (WASM) で全ケースを合成し、
`scripts/onnx_compat_report.py` が `scripts/audio_parity.py` の判定でセルを決める。

| group | モデル | 中身 | 検査 |
|---|---|---|---|
| lang | multilingual-test-medium | 6 言語 × 1 文の固定 ID (ja は `deterministic_phoneme_ids.jsonl` と同じ 70 ID) | fixed_ids |
| short | 同上 | 「はい」の 13 ID (短文対策の padding と trim が動く) | short |
| prosody | 同上 | ja + A1/A2/A3 (学習側の値) | prosody |
| length | 同上 | ja、`length_scale = 1.3` | length |
| kinds | `tests/fixtures/onnx_io_kinds/` の音声を返すモデル | `cases.json` の feed の scenario ごと。ID は BOS + 内側の 7 ID × 3 + EOS (padding を避ける) | load / fixed_ids / speaker |
| zero-shot | `test/models/zero-shot-test.onnx` | `test_speaker.npy` とその符号反転 | fixed_ids / speaker |
| streaming | multilingual-test-medium | lang の ja / en を `--streaming` で (同じランタイムの batch と比べる) | streaming |
| cache | 同上 | ja を `PIPER_PLUS_DISABLE_CACHE` なしで 2 回 (2 回目を使う) | cache |
| e2e | 同上 | `manifest.json` の `*-long-001` を `--text` / `--language` で。timing も書く | e2e / timing |

- phoneme_ids と prosody は学習側の手順 (`piper_train.preprocess`: `MultilingualPhonemizer.phonemize_with_prosody`、
  EOS の印を外して最後を EOS に、`PiperEncoder.encode_with_prosody`) で作る。ランタイムの出力は写さない。
- 全ケース `noise_scale = noise_w = 0`、`sentence_silence = 0`。既定の noise は乱数で、同じランタイムの 2 回でも SNR 0.19 dB になる。
- `controls` は検出力の対照: 条件の入力 (lid / sid / speaker_embedding / prosody) だけを変えた 2 ケース。
  `expect = "differs"` は対が不合格になるはず (なれば入力の欠落を検出できる)。`"identical"` はそのモデルが
  入力に反応しない (multilingual-test-medium と kinds/multilingual-prosody の lid) ことを示し、matrix のセルは n/a。
