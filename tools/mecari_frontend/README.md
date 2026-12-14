# Mecari を日本語の前処理として試す（実験）

Google の読み・アクセント推定ライブラリ [Mecari](https://github.com/google/mecari) の出力を、piper-plus の日本語の前処理（OpenJTalk）の代わりに使う実験です。正式な機能ではありません。

## しくみ

1. Mecari（公開の WASM 版）を Node で常駐させ、文ごとに読みとアクセントを受け取ります（`backend.py`、`mecari_server.js`）。
2. Mecari の出力を、OpenJTalk と同じ形のラベル（音素と `/A:a1+a2+a3/`）に直します（`kana.py`、`labels.py`）。
3. そのラベルを `piper_plus_g2p.japanese.labels_to_tokens` に通します。OpenJTalk 版と同じ関数を通すので、記号の付け方と A1/A2/A3 の作り方は OpenJTalk 版とまったく同じです。
4. `use_mecari_for_ja(backend)` で、レジストリの `"ja"` を Mecari 版に差し替えます。多言語モデル（`MultilingualPhonemizer`）の経路にも反映されます。

Mecari は母音の無声化を出力しません。そこで、2 つの方式を用意しました。

- `devoice="none"`：無声化しない
- `devoice="rules"`：簡単な規則で無声化する

## 実行

Node と `../mecari-eval/assets/{wasm,models}` が必要です。場所は `MECARI_WASM_DIR` と `MECARI_MODELS_DIR` で変えられます。

```bash
uv run pytest tools/mecari_frontend/tests -q --no-cov   # pytest.ini のカバレッジ設定のため --no-cov が必要

# 比較 1：JSUT の人手ラベルに対する正確さ
PYTHONPATH=tools uv run python -m mecari_frontend.compare_jsut \
  --data ../mecari-eval/data/jsut5000.jsonl \
  --jsut-label ../mecari-eval/data/external/jsut-label \
  --out ../mecari-eval/results/piper_frontend/jsut_compare.json

# 比較 2：既存のモデルのまま、前処理だけを差し替えて合成する
PYTHONPATH=tools uv run python -m mecari_frontend.select_texts --mecari-eval ../mecari-eval \
  --out ../mecari-eval/results/piper_frontend/texts.jsonl
PYTHONPATH=tools uv run python -m mecari_frontend.synthesize_ab --model tsukuyomi \
  --frontend mecari --devoice rules --texts ../mecari-eval/results/piper_frontend/texts.jsonl \
  --out ../mecari-eval/results/piper_frontend/ab/tsukuyomi/mecari-rules
PYTHONPATH=tools uv run python -m mecari_frontend.build_listening_page \
  --root ../mecari-eval/results/piper_frontend/ab --texts ../mecari-eval/results/piper_frontend/texts.jsonl
```

## 結果（2026-12-14、Mecari `models-20261212` の `mecari_prons_pitch`、pyopenjtalk-plus 0.4.1）

### 比較 1：JSUT BASIC5000（5000 文）、正解は jsut-label の人手ラベル

| 方式 | 音素の完全一致 | 音素誤り率 | `[` F1 | `]` F1 | `_` F1 | `#` F1（参考） | A1/A2/A3 一致 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenJTalk | 80.5% | 1.11% | 0.915 | 0.778 | 0.942 | 0.273 | 64.6% |
| Mecari | **93.2%** | **0.31%** | **0.987** | **0.965** | **0.945** | 0.753 | **94.4%** |

- `devoice="none"` と `"rules"` は、この表では同じ値になります。jsut-label には無声化の印が無いので、無声化は比べる前にそろえているためです。
- 無声化の規則が OpenJTalk の無声化とどれだけ合うかは、P 0.904、R 0.914、F1 0.909 でした。
- 注意：Mecari の学習データは公開されておらず、JSUT が学習に含まれていた可能性は否定できません。

### 比較 2：既存のモデルで合成（81 文、`noise_scale=1e-3`、`noise_scale_w=0`）の UTMOS の平均

| モデル | OpenJTalk | Mecari（無声化なし） | Mecari（無声化の規則あり） |
|---|---:|---:|---:|
| tsukuyomi（6 言語） | 2.170 | 2.170 | **2.189** |
| css10-ja（6 言語） | **3.262** | 3.161 | 3.198 |

- UTMOS は音声の自然さを推定する指標で、読みやアクセントが正しいかは測れません。差はどちらのモデルでも小さく、方向もそろっていません。判断は聞き比べで行います（`ab/index.html`）。
- どちらのモデルでも、無声化の規則ありのほうが無声化なしよりわずかに高くなりました。

## 既知の問題・注意

- **`#` の挿入条件（もとからある不具合）:** `japanese.py` で `#` を付ける条件が `(a2 == a3) and (a2_next == 1)` になっています。A3 は句末から数えた位置なので、`#` は 1 モーラの句の後にしか付きません。既存モデルはこの挙動で学習されているので、この実験でも同じ関数を通して挙動をそろえ、直していません。
- **かなを含まない文:** 「2025年7月17日木曜日。」のように、かなを 1 文字も含まない文は、6 言語モデルでは言語判定で中国語になり、どちらの前処理でも中国語で合成されます（piper-plus にもとからある挙動）。聞き比べでは `eval-018` が該当します。
- **Python ランタイムの `PiperVoice`:** `prosody_features` を常に 0 にして渡しています（`src/python_run/piper_plus/voice.py`）。このスクリプトは、実際の値を渡す `piper_plus.api.api.PiperPlus` を使っています。
- **句読点の読み無し:** Mecari が「、」などの句読点を読み無し（`∅`）として出した場合は、ポーズとして扱います。JSUT の正解ラベルでは、278 文中 277 文でそこにポーズがありました。
- **残している軽微な点:**
  - バックエンドがタイムアウトした後もプロセスが動き続ける
  - 知らないかな（ヷ など）が入ると例外になり、文ごとの例外処理が無い
  - 評価指標で、置き換わった音素の直後の記号が二重に減点される
