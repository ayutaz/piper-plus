# GitHub Actions キャッシュの書き込み方針

GitHub Actions のキャッシュは、リポジトリ全体で 10 GB までです。上限を超えると、
古いものから追い出されます。この文書は、どの run がキャッシュを書いてよいかの決まりと、
workflow にキャッシュを足すときの書き方をまとめます (#1099)。

## 決まり: 保存は dev だけ、PR は復元だけ

キャッシュを保存してよいのは、`github.ref == 'refs/heads/dev'` の run だけです。
dev への push と、dev で動く schedule / workflow_dispatch が当たります。
PR、tag の push、ほかのブランチでの dispatch は、復元だけをします。

- PR の ref (`refs/pull/N/merge`) で保存したキャッシュは、その PR でしか使えません。
  それでも 10 GB の枠を使うので、すべての PR が復元する dev のキャッシュを押し出していました。
  2026-12-17 の時点では、PR #1272 の uv-venv (3.7 GB) や NuGet (1 件 370〜500 MB) が、
  PR の ref に書かれていました。
- tag の ref で保存したキャッシュも、同じ tag の再実行でしか使えません。
- PR は dev のキャッシュを復元できます。そのため、key には ref / PR 番号 / run id を入れません。

`tests/scripts/test_ci_cache_write_policy.py` が、すべての workflow と composite action
についてこの決まりを検査します。キャッシュを書く action を新しく使うと、
分類されるまでこのテストが落ちます。

## アクションごとの書き方

| 書き込み元 | 書き方 |
|---|---|
| `actions/cache` | 使わない。`actions/cache/restore` (`id` を付ける) と、`if: github.ref == 'refs/heads/dev' && steps.<id>.outputs.cache-hit != 'true'` を付けた `actions/cache/save` (`key: ${{ steps.<id>.outputs.cache-primary-key }}`) に分ける。restore に `if:` があるときは、save の `if:` にも同じ条件を入れる |
| `Swatinem/rust-cache` | `save-if: ${{ github.ref == 'refs/heads/dev' }}` |
| `astral-sh/setup-uv` | `save-cache: ${{ github.ref == 'refs/heads/dev' }}` |
| `actions/setup-go` | `cache: false` にする。`./.github/actions/go-cache` の `mode: restore` を setup-go の直後に、`mode: save` を job の最後に置く |
| `actions/setup-node` | `cache:` は使わず、`package-manager-cache: false` にする。npm のキャッシュが要るなら `./.github/actions/npm-cache` を使う (置き方は go-cache と同じ) |
| `actions/setup-python` / `setup-java` / `setup-dotnet` | `cache:` は使わない。要るなら `actions/cache/restore` と `actions/cache/save` で扱う |
| `docker/build-push-action` の `cache-to` | `${{ github.ref == 'refs/heads/dev' && '<spec>' \|\| '' }}`。`cache-from` はそのまま |
| `docker/setup-qemu-action` | `cache-image: false` |
| `aquasecurity/trivy-action` | `cache: 'false'` と `cache-dir` を指定し、DB を日付 key の restore と dev 限定の save で扱う |
| `golangci/golangci-lint-action` | `skip-save-cache: ${{ github.ref != 'refs/heads/dev' }}` |
| `gradle/actions/setup-gradle` | 既定のまま (既定ブランチ = dev でだけ書く) |

`gitleaks/gitleaks-action` は gitleaks の binary (約 6 MB) をキャッシュし、
止める入力がありません。key が版で決まるので、dev に entry があれば PR は書きません。
このため、例外として扱います。

## docker の build キャッシュ

`docker-build.yml` では、C++ 系の image (`build-cpp-dev`、`build-cpp-inference-*`、
cpp distroless) だけが、dev で `mode=max` の build キャッシュを書きます。
Python 系の image (python-inference、python-inference-cpu、webui、wyoming、
python-train、Python 系 distroless) には build キャッシュを使いません。

- Python 系の Dockerfile は、重い `uv pip install` を `COPY src/python/` の後に置いています。
  `src/python/**` が変わるたびに、その層が作り直されます。
- 2026-12 の dev の連続 5 run では、Python 系のキャッシュから再利用された step はありませんでした。
  一方、export には 1 run あたり 30 分以上かかりました (python-train は 1 回で 4.2 GB)。
- 依存のインストールを `COPY src/python/` より前に置くように Dockerfile を並べ替えれば、
  Python 系にもキャッシュを戻せます。

`trivy-container-scan.yml` と `docker-test.yml` は、同じ Dockerfile を build する
`docker-build.yml` の scope を読むだけで、書きません。
