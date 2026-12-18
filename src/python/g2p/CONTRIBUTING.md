# Contributing to piper-plus-g2p

## Development Setup

```bash
cd src/python/g2p
uv sync --extra all --extra dev
uv run pytest                    # run the full test suite
uv run ruff check piper_plus_g2p/    # lint
uv run mypy piper_plus_g2p/          # type-check
```

## Phonemizer Data Flow

Language phonemizers turn text into IPA token strings and aligned optional
prosody data. The shared `PiperEncoder` later maps those tokens to model IDs;
language modules should not add BOS/EOS, padding, or PUA encoding themselves.
If a change affects pronunciation in other runtimes, update their matching
implementation and shared golden tests as well.

## Golden Fixtures and Upstream Data

The other runtimes compare their output with goldens and dictionaries built
from this package: `tests/fixtures/g2p/phoneme_test_cases_golden.json`, the
`{es,fr,pt,sv}_golden.json` files, the pinyin dictionaries, the English number
reading fixture, and `cmudict_data.json`. The `golden` job of
`.github/workflows/g2p-python-ci.yml` rebuilds all of them and fails on any
difference. It runs on Linux with Python 3.12 and reads two pinned sources:

- the package versions in `src/python/g2p/uv.lock`. `scripts/check_g2p_lock_sync.py`
  keeps pypinyin, nltk, inflect, g2pk2, jamo and mecab-ko at the same versions
  in the root `uv.lock`;
- the NLTK data (cmudict and the POS taggers) from a fixed nltk_data commit,
  checked by sha256 in `scripts/fetch_nltk_data.py`.

To reproduce the job locally:

```bash
cd src/python/g2p && uv sync --locked --extra all --python 3.12 && cd ../../..
python scripts/fetch_nltk_data.py --dest /tmp/nltk_data
export NLTK_DATA=/tmp/nltk_data
uv run --project src/python/g2p --no-sync python tools/generate_g2p_golden.py
```

`.github/workflows/g2p-upstream-drift.yml` runs the same checks every week with
the newest releases and today's NLTK data. When it fails, bump the version in
both lock files (or the commit and sha256 in `fetch_nltk_data.py`) and
regenerate the goldens and dictionaries in the same pull request.

## How to Add a New Language

1. **Create `piper_plus_g2p/<lang>.py`** -- subclass `Phonemizer` (from `piper_plus_g2p.base`).
2. **Implement `phonemize_with_prosody()`** -- return `(tokens, prosody)` where
   `tokens` is a list of IPA strings and `prosody` is a list of `ProsodyInfo | None`.
3. **Create `tests/test_<lang>.py`** with at least 4 tests: basic phonemization,
   prosody values, empty input, and edge cases. If the language needs an optional
   dependency, add a `requires_<lang>` skip marker in `tests/conftest.py`.
4. **Update `pyproject.toml`** -- add the language code under
   `[project.optional-dependencies]` and include any new dependency in the `all` extra.
5. **Register the phonemizer** -- add a `(code, module, class)` tuple to
   `_LANGUAGE_TABLE` in `piper_plus_g2p/registry.py`, then open a PR.

## Plugin System (entry_points)

External packages can register phonemizers without modifying this repo.
In your package's `pyproject.toml`:

```toml
[project.entry-points."piper_plus_g2p.phonemizers"]
xx = "my_package:MyPhonemizer"
```

The registry discovers these at import time via `importlib.metadata.entry_points`.

## Code Style

- **Formatter/linter**: ruff (line-length 88, target Python 3.11).
- **Type checking**: mypy with `ignore_missing_imports = true`.
- Keep each language module self-contained; shared utilities go in `base.py`.

## Testing

- Framework: **pytest**
- Skip markers: `requires_ja`, `requires_en`, `requires_zh`, `requires_ko`, and
  `requires_piper_train` (defined in `tests/conftest.py`) for tests that need
  optional dependencies.
- The package test matrix runs on 3 OS (Linux, macOS, Windows) x 3 Python
  versions (3.11, 3.12, and 3.13) in `.github/workflows/python-tests.yml`.

## Pull Requests

- One language per PR when possible.
- Include before/after phonemization examples in the PR description.
- All CI checks must pass before merge.
