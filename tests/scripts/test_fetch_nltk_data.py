"""scripts/fetch_nltk_data.py: pinned NLTK data for the English G2P (#1076).

The English G2P reads cmudict and the perceptron POS tagger from NLTK data.
``nltk.download`` takes whatever the gh-pages branch of nltk/nltk_data holds
today, so the script fetches from a fixed commit and checks each zip's sha256
before it unpacks anything. These tests use no network: the download step is
replaced with local zips.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import re
import sys
import zipfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "fetch_nltk_data.py"

_spec = importlib.util.spec_from_file_location("fetch_nltk_data", SCRIPT)
assert _spec and _spec.loader
fetch = importlib.util.module_from_spec(_spec)
sys.modules["fetch_nltk_data"] = fetch
_spec.loader.exec_module(fetch)


# ---------------------------------------------------------------- the pins


def test_pins_the_three_packages_the_english_g2p_reads():
    assert set(fetch.PACKAGES) == {
        "corpora/cmudict",
        # vendored g2p_en checks for this zip at import time
        "taggers/averaged_perceptron_tagger",
        # nltk >= 3.9 pos_tag loads this one
        "taggers/averaged_perceptron_tagger_eng",
    }


def test_every_url_names_a_commit_not_a_branch():
    assert re.fullmatch(r"[0-9a-f]{40}", fetch.NLTK_DATA_COMMIT)
    for path, package in fetch.PACKAGES.items():
        assert package.url == (
            "https://raw.githubusercontent.com/nltk/nltk_data/"
            f"{fetch.NLTK_DATA_COMMIT}/packages/{path}.zip"
        )
        ref = package.url.split("/")[5]
        assert re.fullmatch(r"[0-9a-f]{40}", ref), package.url
        assert "gh-pages" not in package.url


def test_every_pin_has_a_sha256_and_a_size():
    for path, package in fetch.PACKAGES.items():
        assert re.fullmatch(r"[0-9a-f]{64}", package.sha256), path
        assert package.size > 0, path


# --------------------------------------------------------- fake downloads


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _fake_source(monkeypatch, archives: dict[str, bytes], *, pinned=None):
    """Pin ``archives`` (path -> zip bytes) and serve them instead of the network.

    ``pinned`` overrides the bytes the pins are computed from, to make a
    mismatch. Returns the list of URLs fetched.
    """
    pinned = archives if pinned is None else pinned
    packages = {
        path: fetch.Package(
            url=f"https://example.invalid/{path}.zip",
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
        )
        for path, data in pinned.items()
    }
    by_url = {packages[path].url: data for path, data in archives.items()}
    fetched: list[str] = []

    def fake_fetch_once(url: str, target: Path) -> None:
        fetched.append(url)
        target.write_bytes(by_url[url])

    monkeypatch.setattr(fetch, "PACKAGES", packages)
    monkeypatch.setattr(fetch, "_fetch_once", fake_fetch_once)
    monkeypatch.setattr(fetch.time, "sleep", lambda _seconds: None)
    return fetched


def _archives() -> dict[str, bytes]:
    return {
        "corpora/cmudict": _zip_bytes(
            {"cmudict/cmudict": b"READ  R EH1 D\n", "cmudict/README": b"cmu\n"}
        ),
        "taggers/averaged_perceptron_tagger_eng": _zip_bytes(
            {"averaged_perceptron_tagger_eng/weights.json": b"{}"}
        ),
    }


# ----------------------------------------------------------------- behaviour


def test_matching_sha256_leaves_zip_and_unpacked_files(monkeypatch, tmp_path):
    archives = _archives()
    _fake_source(monkeypatch, archives)

    assert fetch.main(["--dest", str(tmp_path)]) == 0

    for path, data in archives.items():
        assert (tmp_path / f"{path}.zip").read_bytes() == data
    assert (tmp_path / "corpora/cmudict/cmudict").read_bytes() == b"READ  R EH1 D\n"
    assert (tmp_path / "corpora/cmudict/README").is_file()
    assert (
        tmp_path / "taggers/averaged_perceptron_tagger_eng/weights.json"
    ).read_bytes() == b"{}"
    assert not list(tmp_path.rglob("*.part"))


def test_sha256_mismatch_exits_1_and_unpacks_nothing(monkeypatch, tmp_path, capsys):
    archives = _archives()
    pinned = dict(archives)
    pinned["taggers/averaged_perceptron_tagger_eng"] = _zip_bytes(
        {"averaged_perceptron_tagger_eng/weights.json": b"other"}
    )
    _fake_source(monkeypatch, archives, pinned=pinned)

    assert fetch.main(["--dest", str(tmp_path)]) == 1

    err = capsys.readouterr().err
    assert "::error::" in err
    assert "taggers/averaged_perceptron_tagger_eng" in err
    # Not even the package whose hash matched is unpacked.
    assert not (tmp_path / "corpora/cmudict").exists()
    assert not (tmp_path / "taggers/averaged_perceptron_tagger_eng").exists()
    assert not (tmp_path / "taggers/averaged_perceptron_tagger_eng.zip").exists()
    assert not list(tmp_path.rglob("*.part"))


def test_member_outside_dest_is_refused(monkeypatch, tmp_path, capsys):
    dest = tmp_path / "nltk_data"
    archives = {
        "corpora/cmudict": _zip_bytes(
            {"cmudict/cmudict": b"x", "../../escaped.txt": b"pwned"}
        ),
    }
    _fake_source(monkeypatch, archives)

    assert fetch.main(["--dest", str(dest)]) == 1

    assert "::error::" in capsys.readouterr().err
    assert not (tmp_path / "escaped.txt").exists()
    assert not (dest / "escaped.txt").exists()
    assert not (dest / "corpora/cmudict").exists()


def test_absolute_member_is_refused(monkeypatch, tmp_path):
    target = tmp_path / "abs.txt"
    archives = {"corpora/cmudict": _zip_bytes({str(target): b"pwned"})}
    _fake_source(monkeypatch, archives)

    assert fetch.main(["--dest", str(tmp_path / "d")]) == 1
    assert not target.exists()
    assert not (tmp_path / "d/corpora/cmudict").exists()


def test_verified_zip_already_in_dest_is_not_downloaded_again(monkeypatch, tmp_path):
    archives = _archives()
    fetched = _fake_source(monkeypatch, archives)
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora/cmudict.zip").write_bytes(archives["corpora/cmudict"])

    assert fetch.main(["--dest", str(tmp_path)]) == 0

    assert fetched == [fetch.PACKAGES["taggers/averaged_perceptron_tagger_eng"].url]
    # Still unpacked.
    assert (tmp_path / "corpora/cmudict/cmudict").is_file()


def test_stale_zip_in_dest_is_replaced(monkeypatch, tmp_path):
    archives = _archives()
    fetched = _fake_source(monkeypatch, archives)
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora/cmudict.zip").write_bytes(b"old")

    assert fetch.main(["--dest", str(tmp_path)]) == 0

    assert fetch.PACKAGES["corpora/cmudict"].url in fetched
    assert (tmp_path / "corpora/cmudict.zip").read_bytes() == archives[
        "corpora/cmudict"
    ]


def test_transient_error_is_retried(monkeypatch, tmp_path):
    archives = {"corpora/cmudict": _archives()["corpora/cmudict"]}
    _fake_source(monkeypatch, archives)
    served = fetch._fetch_once
    calls = []

    def flaky(url: str, target: Path) -> None:
        calls.append(url)
        if len(calls) == 1:
            raise OSError("connection reset")
        served(url, target)

    monkeypatch.setattr(fetch, "_fetch_once", flaky)

    assert fetch.main(["--dest", str(tmp_path)]) == 0
    assert len(calls) == 2


def test_gives_up_after_the_retries(monkeypatch, tmp_path, capsys):
    archives = {"corpora/cmudict": _archives()["corpora/cmudict"]}
    _fake_source(monkeypatch, archives)
    calls = []

    def down(url: str, target: Path) -> None:
        calls.append(url)
        raise OSError("unreachable")

    monkeypatch.setattr(fetch, "_fetch_once", down)

    assert fetch.main(["--dest", str(tmp_path)]) == 1
    assert len(calls) == fetch.ATTEMPTS
    assert "::error::" in capsys.readouterr().err
    assert not (tmp_path / "corpora/cmudict").exists()


def test_waits_grow_to_a_cap_across_a_503_spell(monkeypatch, tmp_path):
    """raw.githubusercontent.com answered 503 for longer than the old 15 s."""
    archives = {"corpora/cmudict": _archives()["corpora/cmudict"]}
    _fake_source(monkeypatch, archives)
    waits: list[float] = []
    monkeypatch.setattr(fetch.time, "sleep", waits.append)

    def down(url: str, target: Path) -> None:
        raise fetch.urllib.error.HTTPError(url, 503, "Backend.max_conn reached", {}, None)

    monkeypatch.setattr(fetch, "_fetch_once", down)

    assert fetch.main(["--dest", str(tmp_path)]) == 1
    assert fetch.ATTEMPTS >= 6
    assert waits == [5, 10, 20, 40, 60][: fetch.ATTEMPTS - 1]


def test_dest_is_required():
    with pytest.raises(SystemExit) as excinfo:
        fetch.main([])
    assert excinfo.value.code == 2
