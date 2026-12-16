"""Run the Pages dictionary staging script offline (#1224).

``src/wasm/openjtalk-web/prepare-dictionary.sh`` downloads the pinned
pyopenjtalk-plus sdist and writes ``dict/``, ``dict.tar.gz`` and
``assets.json`` into ``ASSETS_DIR``. Here ``curl`` and the hash tools are
replaced on ``PATH`` so the script runs against a small synthetic sdist with
the post9 layout; the checks are on what it writes.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "src/wasm/openjtalk-web/prepare-dictionary.sh"
SOURCE = SCRIPT.read_text(encoding="utf-8")
VERSION = re.search(r'^DICT_VERSION="([^"]+)"$', SOURCE, re.M).group(1)
URL = re.search(r'^DICT_URL="([^"]+)"$', SOURCE, re.M).group(1)
SHA256 = re.search(r'^DICT_SHA256="([0-9a-f]{64})"$', SOURCE, re.M).group(1)
DICT_FILES = [
    "char.bin",
    "matrix.bin",
    "sys.dic",
    "unk.dic",
    "left-id.def",
    "pos-id.def",
    "rewrite.def",
    "right-id.def",
]

# On Windows ``bash`` on PATH can be the System32 WSL shim, and the fake tools
# rely on shebang scripts on a POSIX PATH. The script itself only runs on the
# Linux Pages job, so this check is POSIX-only like test_dev_change_scope.py.
pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="prepare-dictionary.sh is run by a POSIX shell",
)


def _synthetic_sdist(path: Path) -> None:
    sdist_root = f"pyopenjtalk_plus-{VERSION}"
    members = {f"{sdist_root}/PKG-INFO": b"Name: pyopenjtalk-plus\n"}
    members[f"{sdist_root}/lib/open_jtalk/src/mecab/src/mecab.cpp"] = b"// source\n"
    for name in [*DICT_FILES, "COPYING"]:
        members[f"{sdist_root}/pyopenjtalk/dictionary/{name}"] = f"post9:{name}".encode()
    with tarfile.open(path, "w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


def _write_tool(bin_dir: Path, name: str, body: str) -> None:
    tool = bin_dir / name
    tool.write_text("#!/bin/bash\n" + body, encoding="utf-8")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    sdist = tmp_path / "sdist.tar.gz"
    _synthetic_sdist(sdist)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # curl: copy the synthetic sdist to the -o target, and record the URL.
    _write_tool(
        bin_dir,
        "curl",
        'out=""; url=""\n'
        'while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2;; '
        "--retry|--connect-timeout) shift 2;; -*) shift;; *) url=\"$1\"; shift;; esac; done\n"
        f'printf "%s" "$url" > "{tmp_path}/curl-url"\n'
        f'cp "{sdist}" "$out"\n',
    )
    # Hash tools: report the pinned hash so the synthetic archive is accepted.
    for name in ("sha256sum", "shasum"):
        _write_tool(bin_dir, name, f'echo "{SHA256}  $(eval echo \\${{$#}})"\n')
    assets = tmp_path / "assets"
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "ASSETS_DIR": str(assets)}
    subprocess.run(["bash", str(SCRIPT)], check=True, env=env, capture_output=True, text=True)
    assert (tmp_path / "curl-url").read_text(encoding="utf-8") == URL
    return assets


def test_assets_json_names_the_post9_source_and_hash(staged: Path) -> None:
    meta = json.loads((staged / "assets.json").read_text(encoding="utf-8"))["dictionary"]
    assert meta["version"] == f"pyopenjtalk-plus-{VERSION}"
    assert meta["source_url"] == URL
    assert meta["source_sha256"] == SHA256
    assert meta["archive_root"] == f"pyopenjtalk_plus-{VERSION}"
    assert meta["files"] == DICT_FILES


def test_dict_tar_gz_holds_only_the_dictionary_under_a_post9_root(staged: Path) -> None:
    with tarfile.open(staged / "dict.tar.gz") as archive:
        names = sorted(m.name for m in archive.getmembers() if m.isfile())
    root = f"pyopenjtalk_plus-{VERSION}"
    assert names == sorted(f"{root}/{name}" for name in [*DICT_FILES, "COPYING"])


def test_dict_directory_holds_the_post9_members(staged: Path) -> None:
    for name in [*DICT_FILES, "COPYING"]:
        assert (staged / "dict" / name).read_bytes() == f"post9:{name}".encode()
