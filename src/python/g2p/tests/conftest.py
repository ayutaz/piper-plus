import sys

import pytest


@pytest.fixture(autouse=True)
def _clear_phonemize_cache():
    """各テスト前後に音素化キャッシュをクリア."""
    try:
        from piper_plus_g2p.japanese import clear_phonemize_cache

        clear_phonemize_cache()
    except ImportError:
        pass
    yield
    try:
        from piper_plus_g2p.japanese import clear_phonemize_cache

        clear_phonemize_cache()
    except ImportError:
        pass


def _has_pyopenjtalk():
    try:
        import pyopenjtalk_plus  # noqa: F401

        return True
    except ImportError:
        try:
            import pyopenjtalk  # noqa: F401

            return True
        except ImportError:
            return False


def _has_g2p_en():
    try:
        from piper_plus_g2p._vendor.g2p_en import G2p  # noqa: F401

        return True
    except ImportError:
        return False


def _has_pypinyin():
    try:
        import pypinyin  # noqa: F401

        return True
    except ImportError:
        return False


def _has_g2pk2():
    try:
        from piper_plus_g2p.korean import phonemize_korean

        phonemize_korean("가")
        return True
    except Exception:  # noqa: BLE001
        return False


def _ko_extra_installs_backend():
    """Whether the ``ko`` extra declares python-mecab-ko on this platform.

    python-mecab-ko ships wheels for Linux / macOS up to Python 3.12, and on
    Windows g2pk2 asks for the GPL-3.0 ``eunjeon``; see pyproject.toml.

    On macOS the file system ignores case, so mecab-python3's ``MeCab/``
    (from piper-train's train extra) lands in python-mecab-ko's ``mecab/``
    and breaks ``from mecab import MeCab``. With both installed the backend
    cannot load, so the Korean tests only run if it still works.
    """
    if sys.platform == "win32" or sys.version_info >= (3, 13):
        return False
    if sys.platform == "darwin" and _has_distribution("mecab-python3"):
        return False
    return True


def _has_distribution(name):
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        distribution(name)
    except PackageNotFoundError:
        return False
    return True


requires_ja = pytest.mark.skipif(
    not _has_pyopenjtalk(), reason="pyopenjtalk not installed"
)
requires_en = pytest.mark.skipif(not _has_g2p_en(), reason="g2p-en not installed")
requires_zh = pytest.mark.skipif(not _has_pypinyin(), reason="pypinyin not installed")


def _ko_expected():
    """Run the Korean tests: the backend is installed or must be (Issue #1077).

    Where the ko extra installs the backend, a missing backend fails the
    Korean tests instead of skipping them.
    """
    return _ko_extra_installs_backend() or _has_g2pk2()


requires_ko = pytest.mark.skipif(
    not _ko_expected(),
    reason="the ko extra installs python-mecab-ko only on Linux / macOS "
    "with Python < 3.13, and mecab-python3 shadows it on macOS",
)


def _has_piper_train():
    try:
        import piper_train  # noqa: F401

        return True
    except ImportError:
        return False


requires_piper_train = pytest.mark.skipif(
    not _has_piper_train(), reason="piper_train not installed"
)


@pytest.fixture(scope="session")
def ja_phonemizer():
    if not _has_pyopenjtalk():
        pytest.skip("pyopenjtalk not installed")
    from piper_plus_g2p import get_phonemizer

    return get_phonemizer("ja")


@pytest.fixture(scope="session")
def en_phonemizer():
    if not _has_g2p_en():
        pytest.skip("g2p-en not installed")
    from piper_plus_g2p import get_phonemizer

    return get_phonemizer("en")
