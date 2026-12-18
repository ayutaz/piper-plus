"""Tests for scripts/check_test_skip_reason.py (Issue #1060 item 18)."""

from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_test_skip_reason.py"


def _module():
    spec = importlib.util.spec_from_file_location("check_test_skip_reason", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


m = _module()


def _violations(tmp_path: Path, source: str) -> list[tuple[int, str]]:
    test_dir = tmp_path / "tests"
    test_dir.mkdir(exist_ok=True)
    path = test_dir / "test_sample.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return m._check_file(path)


# --- Patterns from the module docstring (and their neighbours) --------------

PASSING_BASELINE = {
    "skip-positional": """
        import pytest
        def test_a():
            pytest.skip("foo")
    """,
    "skip-kwarg": """
        import pytest
        def test_a():
            pytest.skip(reason="bar")
    """,
    "skip-fstring": """
        import pytest
        def test_a():
            pytest.skip(f"missing {name}")
    """,
    "mark-skip-reason": """
        import pytest
        @pytest.mark.skip(reason="waiting on #1")
        def test_a():
            pass
    """,
    "mark-skip-positional": """
        import pytest
        @pytest.mark.skip("waiting on #1")
        def test_a():
            pass
    """,
    "mark-skipif-reason": """
        import sys
        import pytest
        @pytest.mark.skipif(sys.platform == "win32", reason="posix only")
        def test_a():
            pass
    """,
    "pytestmark-skipif-reason": """
        import pytest
        pytestmark = pytest.mark.skipif(True, reason="optional dep")
    """,
    "class-decorator-reason": """
        import pytest
        @pytest.mark.skip(reason="slow")
        class TestA:
            pass
    """,
    "unrelated-mark": """
        import pytest
        pytestmark = [pytest.mark.unit, pytest.mark.slow]
        @pytest.mark.parametrize("x", [1])
        def test_a(x):
            pass
    """,
    "skip-exception-reference": """
        import pytest
        def test_a():
            with pytest.raises(pytest.skip.Exception):
                pytest.skip("x")
    """,
}

FAILING_BASELINE = {
    "mark-skip-empty-call": """
        import pytest
        @pytest.mark.skip()
        def test_a():
            pass
    """,
    "mark-skip-bare": """
        import pytest
        @pytest.mark.skip
        def test_a():
            pass
    """,
    "mark-skipif-no-reason": """
        import pytest
        @pytest.mark.skipif(True)
        def test_a():
            pass
    """,
    "mark-skipif-empty-reason": """
        import pytest
        @pytest.mark.skipif(True, reason="  ")
        def test_a():
            pass
    """,
    "skip-empty": """
        import pytest
        def test_a():
            pytest.skip()
    """,
    "skip-empty-literal": """
        import pytest
        def test_a():
            pytest.skip("")
    """,
    "pytestmark-bare": """
        import pytest
        pytestmark = pytest.mark.skip
    """,
    "pytestmark-skipif-no-reason": """
        import pytest
        pytestmark = pytest.mark.skipif(True)
    """,
}


@pytest.mark.parametrize(
    "source", PASSING_BASELINE.values(), ids=list(PASSING_BASELINE)
)
def test_baseline_pass(tmp_path: Path, source: str) -> None:
    assert _violations(tmp_path, source) == []


@pytest.mark.parametrize(
    "source", FAILING_BASELINE.values(), ids=list(FAILING_BASELINE)
)
def test_baseline_fail(tmp_path: Path, source: str) -> None:
    assert len(_violations(tmp_path, source)) == 1


# --- 1. import aliases --------------------------------------------------------

ALIAS_FAILING = {
    "import-pytest-as-mark-skip": """
        import pytest as pt
        @pt.mark.skip
        def test_a():
            pass
    """,
    "import-pytest-as-mark-skipif": """
        import pytest as pt
        @pt.mark.skipif(True)
        def test_a():
            pass
    """,
    "import-pytest-as-skip-call": """
        import pytest as pt
        def test_a():
            pt.skip()
    """,
    "from-pytest-import-skip": """
        from pytest import skip
        def test_a():
            skip()
    """,
    "from-pytest-import-skip-as": """
        from pytest import skip as sk
        def test_a():
            sk("")
    """,
    "from-pytest-import-mark-as": """
        from pytest import mark as m
        @m.skip()
        def test_a():
            pass
    """,
    "import-inside-function": """
        def test_a():
            import pytest as pt
            pt.skip()
    """,
    "assigned-mark-alias": """
        import pytest
        mark = pytest.mark
        @mark.skipif(True)
        def test_a():
            pass
    """,
}


@pytest.mark.parametrize("source", ALIAS_FAILING.values(), ids=list(ALIAS_FAILING))
def test_alias_fail(tmp_path: Path, source: str) -> None:
    assert len(_violations(tmp_path, source)) == 1


def test_alias_with_reason_passes(tmp_path: Path) -> None:
    source = """
        import pytest as pt
        from pytest import mark as m, skip as sk
        @pt.mark.skip(reason="a")
        @m.skipif(True, reason="b")
        def test_a():
            sk("c")
    """
    assert _violations(tmp_path, source) == []


# --- 2. ``@mark.skip`` without the ``pytest.`` prefix --------------------------

MARK_FAILING = {
    "mark-skip-bare": """
        from pytest import mark
        @mark.skip
        def test_a():
            pass
    """,
    "mark-skip-empty": """
        from pytest import mark
        @mark.skip()
        def test_a():
            pass
    """,
    "mark-skipif-no-reason": """
        from pytest import mark
        @mark.skipif(True)
        def test_a():
            pass
    """,
    "star-import": """
        from pytest import *
        @mark.skip
        def test_a():
            pass
    """,
}


@pytest.mark.parametrize("source", MARK_FAILING.values(), ids=list(MARK_FAILING))
def test_mark_without_prefix_fail(tmp_path: Path, source: str) -> None:
    assert len(_violations(tmp_path, source)) == 1


def test_unrelated_mark_name_is_ignored(tmp_path: Path) -> None:
    source = """
        class mark:
            @staticmethod
            def skip(fn):
                return fn
        @mark.skip
        def test_a():
            pass
    """
    assert _violations(tmp_path, source) == []


# --- 3. list / tuple / annotated pytestmark ------------------------------------

PYTESTMARK_FAILING = {
    "list-bare-skip": """
        import pytest
        pytestmark = [pytest.mark.unit, pytest.mark.skip]
    """,
    "list-skipif-no-reason": """
        import pytest
        pytestmark = [pytest.mark.skipif(True)]
    """,
    "tuple-skip-empty": """
        import pytest
        pytestmark = (pytest.mark.unit, pytest.mark.skip())
    """,
    "annotated-list": """
        import pytest
        pytestmark: list = [pytest.mark.unit, pytest.mark.skip]
    """,
    "annotated-single": """
        import pytest
        pytestmark: pytest.MarkDecorator = pytest.mark.skipif(True)
    """,
    "param-marks": """
        import pytest
        @pytest.mark.parametrize("x", [pytest.param(1, marks=pytest.mark.skip)])
        def test_a(x):
            pass
    """,
}


@pytest.mark.parametrize(
    "source", PYTESTMARK_FAILING.values(), ids=list(PYTESTMARK_FAILING)
)
def test_pytestmark_collection_fail(tmp_path: Path, source: str) -> None:
    assert len(_violations(tmp_path, source)) == 1


def test_pytestmark_list_with_reason_passes(tmp_path: Path) -> None:
    source = """
        import pytest
        pytestmark: list = [
            pytest.mark.unit,
            pytest.mark.skipif(True, reason="optional dep"),
        ]
    """
    assert _violations(tmp_path, source) == []


# --- 4. importorskip -----------------------------------------------------------

IMPORTORSKIP_PASSING = {
    "literal-module": """
        import pytest
        torch = pytest.importorskip("torch")
    """,
    "literal-module-minversion": """
        import pytest
        np = pytest.importorskip("numpy", minversion="1.0")
    """,
    "literal-module-from-import": """
        from pytest import importorskip
        torch = importorskip("torch")
    """,
    "variable-module-with-reason": """
        import pytest
        def test_a(name):
            pytest.importorskip(name, reason=f"{name} is optional")
    """,
    "variable-module-positional-reason": """
        import pytest
        def test_a(name):
            pytest.importorskip(name, None, "optional backend")
    """,
}

IMPORTORSKIP_FAILING = {
    "variable-module-no-reason": """
        import pytest
        def test_a(name):
            pytest.importorskip(name)
    """,
    "expression-module-no-reason": """
        import pytest
        def test_a(prefix):
            pytest.importorskip(prefix + ".backend")
    """,
    "fstring-module-no-reason": """
        import pytest
        def test_a(name):
            pytest.importorskip(f"piper_{name}")
    """,
    "empty-reason": """
        import pytest
        def test_a(name):
            pytest.importorskip(name, reason="")
    """,
    "literal-module-empty-reason": """
        import pytest
        torch = pytest.importorskip("torch", reason=" ")
    """,
    "alias-variable-module": """
        import pytest as pt
        def test_a(name):
            pt.importorskip(name)
    """,
    "from-import-variable-module": """
        from pytest import importorskip as ios
        def test_a(name):
            ios(name)
    """,
}


@pytest.mark.parametrize(
    "source", IMPORTORSKIP_PASSING.values(), ids=list(IMPORTORSKIP_PASSING)
)
def test_importorskip_pass(tmp_path: Path, source: str) -> None:
    assert _violations(tmp_path, source) == []


@pytest.mark.parametrize(
    "source", IMPORTORSKIP_FAILING.values(), ids=list(IMPORTORSKIP_FAILING)
)
def test_importorskip_fail(tmp_path: Path, source: str) -> None:
    assert len(_violations(tmp_path, source)) == 1


# --- main() --------------------------------------------------------------------


def test_main_reports_alias_violation(tmp_path: Path, capsys) -> None:
    test_dir = tmp_path / "tests"
    test_dir.mkdir()
    bad = test_dir / "test_bad.py"
    bad.write_text("from pytest import mark\n@mark.skip\ndef test_a():\n    pass\n")
    good = test_dir / "test_good.py"
    good.write_text("import pytest\npytest.importorskip('torch')\n")
    assert m.main([str(good)]) == 0
    assert m.main([str(bad), str(good)]) == 1
    err = capsys.readouterr().err
    assert "test_bad.py:2" in err
    assert "test_good.py" not in err
