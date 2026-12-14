"""Unit tests for scripts/check_test_threshold_relaxation.py.

docs/design/zero-shot-noise-root-cause-pqmf.md §4 (研究ブランチ
feat/zero-shot-v8-dataset-scaling) の再発防止 gate: テストの
数値閾値を「実測に合わせて」緩める変更 (goalpost moving) を staged diff から
検出する。PQMF の受け入れ基準が -90dB → 5dB に緩和されて 15 ヶ月バグが制度化
された事故 (PR #320) を仕組みで遮断するのが目的。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_test_threshold_relaxation.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "check_test_threshold_relaxation", SCRIPT_PATH
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOD = _load_module()


def _diff(path: str, old: str, new: str, context: str = "") -> str:
    """Build a minimal unified diff for one changed line."""
    ctx = f" {context}\n" if context else ""
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -10,3 +10,3 @@ def test_x():\n"
        f"{ctx}"
        f"-{old}\n"
        f"+{new}\n"
    )


class TestRelaxationDetected:
    def test_lower_floor_flagged(self):
        """`> 50` → `> 5` (PQMF 事故の再現) は検出される。"""
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "    assert snr_db > 50, f'SNR {snr_db}'",
            "    assert snr_db > 5, f'SNR {snr_db}'",
        )
        v = MOD.check_diff(d)
        assert len(v) == 1
        assert "test_pqmf.py" in v[0]

    def test_higher_ceiling_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "    assert error < 1e-6",
            "    assert error < 1e-3",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_wider_tolerance_flagged(self):
        d = _diff(
            "tests/scripts/test_y.py",
            "    assert x == pytest.approx(1.0, abs=1e-6)",
            "    assert x == pytest.approx(1.0, abs=1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_fewer_places_flagged(self):
        d = _diff(
            "src/python_run/tests/test_z.py",
            "        self.assertAlmostEqual(a, b, places=7)",
            "        self.assertAlmostEqual(a, b, places=3)",
        )
        assert len(MOD.check_diff(d)) == 1


class TestNotFlagged:
    def test_tightening_ok(self):
        """基準を厳しくする方向は通す。"""
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "    assert snr_db > 5",
            "    assert snr_db > 55",
        )
        assert MOD.check_diff(d) == []

    def test_non_test_file_ignored(self):
        d = _diff(
            "src/python/piper_train/vits/models.py",
            "    assert snr_db > 50",
            "    assert snr_db > 5",
        )
        assert MOD.check_diff(d) == []

    def test_justified_relaxation_passes(self):
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "    assert snr_db > 50",
            "    assert snr_db > 30  # threshold-relaxed: canonical kan-bayashi impl also gives 32dB for taps=16",
        )
        assert MOD.check_diff(d) == []

    def test_justification_on_line_above_passes(self):
        path = "src/python/tests/test_pqmf.py"
        d = (
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            "@@ -10,4 +10,5 @@ def test_x():\n"
            "+    # threshold-relaxed: reference impl comparison in PR #999 shows 30dB is correct\n"
            "-    assert snr_db > 50\n"
            "+    assert snr_db > 30\n"
        )
        assert MOD.check_diff(d) == []

    def test_empty_justification_rejected(self):
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "    assert snr_db > 50",
            "    assert snr_db > 5  # threshold-relaxed:",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_unrelated_assert_change_ok(self):
        """構造が変わった assert (数値の対応が取れない) は誤検出しない。"""
        d = _diff(
            "src/python/tests/test_x.py",
            "    assert len(items) > 3",
            "    assert result.status == 'ok'",
        )
        assert MOD.check_diff(d) == []

    def test_new_assert_without_removal_ok(self):
        path = "src/python/tests/test_new.py"
        d = (
            f"diff --git a/{path} b/{path}\n"
            f"--- a/{path}\n"
            f"+++ b/{path}\n"
            "@@ -0,0 +1,2 @@\n"
            "+def test_new():\n"
            "+    assert snr > 5\n"
        )
        assert MOD.check_diff(d) == []

    def test_operator_direction_change_not_paired(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "    assert x > 10",
            "    assert x < 10",
        )
        assert MOD.check_diff(d) == []


def _hunk(path: str, *lines: str) -> str:
    """Build a one-hunk diff from raw ``-`` / ``+`` / `` `` prefixed lines."""
    body = "".join(f"{line}\n" for line in lines)
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -10,6 +10,6 @@ def test_x():\n"
        f"{body}"
    )


class TestIssue1050Relaxations:
    """Issue #1050: 旧 gate が見逃していた緩和の形 (監査で MISSED だった 6 例)。"""

    def test_numpy_assert_allclose_atol_flagged(self):
        d = _diff(
            "src/python/tests/test_mb_istft.py",
            "    np.testing.assert_allclose(out, ref, atol=1e-6)",
            "    np.testing.assert_allclose(out, ref, atol=1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_torch_assert_close_rtol_flagged(self):
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "    torch.testing.assert_close(y, x, rtol=1e-5, atol=1e-8)",
            "    torch.testing.assert_close(y, x, rtol=1e-1, atol=1e-8)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_uppercase_tolerance_constant_flagged(self):
        d = _diff(
            "src/python_run/tests/test_phoneme_timing_parity.py",
            "TOLERANCE_MS = 1e-6",
            "TOLERANCE_MS = 1.0",
        )
        v = MOD.check_diff(d)
        assert len(v) == 1
        assert "TOLERANCE_MS" in v[0]

    def test_assert_message_changed_with_threshold_flagged(self):
        """閾値とメッセージを同時に変えても対になる。"""
        d = _diff(
            "src/python/tests/test_pqmf.py",
            '    assert snr_db > 50, f"SNR {snr_db:.1f} dB is below the 50 dB floor"',
            '    assert snr_db > 5, f"SNR {snr_db:.1f} dB is below the theoretical limit"',
        )
        assert len(MOD.check_diff(d)) == 1

    def test_standalone_atol_line_flagged(self):
        d = _hunk(
            "src/python/tests/test_export_onnx.py",
            "     np.testing.assert_allclose(",
            "         onnx_out,",
            "         torch_out,",
            "-        atol=1e-4,",
            "+        atol=1e-1,",
            "     )",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_assert_removal_warns_but_does_not_fail(self):
        """対の無い assert の削除は警告 (エラーにはしない)。"""
        d = _hunk(
            "src/python/tests/test_pqmf.py",
            "     out = pqmf.synthesis(pqmf.analysis(x))",
            "-    np.testing.assert_allclose(out, x, atol=1e-6)",
            "     return out",
        )
        assert MOD.check_diff(d) == []
        warnings = MOD.check_diff_warnings(d)
        assert len(warnings) == 1
        assert "test_pqmf.py" in warnings[0]
        assert "assert_allclose" in warnings[0]


class TestIssue1050MoreForms:
    """#1050 の修正で一緒に見るようにした形。"""

    def test_math_isclose_rel_tol_flagged(self):
        d = _diff(
            "tests/scripts/test_t.py",
            "    assert math.isclose(a, b, rel_tol=1e-9)",
            "    assert math.isclose(a, b, rel_tol=1e-3)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_allclose_without_assert_keyword_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "    ok = torch.allclose(a, b, atol=1e-6)",
            "    ok = torch.allclose(a, b, atol=1e-3)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_fewer_decimal_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "    np.testing.assert_array_almost_equal(a, b, decimal=6)",
            "    np.testing.assert_array_almost_equal(a, b, decimal=2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_dict_tolerance_flagged(self):
        d = _diff(
            "src/python/tests/test_spline.py",
            '    tol = {"rtol": 1e-6, "atol": 1e-6}',
            '    tol = {"rtol": 1e-6, "atol": 1e-3}',
        )
        assert len(MOD.check_diff(d)) == 1

    def test_assert_allclose_positional_rtol_flagged(self):
        d = _diff(
            "tests/scripts/test_positional.py",
            "    np.testing.assert_allclose(a, b, 1e-6)",
            "    np.testing.assert_allclose(a, b, 1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_approx_positional_rel_flagged(self):
        d = _diff(
            "tests/scripts/test_positional.py",
            "    assert value == pytest.approx(expected, 1e-6)",
            "    assert value == pytest.approx(expected, 1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_isclose_positional_rtol_and_atol_flagged(self):
        d = _diff(
            "tests/scripts/test_positional.py",
            "    np.isclose(a, b, 1e-5, 1e-8)",
            "    np.isclose(a, b, 1e-3, 1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_lowercase_threshold_variable_flagged(self):
        d = _diff(
            "tests/scripts/test_threshold.py",
            "    max_err = 1e-3",
            "    max_err = 1e-1",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_ambiguous_threshold_kwarg_is_conservative(self):
        """Unknown helper APIs may interpret threshold either as a floor or ceiling."""
        d = _diff(
            "tests/scripts/test_threshold.py",
            "    compare(value, threshold=1e-3)",
            "    compare(value, threshold=1e-1)",
        )
        assert MOD.check_diff(d) == []

    def test_nested_tests_helper_is_checked(self):
        d = _diff(
            "src/python/tests/fixtures/test_helpers.py",
            "    max_err = 1e-3",
            "    max_err = 1e-1",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_assert_less_positional_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "        self.assertLess(err, 1e-6)",
            "        self.assertLess(err, 1e-2)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_assert_greater_positional_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "        self.assertGreater(snr, 50)",
            "        self.assertGreater(snr, 5)",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_min_threshold_constant_lowered_flagged(self):
        d = _diff(
            "src/python/tests/test_pqmf.py",
            "MIN_SNR_DB: float = 60.0",
            "MIN_SNR_DB: float = 5.0",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_private_atol_constant_flagged(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "_ATOL_FP16 = 1e-3",
            "_ATOL_FP16 = 5e-2",
        )
        assert len(MOD.check_diff(d)) == 1

    def test_justification_on_kwarg_line_passes(self):
        d = _hunk(
            "src/python/tests/test_export_onnx.py",
            "     np.testing.assert_allclose(",
            "         onnx_out,",
            "-        atol=1e-4,",
            "+        atol=1e-3,  # threshold-relaxed: FP16 export, reference ORT run measures 6e-4",
            "     )",
        )
        assert MOD.check_diff(d) == []

    def test_justification_two_lines_above_ignores_removed_lines(self):
        """2 行の窓は削除行を数えない (docstring の通り)。"""
        d = _hunk(
            "src/python/tests/test_x.py",
            "+    # threshold-relaxed: reference impl comparison in PR #999 gives 1e-3",
            "-    np.testing.assert_allclose(a, b, atol=1e-6)",
            "-    np.testing.assert_allclose(c, d, atol=1e-6)",
            "+    np.testing.assert_allclose(a, b, atol=1e-3)",
            "+    np.testing.assert_allclose(c, d, atol=1e-6)",
        )
        assert MOD.check_diff(d) == []


class TestIssue1050NotFlagged:
    def test_allclose_tightening_ok(self):
        d = _diff(
            "src/python/tests/test_x.py",
            "    np.testing.assert_allclose(out, ref, atol=1e-2)",
            "    np.testing.assert_allclose(out, ref, atol=1e-6)",
        )
        assert MOD.check_diff(d) == []

    def test_tolerance_constant_tightening_ok(self):
        d = _diff(
            "src/python_run/tests/test_phoneme_timing_parity.py",
            "TOLERANCE_MS = 1.0",
            "TOLERANCE_MS = 1e-6",
        )
        assert MOD.check_diff(d) == []

    def test_standalone_atol_tightening_ok(self):
        d = _hunk(
            "src/python/tests/test_export_onnx.py",
            "     np.testing.assert_allclose(",
            "-        atol=1e-1,",
            "+        atol=1e-4,",
            "     )",
        )
        assert MOD.check_diff(d) == []

    def test_non_threshold_constant_ignored(self):
        """閾値の語を含まない定数 (サンプルレート等) は比べない。"""
        d = _diff(
            "src/python_run/tests/test_voice_timing.py",
            "SAMPLE_RATE = 22050",
            "SAMPLE_RATE = 16000",
        )
        assert MOD.check_diff(d) == []

    def test_direction_ambiguous_threshold_constant_ignored(self):
        """向きが名前から決まらない ``*_THRESHOLD`` は誤検出しない。"""
        d = _diff(
            "docker/webui/test_app.py",
            "_SHORT_TEXT_THRESHOLD: int = 10  # fallback",
            "_SHORT_TEXT_THRESHOLD: int = 5  # fallback",
        )
        assert MOD.check_diff(d) == []

    def test_threshold_direction_is_inferred_from_new_source(self):
        path = "docker/webui/test_app.py"
        d = _diff(
            path,
            "_SHORT_TEXT_THRESHOLD: int = 10",
            "_SHORT_TEXT_THRESHOLD: int = 20",
        )
        sources = {path: "if len(text) < _SHORT_TEXT_THRESHOLD:\n    pass\n"}
        assert len(MOD.check_diff(d, sources)) == 1

    def test_threshold_tightening_from_new_source_is_allowed(self):
        path = "docker/webui/test_app.py"
        d = _diff(
            path,
            "_SHORT_TEXT_THRESHOLD: int = 10",
            "_SHORT_TEXT_THRESHOLD: int = 5",
        )
        sources = {path: "if len(text) < _SHORT_TEXT_THRESHOLD:\n    pass\n"}
        assert MOD.check_diff(d, sources) == []

    def test_threshold_without_comparison_stays_conservative(self):
        path = "docker/webui/test_app.py"
        d = _diff(
            path,
            "_SHORT_TEXT_THRESHOLD: int = 10",
            "_SHORT_TEXT_THRESHOLD: int = 5",
        )
        assert MOD.check_diff(d, {path: "_SHORT_TEXT_THRESHOLD = 5\n"}) == []

    def test_threshold_attribute_is_not_treated_as_exact_name(self):
        path = "docker/webui/test_app.py"
        d = _diff(path, "_SHORT_TEXT_THRESHOLD = 10", "_SHORT_TEXT_THRESHOLD = 5")
        source = "if config._SHORT_TEXT_THRESHOLD < value:\n    pass\n"
        assert MOD.check_diff(d, {path: source}) == []

    def test_threshold_with_both_comparison_directions_is_conservative(self):
        path = "docker/webui/test_app.py"
        d = _diff(path, "_SHORT_TEXT_THRESHOLD = 10", "_SHORT_TEXT_THRESHOLD = 5")
        source = (
            "if value < _SHORT_TEXT_THRESHOLD:\n    pass\n"
            "if _SHORT_TEXT_THRESHOLD < value:\n    pass\n"
        )
        assert MOD.check_diff(d, {path: source}) == []

    def test_message_only_change_ok(self):
        d = _diff(
            "src/python/tests/test_pqmf.py",
            '    assert snr_db > 50, "too noisy"',
            '    assert snr_db > 50, f"SNR {snr_db} dB is below 5 dB"',
        )
        assert MOD.check_diff(d) == []
        assert MOD.check_diff_warnings(d) == []

    def test_assert_rewrite_does_not_warn(self):
        """書き換え (削除数 == 追加数) は削除の警告を出さない。"""
        d = _diff(
            "src/python/tests/test_x.py",
            "    assert len(items) > 3",
            "    assert result.status == 'ok'",
        )
        assert MOD.check_diff_warnings(d) == []

    def test_non_test_file_allclose_ignored(self):
        d = _diff(
            "src/python/piper_train/vits/models.py",
            "    np.testing.assert_allclose(out, ref, atol=1e-6)",
            "    np.testing.assert_allclose(out, ref, atol=1e-2)",
        )
        assert MOD.check_diff(d) == []
        assert MOD.check_diff_warnings(d) == []

    def test_hash_inside_string_is_not_a_comment(self):
        """文字列中の ``#`` で行を切らない (切ると対が崩れる)。"""
        d = _diff(
            "src/python/tests/test_x.py",
            '    assert err("#1") < 1e-6',
            '    assert err("#1") < 1e-2',
        )
        assert len(MOD.check_diff(d)) == 1


class TestOneToOnePairing:
    def test_moved_assertions_of_different_tests_not_paired(self):
        """別々の assert を移しただけの hunk を緩和と取り違えない (#338 の誤検出)。"""
        d = _hunk(
            "src/python/tests/test_performance.py",
            '-        assert avg_time < 0.1, f"Short text too slow: {avg_time:.3f}s"',
            '-        assert avg_time < 0.5, f"Medium text too slow: {avg_time:.3f}s"',
            '-        assert avg_time < 2.0, f"Long text too slow: {avg_time:.3f}s"',
            '+    assert avg_time < 0.1, f"Short text too slow: {avg_time:.3f}s"',
            '+    assert avg_time < 0.5, f"Medium text too slow: {avg_time:.3f}s"',
            '+    assert avg_time < 2.0, f"Long text too slow: {avg_time:.3f}s"',
        )
        assert MOD.check_diff(d) == []

    def test_one_of_several_relaxed_still_flagged(self):
        d = _hunk(
            "src/python/tests/test_performance.py",
            "-    assert avg_time < 0.1",
            "-    assert avg_time < 0.5",
            "+    assert avg_time < 0.1",
            "+    assert avg_time < 5.0",
        )
        v = MOD.check_diff(d)
        assert len(v) == 1
        assert "< 5.0" in v[0]


class TestDeletedFile:
    def test_deleted_file_attributed_to_its_own_path(self):
        """``+++ /dev/null`` の削除行を前のファイルに帰属させない。"""
        d = (
            "diff --git a/tests/scripts/test_first.py b/tests/scripts/test_first.py\n"
            "--- a/tests/scripts/test_first.py\n"
            "+++ b/tests/scripts/test_first.py\n"
            "@@ -1,2 +1,3 @@\n"
            "+def helper():\n"
            " def test_a():\n"
            "diff --git a/src/python/tests/test_gone.py b/src/python/tests/test_gone.py\n"
            "deleted file mode 100644\n"
            "--- a/src/python/tests/test_gone.py\n"
            "+++ /dev/null\n"
            "@@ -1,2 +0,0 @@\n"
            "-def test_gone():\n"
            "-    assert snr > 50\n"
        )
        assert MOD.check_diff(d) == []
        warnings = MOD.check_diff_warnings(d)
        assert len(warnings) == 1
        assert "test_gone.py" in warnings[0]
        assert "test_first.py" not in warnings[0]


class TestHunkBodyLooksLikeHeader:
    def test_removed_line_starting_with_dashes_is_not_a_header(self):
        """hunk 内の ``--- `` 行 (``-- `` の削除) をファイル見出しと取り違えない。"""
        d = _hunk(
            "src/python/tests/test_x.py",
            '-- ""',
            "-    assert err < 1e-6",
            "+    assert err < 1e-2",
        ).replace('-- ""', '--- ""')
        v = MOD.check_diff(d)
        assert len(v) == 1
        assert "test_x.py" in v[0]


class TestMultiFileDiff:
    def test_violation_attributed_to_correct_file(self):
        """複数ファイル diff で前ファイルの hunk が次ファイルへ漏れない。

        回帰 pin: file 境界 (+++ b/) で hunk を flush しないバグにより、
        2 番目のファイルの緩和が 1 番目のファイル名で報告されていた。
        """
        d = (
            "diff --git a/tests/scripts/test_first.py b/tests/scripts/test_first.py\n"
            "--- a/tests/scripts/test_first.py\n"
            "+++ b/tests/scripts/test_first.py\n"
            "@@ -1,2 +1,3 @@\n"
            "+def helper():\n"
            "+    return 1\n"
            " def test_a():\n"
            "diff --git a/src/python/tests/test_second.py b/src/python/tests/test_second.py\n"
            "--- a/src/python/tests/test_second.py\n"
            "+++ b/src/python/tests/test_second.py\n"
            "@@ -5,3 +5,3 @@ def test_b():\n"
            "-    assert loss < 1e-5\n"
            "+    assert loss < 1e-2\n"
        )
        v = MOD.check_diff(d)
        assert len(v) == 1
        assert "test_second.py" in v[0]
        assert "test_first.py" not in v[0]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repository whose first commit has a test with ``> 50``."""
    _git(tmp_path, "init", "-q")
    test = tmp_path / "tests" / "test_snr.py"
    test.parent.mkdir()
    test.write_text("def test_snr():\n    assert snr_db > 50\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "base")
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestDiffSource:
    def test_staged_diff_by_default(self):
        assert MOD.diff_command(None)[-1] == "--cached"

    def test_base_compares_from_the_merge_base(self):
        assert MOD.diff_command("abc123")[-1] == "abc123...HEAD"

    def test_base_catches_a_committed_relaxation(self, repo: Path, capsys):
        """CI の経路: hook を通さず commit された緩和を PR の差分で検出する。"""
        base = _git(repo, "rev-parse", "HEAD")
        (repo / "tests" / "test_snr.py").write_text(
            "def test_snr():\n    assert snr_db > 5\n", encoding="utf-8"
        )
        _git(repo, "commit", "-q", "-am", "relax")
        assert MOD.main([]) == 0  # nothing staged
        assert MOD.main(["--base", base]) == 1
        assert "test_snr.py" in capsys.readouterr().out

    def test_base_reads_new_source_for_bare_threshold_direction(
        self, repo: Path, capsys
    ):
        base = _git(repo, "rev-parse", "HEAD")
        test = repo / "tests" / "test_snr.py"
        test.write_text(
            "def test_snr():\n"
            "    short_threshold = 10\n"
            "    if value < short_threshold:\n"
            "        pass\n",
            encoding="utf-8",
        )
        _git(repo, "commit", "-q", "-am", "add threshold")
        base = _git(repo, "rev-parse", "HEAD")
        test.write_text(
            "def test_snr():\n"
            "    short_threshold = 20\n"
            "    if value < short_threshold:\n"
            "        pass\n",
            encoding="utf-8",
        )
        _git(repo, "commit", "-q", "-am", "relax threshold")
        assert MOD.main(["--base", base]) == 1
        assert "short_threshold" in capsys.readouterr().out

    def test_staged_reads_new_source_for_bare_threshold_direction(
        self, repo: Path, capsys
    ):
        test = repo / "tests" / "test_snr.py"
        test.write_text(
            "def test_snr():\n"
            "    short_threshold = 10\n"
            "    if value < short_threshold:\n"
            "        pass\n",
            encoding="utf-8",
        )
        _git(repo, "commit", "-q", "-am", "add threshold")
        test.write_text(
            "def test_snr():\n"
            "    short_threshold = 20\n"
            "    if value < short_threshold:\n"
            "        pass\n",
            encoding="utf-8",
        )
        _git(repo, "add", "-A")
        assert MOD.main([]) == 1
        assert "short_threshold" in capsys.readouterr().out

    def test_dirty_deleted_source_is_explicitly_missing(self, repo: Path):
        test = repo / "tests" / "test_snr.py"
        test.unlink()
        assert MOD._load_new_sources({"tests/test_snr.py"}, staged=False) == {}

    def test_dirty_source_permission_error_is_not_hidden(self, repo: Path, monkeypatch):
        def denied(*args, **kwargs):
            raise PermissionError("denied")

        monkeypatch.setattr(MOD.Path, "read_text", denied)
        with pytest.raises(PermissionError, match="denied"):
            MOD._load_new_sources({"tests/test_snr.py"}, staged=False)

    def test_removed_assert_warns_and_exits_zero(self, repo: Path, capsys):
        """assert の削除は警告を出すが exit 0 (エラーにはしない)。"""
        base = _git(repo, "rev-parse", "HEAD")
        (repo / "tests" / "test_snr.py").write_text(
            "def test_snr():\n    pass\n", encoding="utf-8"
        )
        _git(repo, "commit", "-q", "-am", "drop assert")
        assert MOD.main(["--base", base]) == 0
        out = capsys.readouterr()
        assert "assert snr_db > 50" in out.out + out.err
        assert "warning" in (out.out + out.err).lower()

    def test_unknown_base_fails_instead_of_passing(self, repo: Path, capsys):
        """git diff が失敗したら空の差分として通さない。"""
        assert MOD.main(["--base", "no-such-ref"]) == 2
        assert "git diff failed" in capsys.readouterr().err
