"""cuDNN のカーネル探索 (``cudnn.benchmark``) は既定で無効、``--cudnn-benchmark`` で有効。

``cudnn.benchmark=True`` は conv の入力形状が初めて出るたびに CPU で数秒の探索をする。
VITS は batch ごとに系列長が変わるので、ほぼ毎 step 探索が走る。RTX 4090・torch 2.11 の
FT では 1 step が 15〜40 倍遅くなり (0.13〜0.14 it/s 対 3.5〜3.6 it/s)、形が全部 cache
された後も無効より速くならなかった (#1521)。``--no-cudnn-benchmark`` は既存の手順の
ために受け付け、既定と同じく無効にする。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch required for piper_train.__main__")

from piper_train.__main__ import configure_cudnn_benchmark, create_parser  # noqa: E402

pytestmark = pytest.mark.unit

_BASE_ARGS = ["--dataset-dir", "/tmp/test", "--batch-size", "4"]


@pytest.fixture
def restore_benchmark():
    saved = torch.backends.cudnn.benchmark
    yield
    torch.backends.cudnn.benchmark = saved


def test_default_turns_benchmark_off(restore_benchmark):
    args = create_parser().parse_args(_BASE_ARGS)
    torch.backends.cudnn.benchmark = True
    configure_cudnn_benchmark(args)
    assert torch.backends.cudnn.benchmark is False


def test_opt_in_flag_turns_benchmark_on(restore_benchmark):
    args = create_parser().parse_args([*_BASE_ARGS, "--cudnn-benchmark"])
    torch.backends.cudnn.benchmark = False
    configure_cudnn_benchmark(args)
    assert torch.backends.cudnn.benchmark is True


def test_legacy_flag_still_turns_benchmark_off(restore_benchmark):
    args = create_parser().parse_args([*_BASE_ARGS, "--no-cudnn-benchmark"])
    torch.backends.cudnn.benchmark = True
    configure_cudnn_benchmark(args)
    assert torch.backends.cudnn.benchmark is False


def test_both_flags_are_rejected():
    with pytest.raises(SystemExit):
        create_parser().parse_args(
            [*_BASE_ARGS, "--cudnn-benchmark", "--no-cudnn-benchmark"]
        )
