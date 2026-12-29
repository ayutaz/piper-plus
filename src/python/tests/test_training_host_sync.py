"""学習 step の記録が host 同期を増やさず、DDP で集計できる device に載る検査。

``self.log`` は Python の数値を ``torch.tensor(value, device=self.device)`` で
GPU テンソルにする。これは pageable memory からの host→device コピーで、それまで
に積んだ GPU の処理を全部待つ (D の optimizer step 直後の ``optimizer_updates_d``
で毎 batch GPU が空になっていた。RTX 5090 の py-spy 実測で学習 thread の約 2 割)。

一方で ``self.log(..., sync_dist=True)`` は渡したテンソルをそのまま
``strategy.reduce`` (all_reduce) に渡す。CPU のテンソルを渡すと NCCL は
``No backend type associated with device type cpu`` で止まる (gloo は CPU を
受け付けるので CPU だけのテストでは見えない)。``_log_with_batch_info`` は値を
モデルの device (``self.device``) に置き、数値は fill kernel (``torch.full``) で
作ってコピーを避ける。記録される値は Lightning が作る場合と同じ (既定 dtype の
0 次元テンソル) に保つ。

本番の device (CUDA) が無い環境でも device の取り違えが見えるように、
``self.device`` を ``meta`` にした stub でも確かめる。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


torch = pytest.importorskip(
    "torch", reason="lightning module needs the train extra (torch)."
)

from piper_train.vits.lightning import VitsModel  # noqa: E402


pytestmark = pytest.mark.unit

_DEVICES = ["cpu", "meta"]
if torch.cuda.is_available():
    _DEVICES.append("cuda")


class _Logger:
    """``self.log`` の代役: 受け取った引数を記録する。``device`` はモデルの device。"""

    def __init__(self, world_size=1, device="cpu"):
        self.trainer = SimpleNamespace(world_size=world_size)
        self.device = torch.device(device)
        self.calls = []

    def log(self, key, value, **kwargs):
        self.calls.append((key, value, kwargs))


def _same_device(a: torch.device, b: torch.device) -> bool:
    # torch.device("cuda") と cuda:0 を同じとみなす
    return a.type == b.type and (
        a.index is None or b.index is None or a.index == b.index
    )


@pytest.mark.parametrize("value", [3, 0.25, 1.0, True, 2**40])
def test_python_number_is_logged_with_the_same_value(value):
    stub = _Logger()
    VitsModel._log_with_batch_info(stub, "k", value, batch_size=4)
    [(key, logged, kwargs)] = stub.calls
    assert key == "k"
    assert isinstance(logged, torch.Tensor)
    assert logged.dim() == 0
    # Lightning の ``__to_tensor`` と同じ変換 (既定 dtype) で作った値と一致する
    expected = torch.tensor(value, dtype=torch.get_default_dtype())
    assert logged.dtype == expected.dtype
    assert torch.equal(logged, expected)
    assert kwargs == {"batch_size": 4, "sync_dist": False}


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("world_size", [1, 3])
@pytest.mark.parametrize("value", [1.0, 0.25, 7, True])
def test_python_number_is_logged_on_the_model_device(device, world_size, value):
    """``non_finite_skip`` / ``g_step_skipped`` の 1.0 や ``kl_weight`` の float。"""
    stub = _Logger(world_size=world_size, device=device)
    VitsModel._log_with_batch_info(stub, "kl_weight", value, batch_size=4)
    [(_, logged, kwargs)] = stub.calls
    assert isinstance(logged, torch.Tensor)
    assert _same_device(logged.device, stub.device), logged.device
    assert logged.dim() == 0
    assert logged.dtype == torch.get_default_dtype()
    assert kwargs == {"batch_size": 4, "sync_dist": world_size > 1}


@pytest.mark.parametrize("device", _DEVICES)
def test_cpu_tensor_is_moved_to_the_model_device(device):
    """損失が CPU の 0 次元テンソルでも (CUDA のテンソルと足し算できる)、集計前に移す。"""
    stub = _Logger(world_size=3, device=device)
    value = torch.tensor(0.5, requires_grad=True) * 1.0
    VitsModel._log_with_batch_info(stub, "loss_spk", value, batch_size=4)
    [(_, logged, kwargs)] = stub.calls
    assert _same_device(logged.device, stub.device), logged.device
    assert not logged.requires_grad
    if logged.device.type != "meta":
        assert logged.item() == 0.5
    assert kwargs == {"batch_size": 4, "sync_dist": True}


@pytest.mark.parametrize("device", _DEVICES)
def test_tensor_on_the_model_device_keeps_its_value(device):
    stub = _Logger(world_size=2, device=device)
    value = torch.tensor(0.5, device=device)
    VitsModel._log_with_batch_info(stub, "k", value, batch_size=4)
    [(_, logged, kwargs)] = stub.calls
    assert _same_device(logged.device, stub.device)
    if logged.device.type != "meta":
        assert torch.equal(logged, value)
    assert kwargs == {"batch_size": 4, "sync_dist": True}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_logging_a_number_does_not_synchronize_cuda():
    stub = _Logger(device="cuda")
    torch.cuda.synchronize()
    busy = torch.randn(2048, 2048, device="cuda")
    torch.cuda.set_sync_debug_mode("error")
    try:
        busy = busy @ busy  # 非同期に積まれた GPU 処理がある状態で記録する
        VitsModel._log_with_batch_info(stub, "optimizer_updates_d", 7, batch_size=4)
    finally:
        torch.cuda.set_sync_debug_mode(0)
    torch.cuda.synchronize()
    logged = stub.calls[0][1]
    assert logged.device.type == "cuda"
    assert logged.item() == 7.0
