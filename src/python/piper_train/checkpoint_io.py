"""Read training checkpoints on CPU.

``load_checkpoint`` reads training checkpoints (resume, fine-tuning,
``--init-from-checkpoint``) with ``weights_only=True``: tensors, containers
and the pathlib classes ``piper_train._compat`` registers (every pickled
spelling, mapped to a class this OS can build), so a downloaded base never
runs code pickled into it. ``load_trusted_checkpoint`` unpickles everything
(``weights_only=False``) for ``detect_pqmf_variant --trust-checkpoint`` only.
``load_from_checkpoint_weights_only`` is the
``LightningModule.load_from_checkpoint`` of the export / inference tools; it
never runs code pickled into the file.
"""

import functools
import inspect
import pathlib
import pickle
import sys
import zipfile

import torch


# Python 3.13 pickles the concrete classes under ``pathlib._local``.
_PATHLIB_MODULES = frozenset({"pathlib", "pathlib._local"})


class Unpickler(pickle.Unpickler):
    """Translate concrete pathlib metadata without changing global classes."""

    def find_class(self, module, name):
        if module in _PATHLIB_MODULES and name in {"PosixPath", "WindowsPath"}:
            return pathlib.Path
        return super().find_class(module, name)


def load(source, **kwargs):
    return Unpickler(source, **kwargs).load()


def load_checkpoint(path, *, mmap=True):
    """Load a checkpoint onto CPU with ``weights_only=True``.

    A ``PosixPath`` / ``WindowsPath`` in the hparams, written on either OS,
    loads as a path of this OS (``piper_train._compat``). A file that pickles
    any other object is refused with ``pickle.UnpicklingError``.
    """
    from . import _compat  # noqa: F401, PLC0415 - registers the path classes

    return torch.load(path, map_location="cpu", mmap=mmap, weights_only=True)


def load_trusted_checkpoint(path, *, mmap=True):
    """Unpickle a checkpoint the caller trusts (``weights_only=False``).

    Runs whatever the file pickled; only for files the user vouched for
    (``detect_pqmf_variant --trust-checkpoint``).
    """
    return torch.load(
        path,
        map_location="cpu",
        mmap=mmap,
        weights_only=False,
        pickle_module=sys.modules[__name__],
    )


@functools.cache
def _lightning_takes_weights_only() -> bool:
    import pytorch_lightning as pl  # noqa: PLC0415

    params = inspect.signature(pl.LightningModule.load_from_checkpoint).parameters
    return "weights_only" in params


def load_from_checkpoint_weights_only(model_cls, checkpoint_path, **kwargs):
    """``model_cls.load_from_checkpoint`` with ``weights_only=True``.

    Lightning passes ``weights_only=None`` to ``torch.load`` unless it is
    given, and ``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`` turns an unset
    ``weights_only`` into ``False``, which runs whatever the file pickled.
    Lightning < 2.6 (allowed by piper-train's ``pytorch-lightning>=2.4``) has
    no ``weights_only`` argument; there the file is read once with
    ``weights_only=True`` first, so a file that pickles anything beyond
    tensors, containers and the pathlib classes ``piper_train._compat``
    registers is refused before Lightning reads it.
    """
    if _lightning_takes_weights_only():
        return model_cls.load_from_checkpoint(
            checkpoint_path, weights_only=True, **kwargs
        )
    torch.load(
        checkpoint_path,
        map_location="cpu",
        mmap=zipfile.is_zipfile(checkpoint_path),
        weights_only=True,
    )
    return model_cls.load_from_checkpoint(checkpoint_path, **kwargs)
