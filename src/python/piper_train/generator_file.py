"""The generator file of ``export_generator`` / ``infer_generator`` (#1512).

The file is a ``torch.save`` of a dict that holds only tensors and basic types,
so ``torch.load(..., weights_only=True)`` reads it without running any pickled
code::

    {
        "format": "piper_train.generator",
        "format_version": 1,
        "synthesizer_kwargs": {...},  # SynthesizerTrn(**kwargs); basic types
        "state_dict": {...},          # generator weights, weight norm removed
        "sample_rate": 22050,         # the checkpoint's hparams.sample_rate
    }

``sample_rate`` is optional: files written before it was added (#1532) lack
it, and ``load_generator_file`` then reports ``None``. A reader that does not
know the entry ignores it, so the format version stays 1.

Before #1512 ``export_generator`` saved the whole ``nn.Module``. torch 2.6 and
later refuse that file under the default ``weights_only=True``; it is refused
here too, with the command that writes it again, and never unpickled.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import torch


FORMAT = "piper_train.generator"
FORMAT_VERSION = 1

_REWRITE = (
    "Write it again from the training checkpoint with "
    "`python -m piper_train.export_generator CHECKPOINT.ckpt OUTPUT.pt`."
)


class GeneratorFileError(ValueError):
    """The file is not a generator file this version can read."""


def _basic(value, where: str):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_basic(v, where) for v in value)
    raise TypeError(
        f"{where}: {type(value).__name__} is not a basic type; the generator "
        "file holds only tensors, numbers, strings and tuples"
    )


def _sample_rate(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: sample_rate {value!r} is not a positive int")
    return value


def save_generator(
    model_g: torch.nn.Module,
    kwargs: Mapping,
    path,
    *,
    sample_rate: int | None = None,
) -> None:
    """Save ``model_g`` (built with ``SynthesizerTrn(**kwargs)``) to ``path``.

    ``model_g`` must have its decoder weight norm removed already, as
    ``load_generator`` removes it from the rebuilt module before loading.
    ``sample_rate`` (the checkpoint's ``hparams.sample_rate``) is recorded for
    ``infer_generator``'s WAV files.
    """
    state_dict = model_g.state_dict()
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state_dict[{key!r}] is {type(value).__name__}")
    data = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "synthesizer_kwargs": {
            str(k): _basic(v, f"synthesizer_kwargs[{k!r}]") for k, v in kwargs.items()
        },
        "state_dict": {k: v.detach().cpu() for k, v in state_dict.items()},
    }
    if sample_rate is not None:
        data["sample_rate"] = _sample_rate(sample_rate, "save_generator")
    torch.save(data, path)


class LoadedGenerator(NamedTuple):
    """What ``load_generator_file`` reads from a generator file."""

    model: torch.nn.Module
    #: The checkpoint's sample rate, or ``None`` for a file without one.
    sample_rate: int | None


def _unsafe_globals(path: Path) -> list[str]:
    try:
        return list(torch.serialization.get_unsafe_globals_in_checkpoint(path))
    except Exception:  # noqa: BLE001 - not a zip file, or unreadable
        return []


def load_generator(path) -> torch.nn.Module:
    """Rebuild the generator saved by ``save_generator``, in eval mode on CPU."""
    return load_generator_file(path).model


def load_generator_file(path) -> LoadedGenerator:
    """The generator (as ``load_generator``) and the recorded sample rate."""
    from .vits.models import SynthesizerTrn  # noqa: PLC0415

    path = Path(path)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        found = _unsafe_globals(path)
        if any(name.endswith(".SynthesizerTrn") for name in found):
            what = (
                "it pickles the whole generator module (SynthesizerTrn), the "
                "format export_generator wrote before #1512"
            )
        else:
            names = ", ".join(found[:3]) or "objects other than tensors"
            what = f"it pickles Python objects ({names})"
        raise GeneratorFileError(
            f"{path}: not readable without running pickled code: {what}. "
            f"It is not loaded with weights_only=False. {_REWRITE}"
        ) from exc

    if not isinstance(data, Mapping) or data.get("format") != FORMAT:
        raise GeneratorFileError(
            f"{path}: not a generator file of piper_train.export_generator "
            f"(no format entry {FORMAT!r}). {_REWRITE}"
        )
    version = data.get("format_version")
    if version != FORMAT_VERSION:
        raise GeneratorFileError(
            f"{path}: generator file format_version {version!r}; this "
            f"version of piper_train reads format_version {FORMAT_VERSION}. "
            f"{_REWRITE}"
        )
    kwargs = data.get("synthesizer_kwargs")
    state_dict = data.get("state_dict")
    if not isinstance(kwargs, Mapping) or not isinstance(state_dict, Mapping):
        raise GeneratorFileError(
            f"{path}: generator file without synthesizer_kwargs / state_dict. "
            f"{_REWRITE}"
        )
    sample_rate = data.get("sample_rate")
    if sample_rate is not None:
        try:
            sample_rate = _sample_rate(sample_rate, str(path))
        except ValueError as exc:
            raise GeneratorFileError(f"{exc}. {_REWRITE}") from None

    model = SynthesizerTrn(**kwargs)
    with torch.no_grad():
        model.dec.remove_weight_norm()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return LoadedGenerator(model, sample_rate)
