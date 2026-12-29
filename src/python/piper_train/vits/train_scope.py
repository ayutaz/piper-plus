"""Restrict which generator parameters a run trains.

``--train-only PATTERN [...]`` trains only the generator parameters whose
name (``model_g.emb_lang.weight``, ``aux_head.*``) matches one of the
patterns: an ``fnmatch`` glob, or a module prefix (``model_g.enc_p`` matches
everything under it). ``--train-embedding-rows NAME=ROWS`` trains only the
given rows of a 2-D parameter (an embedding table): the gradient of every
other row is replaced by zero, and the parameter sits in its own optimizer
parameter group with ``weight_decay=0`` -- AdamW's decoupled weight decay
would otherwise shrink the rows that get no gradient at every step.
``--train-phoneme-rows SYMBOL [...]`` names rows of
``model_g.enc_p.emb.weight`` by phoneme symbol; the training entry point
resolves them through the dataset's ``phoneme_id_map``.

The discriminators are not restricted. Off (no option given), nothing in the
optimizer changes. Only training is affected: the state_dict keys and the
exported ONNX are the same.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

import torch


_LOGGER = logging.getLogger(__name__)

PHONEME_EMBEDDING = "model_g.enc_p.emb.weight"
GENERATOR_PREFIXES = ("model_g.", "aux_head.")


def parse_row_list(text: str) -> list[int]:
    """``"3,5-7"`` -> ``[3, 5, 6, 7]`` (sorted, without duplicates)."""
    rows: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty row in {text!r}")
        first, sep, last = part.partition("-")
        if sep and first:
            lo, hi = int(first), int(last)
            if lo > hi:
                raise ValueError(f"row range {part!r} is reversed")
            rows.update(range(lo, hi + 1))
        else:
            # A leading '-' is a negative number, not a range.
            value = int(part)
            if value < 0:
                raise ValueError(f"row {part!r} is negative")
            rows.add(value)
    if not rows:
        raise ValueError(f"no row in {text!r}")
    return sorted(rows)


def parse_embedding_rows(values: Iterable[str]) -> dict[str, list[int]]:
    """``["NAME=ROWS", ...]`` -> ``{NAME: rows}``; a repeated NAME merges."""
    out: dict[str, set[int]] = {}
    for value in values:
        name, sep, rows = value.partition("=")
        name = name.strip()
        if not sep or not name or not rows.strip():
            raise ValueError(
                f"expected NAME=ROWS (e.g. model_g.emb_lang.weight=5), got {value!r}"
            )
        out.setdefault(name, set()).update(parse_row_list(rows))
    return {name: sorted(rows) for name, rows in out.items()}


def normalize_embedding_rows(value) -> dict[str, list[int]]:
    """Accept the hparam as a mapping, a list of ``NAME=ROWS`` strings or None."""
    if not value:
        return {}
    if isinstance(value, Mapping):
        return {str(k): sorted({int(r) for r in v}) for k, v in value.items()}
    if isinstance(value, str):
        value = [value]
    return parse_embedding_rows(value)


def pattern_matches(name: str, pattern: str) -> bool:
    """Glob match, or *pattern* names a module that contains *name*."""
    return fnmatchcase(name, pattern) or name.startswith(pattern.rstrip(".") + ".")


@dataclass
class TrainScope:
    """Generator parameters split into optimizer groups.

    ``full``: trained as a whole (the default parameter group). ``rows``:
    trained on the listed rows only (a parameter group without weight decay).
    ``frozen``: names kept fixed (``requires_grad=False``).
    """

    full: list = field(default_factory=list)  # [(name, param)]
    rows: list = field(default_factory=list)  # [(name, param, [row, ...])]
    frozen: list = field(default_factory=list)  # [name]

    def named_params(self) -> list:
        """``(name, param)`` in the order the optimizer receives them."""
        return list(self.full) + [(name, param) for name, param, _ in self.rows]


def is_active(train_only, embedding_rows) -> bool:
    return bool(train_only) or bool(normalize_embedding_rows(embedding_rows))


def select_generator_params(
    named: Sequence,
    *,
    train_only: Sequence[str] | None,
    embedding_rows,
    freeze_dp: bool,
) -> TrainScope:
    """Split the generator's ``(name, param)`` list by the scope options.

    Raises ``ValueError`` for a pattern that matches no generator parameter,
    a row option on an unknown / non-2-D / ``--freeze-dp``-frozen parameter,
    a row out of range, or a scope that leaves nothing to train.
    """
    rows = normalize_embedding_rows(embedding_rows)
    names = [name for name, _ in named]
    by_name = dict(named)

    patterns = list(train_only or [])
    for pattern in patterns:
        if not any(pattern_matches(name, pattern) for name in names):
            raise ValueError(
                f"--train-only {pattern!r} matches no generator parameter "
                f"(names look like model_g.emb_lang.weight; the discriminators "
                f"are not restricted by --train-only)"
            )

    def dp_frozen(name: str) -> bool:
        return freeze_dp and name.startswith("model_g.dp.")

    for name, selected in rows.items():
        param = by_name.get(name)
        if param is None:
            raise ValueError(
                f"--train-embedding-rows {name!r} is not a generator parameter "
                f"(e.g. model_g.emb_lang.weight, {PHONEME_EMBEDDING})"
            )
        if dp_frozen(name):
            raise ValueError(
                f"--train-embedding-rows {name!r} is a Duration Predictor "
                f"parameter, which --freeze-dp keeps fixed"
            )
        if param.dim() != 2:
            raise ValueError(
                f"--train-embedding-rows {name!r} needs a 2-D parameter (an "
                f"embedding table), got shape {tuple(param.shape)}"
            )
        bad = [r for r in selected if r >= param.shape[0]]
        if bad:
            raise ValueError(
                f"--train-embedding-rows {name!r}: rows {bad} out of range "
                f"(the parameter has {param.shape[0]} rows)"
            )

    scope = TrainScope()
    for name, param in named:
        if name in rows:
            scope.rows.append((name, param, rows[name]))
        elif dp_frozen(name):
            scope.frozen.append(name)
        elif not patterns or any(pattern_matches(name, p) for p in patterns):
            scope.full.append((name, param))
        else:
            scope.frozen.append(name)
    if not scope.full and not scope.rows:
        raise ValueError(
            "--train-only / --train-embedding-rows leave no generator parameter to train"
        )
    return scope


def apply_requires_grad(named: Sequence, scope: TrainScope) -> None:
    """Set ``requires_grad`` of every generator parameter from *scope*."""
    trained = {id(param) for _, param in scope.named_params()}
    for _, param in named:
        param.requires_grad = id(param) in trained


def row_mask_hook(num_rows: int, rows: Sequence[int]):
    """Gradient hook that keeps *rows* and writes zero to every other row.

    ``torch.where`` instead of a multiplication: a non-finite gradient on an
    unselected row must not survive as ``nan * 0``.
    """
    mask_cpu = torch.zeros(num_rows, dtype=torch.bool)
    mask_cpu[list(rows)] = True
    cache: dict = {}

    def hook(grad):
        mask = cache.get(grad.device)
        if mask is None:
            mask = cache[grad.device] = mask_cpu.to(grad.device)
        shape = (-1,) + (1,) * (grad.dim() - 1)
        return torch.where(
            mask.view(shape),
            grad,
            torch.zeros((), dtype=grad.dtype, device=grad.device),
        )

    return hook


def describe(scope: TrainScope) -> str:
    full = sum(p.numel() for _, p in scope.full)
    rows = ", ".join(f"{name} rows {r}" for name, _, r in scope.rows)
    return (
        f"{len(scope.full)} parameter(s) / {full} value(s) trained in full"
        + (f"; rows only: {rows}" if rows else "")
        + f"; {len(scope.frozen)} generator parameter(s) frozen"
    )
