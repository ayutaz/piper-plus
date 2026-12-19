"""Acceptance range of the three synthesis scales.

docs/spec/inference-input-contract.toml ``[scales]``: noise_scale and noise_w
are accepted in [0, 5] (0 gives deterministic inference), length_scale in
(0, 5] (0 collapses every duration and yields silence). NaN and infinities
are rejected. Runtimes check the values the caller passes, once, at the
public entry point; values derived inside (SSML ``<prosody rate>``, the
short-text Strategy B reduction) are not checked again.
"""

from __future__ import annotations

import argparse
import math
from typing import NamedTuple


ERROR_PREFIX = "piper-plus: scales: "


class ScaleRange(NamedTuple):
    """One scale's range: ``minimum`` (inclusive or not) to ``maximum``."""

    name: str
    code: str
    minimum: float
    minimum_inclusive: bool
    maximum: float

    def describe(self) -> str:
        lower = "[" if self.minimum_inclusive else "("
        return f"{lower}{self.minimum:g}, {self.maximum:g}]"

    def contains(self, value: float) -> bool:
        if not math.isfinite(value) or value > self.maximum:
            return False
        if self.minimum_inclusive:
            return value >= self.minimum
        return value > self.minimum


NOISE_SCALE_RANGE = ScaleRange(
    "noise_scale", "noise-scale-out-of-range", 0.0, True, 5.0
)
LENGTH_SCALE_RANGE = ScaleRange(
    "length_scale", "length-scale-out-of-range", 0.0, False, 5.0
)
NOISE_W_RANGE = ScaleRange("noise_w", "noise-w-out-of-range", 0.0, True, 5.0)


def scale_error(scale: ScaleRange, value: float) -> str:
    """The contract error message for *value* outside *scale*."""
    return (
        f"{ERROR_PREFIX}{scale.code} "
        f"({scale.name}={value}, expected {scale.describe()})"
    )


def validate_scales(*, noise_scale: float, length_scale: float, noise_w: float) -> None:
    """Raise ``ValueError`` when a scale is outside the contract range."""
    for scale, value in (
        (NOISE_SCALE_RANGE, noise_scale),
        (LENGTH_SCALE_RANGE, length_scale),
        (NOISE_W_RANGE, noise_w),
    ):
        if not scale.contains(float(value)):
            raise ValueError(scale_error(scale, value))


def check_scale_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Stop a CLI at argument parsing when a given scale flag is out of range.

    Unset flags (``None``) fall back to the model config later and are
    checked by :class:`~piper_plus.voice.PiperVoice` at synthesis.
    """
    for scale in (NOISE_SCALE_RANGE, LENGTH_SCALE_RANGE, NOISE_W_RANGE):
        value = getattr(args, scale.name, None)
        if value is not None and not scale.contains(float(value)):
            parser.error(scale_error(scale, value))
