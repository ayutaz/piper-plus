"""Shared cache path helpers for training audio derivatives."""

from hashlib import sha256
from pathlib import Path


def audio_cache_id(audio_path: str | Path) -> str:
    """Return the cache key shared by normalized audio and its derivatives."""
    return sha256(str(Path(audio_path).absolute()).encode()).hexdigest()
