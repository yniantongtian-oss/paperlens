"""Disk cache for model responses.

The key includes a resolved endpoint for configurable backends. Fixed
backends retain their original length-prefixed three-field keys.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path


def cache_key(prompt: str, backend: str, model: str, *, endpoint: str | None = None) -> str:
    """Return the response key for this prompt, model and endpoint."""
    digest = hashlib.sha256()
    fields = [prompt, backend, model]
    if endpoint is not None:
        fields.append(endpoint)
    for part in fields:
        encoded = part.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def cache_dir() -> Path:
    """Directory that holds cached responses.

    ``PAPERLENS_CACHE`` wins, then ``$XDG_CACHE_HOME/paperlens``, then
    ``~/.cache/paperlens``.
    """
    override = os.environ.get("PAPERLENS_CACHE", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg) if xdg else Path.home() / ".cache"
    return root / "paperlens"


def load_cached(
    prompt: str, backend: str, model: str, *, endpoint: str | None = None
) -> str | None:
    """Return a cached response, or ``None`` when there is no entry."""
    path = cache_dir() / cache_key(prompt, backend, model, endpoint=endpoint)
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"[!] Could not read cache: {exc}", file=sys.stderr)
        return None


def store_cached(
    prompt: str, backend: str, model: str, text: str, *, endpoint: str | None = None
) -> None:
    """Write *text* under the same key used on lookup."""
    directory = cache_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / cache_key(prompt, backend, model, endpoint=endpoint)
        temporary = directory / f".{path.name}.tmp"
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        print(f"[!] Could not write cache: {exc}", file=sys.stderr)
