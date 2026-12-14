"""SHA-256 check for the model file. A joblib file is a pickle: a swapped file runs code on load."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path


class ModelIntegrityError(RuntimeError):
    """The model file has no trusted digest, or its bytes do not match it."""


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_path(model_path: Path) -> Path:
    return model_path.with_name(model_path.name + ".sha256")


def write_digest(model_path: Path) -> Path:
    """Record the digest next to the model when training produces it."""
    dst = digest_path(model_path)
    dst.write_text(f"{sha256_of(model_path)}  {model_path.name}\n")
    return dst


def _expected(model_path: Path, pinned: str) -> str:
    """The pin from the deploy wins: a writer of the volume can rewrite the sidecar file too."""
    if pinned:
        return pinned.strip().lower()
    sidecar = digest_path(model_path)
    if not sidecar.is_file():
        raise ModelIntegrityError(
            f"no digest for {model_path.name}: set NBA_MODEL_SHA256 or provide {sidecar.name}"
        )
    return sidecar.read_text().split()[0].lower()


def verify_model(model_path: Path, pinned: str = "") -> None:
    """Fail closed: raise unless the file's SHA-256 equals the trusted digest."""
    actual = sha256_of(model_path)  # a missing file raises OSError here, as joblib.load would
    if not hmac.compare_digest(actual, _expected(model_path, pinned)):
        raise ModelIntegrityError(f"{model_path.name} does not match its recorded SHA-256")
