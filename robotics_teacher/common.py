"""Small, strict primitives shared across the admission and release boundaries."""
import hashlib
import json
import math
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(value, label, maximum=2**24):
    require(isinstance(value, str) and value.strip() and "\x00" not in value,
            f"missing or invalid {label}")
    require(len(value.encode("utf-8")) <= maximum, f"{label} too long")
    return value


def identifier(value, label="id"):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,95}", string(value, label)),
            f"invalid {label}")
    return value


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False) + "\n").encode()


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def decode(raw):
    obj = json.loads(raw, object_pairs_hook=_unique)
    encode(obj)  # Reject non-finite floats and unpaired surrogates.
    return obj


def local(root, name):
    """Only existing ordinary files below root. Never follow input symlinks."""
    path = Path(string(name, "path"))
    require(not path.is_absolute() and ".." not in path.parts, "path escapes root")
    here = root
    for part in path.parts:
        here = here / part
        require(not here.is_symlink(), "symlink in path")
    require(here.is_file(), f"expected file: {name}")
    return here


def pinned(root, ref):
    require(type(ref) is dict, "missing file declaration")
    path = local(root, ref.get("path"))
    require(0 < path.stat().st_size <= 64 * 1024**2, "expected 1 byte to 64 MiB per file")
    raw = path.read_bytes()
    require(digest(raw) == ref.get("sha256"), f"pin mismatch: {path.name}")
    return raw
