"""Filesystem helpers that stay valid on Windows beyond MAX_PATH.

Nested evaluation workspaces plus artifact directories routinely exceed the
legacy 260-character limit when LongPathsEnabled is unset. Prefixing ``\\\\?\\``
lets Win32 file APIs accept those paths without a registry change.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

_WIN_LONG_PREFIX = "\\\\?\\"
_WIN_UNC_PREFIX = "\\\\?\\UNC\\"


def _abspath(path: Path | str) -> str:
    raw = os.fspath(path)
    try:
        return os.path.abspath(raw)
    except OSError:
        joined = raw if os.path.isabs(raw) else os.path.join(os.getcwd(), raw)
        return os.path.normpath(joined)


def strip_extended_prefix(path: Path | str) -> Path:
    raw = os.fspath(path)
    if raw.startswith(_WIN_UNC_PREFIX):
        return Path("\\\\" + raw[len(_WIN_UNC_PREFIX) :])
    if raw.startswith(_WIN_LONG_PREFIX):
        return Path(raw[len(_WIN_LONG_PREFIX) :])
    return Path(raw)


def resolve_path(path: Path | str) -> Path:
    """Absolute path without requiring Windows MAX_PATH."""

    return strip_extended_prefix(_abspath(path))


def extended_fs_path(path: Path | str) -> str:
    """Return an OS path string that Windows can open beyond MAX_PATH."""

    raw = os.fspath(path)
    if os.name != "nt":
        return raw if os.path.isabs(raw) else _abspath(raw)
    if raw.startswith(_WIN_LONG_PREFIX):
        return raw
    absolute = _abspath(raw)
    if absolute.startswith("\\\\") and not absolute.startswith(_WIN_LONG_PREFIX):
        return _WIN_UNC_PREFIX + absolute[2:]
    return _WIN_LONG_PREFIX + absolute


def mkdir(path: Path, *, parents: bool = False, exist_ok: bool = False) -> None:
    target = extended_fs_path(path)
    if parents:
        os.makedirs(target, exist_ok=exist_ok)
        return
    try:
        os.mkdir(target)
    except FileExistsError:
        if not exist_ok:
            raise


def write_text(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    with open(extended_fs_path(path), "w", encoding=encoding) as handle:
        handle.write(text)


def read_text(path: Path, *, encoding: str = "utf-8", errors: str = "strict") -> str:
    with open(extended_fs_path(path), encoding=encoding, errors=errors) as handle:
        return handle.read()


def exists(path: Path) -> bool:
    return os.path.exists(extended_fs_path(path))


def is_file(path: Path) -> bool:
    return os.path.isfile(extended_fs_path(path))


def is_dir(path: Path) -> bool:
    return os.path.isdir(extended_fs_path(path))


def copy_file(source: Path, destination: Path) -> None:
    shutil.copyfile(extended_fs_path(source), extended_fs_path(destination))


def replace(source: Path, destination: Path) -> None:
    os.replace(extended_fs_path(source), extended_fs_path(destination))


def rmtree(path: Path) -> None:
    shutil.rmtree(extended_fs_path(path))


def iterdir(path: Path) -> list[Path]:
    return [path / name for name in os.listdir(extended_fs_path(path))]
