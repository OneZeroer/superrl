from __future__ import annotations

import os
from pathlib import Path

from superrl.runtime.fsutil import exists, extended_fs_path, is_file, mkdir, write_text


def test_extended_fs_path_is_absolute(tmp_path: Path):
    converted = extended_fs_path(tmp_path / "notes.txt")
    if os.name == "nt":
        assert converted.startswith("\\\\?\\")
        assert os.path.isabs(converted[4:])
        return
    assert os.path.isabs(converted)


def test_write_text_beyond_legacy_max_path(tmp_path: Path):
    deep = tmp_path
    while len(str(deep)) < 240:
        deep = deep / ("d" * 24)
    mkdir(deep, parents=True, exist_ok=True)
    target = deep / f"{'f' * 24}.json"
    assert len(str(target)) > 260

    write_text(target, '{"ok": true}\n')

    assert exists(target)
    assert is_file(target)
