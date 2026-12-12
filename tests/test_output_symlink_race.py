# SPDX-FileCopyrightText: 2026 OCRmyPDF contributors
# SPDX-License-Identifier: MPL-2.0

"""Symlink races on the finished OCR file.

OCRmyPDF decides the output path is writable, then later publishes the finished
PDF by reopening that path. These tests fail while that publish follows a
symlink. They pass when the directory entry is replaced without following one,
including when the symlink is created only after every lookup of the path.
"""

from __future__ import annotations

import argparse
import builtins
import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from ocrmypdf._pipeline import copy_final
from ocrmypdf._validation import check_requested_output_file

pytestmark = pytest.mark.skipif(os.name == "nt", reason="needs POSIX symlinks")

SECRET = b"victim-only-bytes"
PDF_BYTES = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
SIDECAR_BYTES = b"recognized text\n"


class _Snapshot:
    def __init__(self, path: Path):
        info = path.stat()
        self.inode = info.st_ino
        self.device = info.st_dev
        self.bytes = path.read_bytes()


def _snapshot(path: Path) -> _Snapshot:
    return _Snapshot(path)


def _paths(tmp_path: Path, output_name: str) -> tuple[Path, Path, Path]:
    """Shared output directory, a private target, and the finished bytes."""
    shared = tmp_path / "shared-output"
    private = tmp_path / "private"
    shared.mkdir()
    private.mkdir()
    # mkdir() applies the process umask, so set the shared directory mode
    # explicitly. 0o1777 is the sticky world-writable directory in the attack.
    shared.chmod(0o1777)
    private.chmod(0o700)
    target = private / "victim.dat"
    target.write_bytes(SECRET)
    target.chmod(0o600)
    finished = private / "finished.bin"
    output = shared / output_name
    return output, target, finished


def _assert_target_untouched(target: Path, before: _Snapshot) -> None:
    info = target.lstat()
    assert not stat.S_ISLNK(info.st_mode)
    assert info.st_ino == before.inode
    assert info.st_dev == before.device
    assert target.read_bytes() == before.bytes


def _assert_published(
    output: Path, target: Path, before: _Snapshot, payload: bytes
) -> None:
    """The output name holds the payload and the symlink target was not written."""
    _assert_target_untouched(target, before)
    info = output.lstat()
    assert not stat.S_ISLNK(info.st_mode)
    assert stat.S_ISREG(info.st_mode)
    assert output.read_bytes() == payload
    assert not os.path.samefile(output, target)


def _plant(output: Path, target: Path) -> None:
    """Point the output name at the victim file, as another local user would."""
    if output.is_symlink():
        try:
            if os.path.samefile(output, target):
                return
        except OSError:
            pass
        output.unlink()
    elif output.exists():
        output.unlink()
    output.symlink_to(os.path.abspath(target))


def _same_final_path(candidate, output: Path) -> bool:
    try:
        text = os.fspath(candidate)
    except TypeError:
        return False
    return os.path.abspath(text) == os.path.abspath(output)


@contextmanager
def _attacker_wins_publish_race(output: Path, target: Path) -> Iterator[None]:
    """Replace the output name with a symlink immediately before it is published.

    The swap runs inside open/rename of that exact path, after any earlier
    stat or writability check has already returned. rename of the directory
    entry still publishes safely; opening the name follows the symlink.
    """
    real_open = builtins.open
    real_os_open = os.open
    real_replace = os.replace
    real_rename = os.rename

    def plant_if_output(candidate) -> None:
        if _same_final_path(candidate, output):
            _plant(output, target)

    def wrapped_open(file, mode="r", *args, **kwargs):
        mode_text = mode if isinstance(mode, str) else ""
        if any(flag in mode_text for flag in ("w", "a", "x", "+")):
            plant_if_output(file)
        return real_open(file, mode, *args, **kwargs)

    def wrapped_os_open(path, flags, mode=0o777, *, dir_fd=None):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND):
            plant_if_output(path)
        return real_os_open(path, flags, mode, dir_fd=dir_fd)

    def wrapped_replace(src, dst, *args, **kwargs):
        plant_if_output(dst)
        return real_replace(src, dst, *args, **kwargs)

    def wrapped_rename(src, dst, *args, **kwargs):
        plant_if_output(dst)
        return real_rename(src, dst, *args, **kwargs)

    builtins.open = wrapped_open
    os.open = wrapped_os_open
    os.replace = wrapped_replace
    os.rename = wrapped_rename
    try:
        yield
    finally:
        builtins.open = real_open
        os.open = real_os_open
        os.replace = real_replace
        os.rename = real_rename


def _publish(finished: Path, output: Path, original: Path | None) -> None:
    # The CLI passes the output path as a string. Match that.
    copy_final(finished, os.fspath(output), original)


@pytest.fixture
def original_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "input.pdf"
    path.write_bytes(PDF_BYTES)
    return path


def test_regular_output_file_is_replaced(tmp_path: Path, original_pdf: Path) -> None:
    """A normal, non-symlink output path still receives the finished file."""
    output, _target, finished = _paths(tmp_path, "out.pdf")
    finished.write_bytes(PDF_BYTES)
    output.write_bytes(b"old")
    _publish(finished, output, original_pdf)
    assert output.is_file()
    assert not output.is_symlink()
    assert output.read_bytes() == PDF_BYTES


def test_symlink_planted_after_writability_check_is_not_followed(
    tmp_path: Path, original_pdf: Path
) -> None:
    """Attack path: check creates and deletes the name, then a symlink appears.

    ``_run_pipeline`` calls ``check_requested_output_file`` and, after OCR,
    ``copy_final`` on ``options.output_file``. The name is free in between.
    """
    output, target, finished = _paths(tmp_path, "out.pdf")
    finished.write_bytes(PDF_BYTES)
    before = _snapshot(target)
    options = argparse.Namespace(output_file=os.fspath(output))

    check_requested_output_file(options)

    # The check claimed the name and then released it.
    assert not output.exists()
    assert not output.is_symlink()
    _assert_target_untouched(target, before)

    _plant(output, target)
    _publish(finished, output, original_pdf)
    _assert_published(output, target, before, PDF_BYTES)


def test_symlink_swapped_at_publish_is_not_followed(
    tmp_path: Path, original_pdf: Path
) -> None:
    """A lookup of the output path between the check and the write is not enough.

    The symlink is created only when the final path is opened or renamed, so a
    second stat or ``is_file_writable`` call still loses to the publish.
    """
    output, target, finished = _paths(tmp_path, "out.pdf")
    finished.write_bytes(PDF_BYTES)
    before = _snapshot(target)
    options = argparse.Namespace(output_file=os.fspath(output))

    check_requested_output_file(options)
    assert not output.exists()
    _assert_target_untouched(target, before)

    with _attacker_wins_publish_race(output, target):
        _publish(finished, output, original_pdf)
    _assert_published(output, target, before, PDF_BYTES)


def test_preexisting_symlink_is_replaced_not_followed(
    tmp_path: Path, original_pdf: Path
) -> None:
    """A symlink already at the output name is not a writable claim on its target."""
    output, target, finished = _paths(tmp_path, "out.pdf")
    finished.write_bytes(PDF_BYTES)
    _plant(output, target)
    before = _snapshot(target)
    options = argparse.Namespace(output_file=os.fspath(output))

    check_requested_output_file(options)
    _assert_target_untouched(target, before)

    _publish(finished, output, original_pdf)
    _assert_published(output, target, before, PDF_BYTES)


@pytest.mark.parametrize("original", ["input", "none"])
def test_sidecar_symlink_is_not_followed(
    tmp_path: Path, original_pdf: Path, original: str
) -> None:
    """``exec_concurrent`` publishes ``options.sidecar`` through ``copy_final``."""
    output, target, finished = _paths(tmp_path, "out.txt")
    finished.write_bytes(SIDECAR_BYTES)
    before = _snapshot(target)
    _plant(output, target)
    original_file = original_pdf if original == "input" else None

    _publish(finished, output, original_file)
    _assert_published(output, target, before, SIDECAR_BYTES)


def test_hocr_final_publish_symlink_is_not_followed(tmp_path: Path) -> None:
    """``run_hocr_to_ocr_pdf_pipeline`` publishes with ``copy_final(..., None)``."""
    output, target, finished = _paths(tmp_path, "out.pdf")
    finished.write_bytes(PDF_BYTES)
    before = _snapshot(target)
    _plant(output, target)

    _publish(finished, output, None)
    _assert_published(output, target, before, PDF_BYTES)


def test_sidecar_swapped_at_publish_is_not_followed(tmp_path: Path) -> None:
    """The sidecar publish loses the same check-then-open race."""
    output, target, finished = _paths(tmp_path, "out.txt")
    finished.write_bytes(SIDECAR_BYTES)
    before = _snapshot(target)

    with _attacker_wins_publish_race(output, target):
        _publish(finished, output, None)
    _assert_published(output, target, before, SIDECAR_BYTES)
