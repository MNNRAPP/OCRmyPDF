# SPDX-FileCopyrightText: 2026 OCRmyPDF contributors
# SPDX-License-Identifier: MPL-2.0

"""The folder watcher must not OCR a symlink.

``misc/watcher.py`` treats a newly created path under the input directory as
the file to OCR. These tests require that a symlink is skipped before any
output is created, including when path metadata observed by a check says the
path is a regular file inside the input directory and the later open would
follow a symlink. A regular PDF that is not a symlink is still processed.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import struct
import time
from pathlib import Path

import pikepdf
import pytest
from watchdog.events import FileCreatedEvent
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

pytest.importorskip("watchdog")

_IN_MODIFY = 0x00000002
_IN_MOVED_FROM = 0x00000040
_IN_MOVED_TO = 0x00000080
_IN_CREATE = 0x00000100
_IN_DELETE = 0x00000200
_IN_NONBLOCK = 0x00000800
_OUTPUT_WATCH_MASK = (
    _IN_MODIFY | _IN_MOVED_FROM | _IN_MOVED_TO | _IN_CREATE | _IN_DELETE
)


def _load_watcher():
    path = Path(__file__).resolve().parents[1] / "misc" / "watcher.py"
    spec = importlib.util.spec_from_file_location("ocrmypdf_watcher_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def watcher():
    return _load_watcher()


def _save_marked_pdf(source: Path, dest: Path, token: str) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with pikepdf.open(source) as pdf:
        pdf.docinfo["/Title"] = token
        pdf.save(dest)
    return dest.read_bytes()


def _handler(
    watcher,
    archive: Path,
    output: Path,
    *,
    year_month: bool = False,
    on_success_delete: bool = False,
    on_success_archive: bool = False,
):
    return watcher.HandleObserverEvent(
        patterns=["*.pdf", "*.PDF"],
        settings={
            "archive_dir": archive,
            "output_dir": output,
            "ocrmypdf_kwargs": {"deskew": False},
            "on_success_delete": on_success_delete,
            "on_success_archive": on_success_archive,
            "poll_new_file_seconds": 1,
            "retries_loading_file": 5,
            "output_dir_year_month": year_month,
        },
    )


class _OutputWatch:
    """Record create, delete, rename, and write events in one directory."""

    def __init__(self, directory: Path):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.inotify_init1.argtypes = [ctypes.c_int]
        libc.inotify_init1.restype = ctypes.c_int
        libc.inotify_add_watch.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        libc.inotify_add_watch.restype = ctypes.c_int
        fd = libc.inotify_init1(_IN_NONBLOCK)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), "inotify_init1")
        watch = libc.inotify_add_watch(
            fd, os.fsencode(directory), ctypes.c_uint32(_OUTPUT_WATCH_MASK)
        )
        if watch < 0:
            err = ctypes.get_errno()
            os.close(fd)
            raise OSError(err, os.strerror(err), str(directory))
        self._fd = fd
        self.events: list[tuple[int, bytes]] = []

    def drain(self) -> list[tuple[int, bytes]]:
        chunks = []
        while True:
            try:
                chunks.append(os.read(self._fd, 65536))
            except BlockingIOError:
                break
        parsed: list[tuple[int, bytes]] = []
        for data in chunks:
            index = 0
            while index + 16 <= len(data):
                _wd, mask, _cookie, length = struct.unpack_from("iIII", data, index)
                name = data[index + 16 : index + 16 + length].split(b"\0", 1)[0]
                index += 16 + length
                parsed.append((mask, name))
        self.events.extend(parsed)
        return parsed

    def close(self) -> None:
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


def _dispatch(handler, path: Path) -> None:
    handler.dispatch(FileCreatedEvent(str(path)))


def _assert_withheld(
    output: Path,
    archive: Path,
    link: Path,
    secret: Path,
    secret_bytes: bytes,
    link_target: str,
    output_watch: _OutputWatch,
    archive_watch: _OutputWatch,
) -> None:
    output_events = output_watch.drain()
    archive_events = archive_watch.drain()
    output_watch.close()
    archive_watch.close()
    assert output_events == [], output_events
    assert archive_events == [], archive_events
    assert list(output.iterdir()) == []
    assert list(archive.iterdir()) == []
    assert secret.read_bytes() == secret_bytes
    assert link.is_symlink()
    assert os.readlink(link) == link_target


def _layout(tmp_path: Path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    archive_dir = tmp_path / "archive"
    secret_dir = tmp_path / "secret"
    for directory in (input_dir, output_dir, archive_dir, secret_dir):
        directory.mkdir()
    return input_dir, output_dir, archive_dir, secret_dir


def _deliver_symlink(
    watcher,
    tmp_path: Path,
    resources: Path,
    *,
    link_rel: str,
    target_kind: str,
    year_month: bool = False,
    on_success_delete: bool = False,
    on_success_archive: bool = False,
    token: str,
) -> None:
    input_dir, output_dir, archive_dir, secret_dir = _layout(tmp_path)
    secret = secret_dir / "hidden.pdf"
    secret_bytes = _save_marked_pdf(resources / "trivial.pdf", secret, token)
    link = input_dir / link_rel
    link.parent.mkdir(parents=True, exist_ok=True)
    if target_kind == "absolute":
        link_target = str(secret)
    elif target_kind == "relative":
        link_target = os.path.relpath(secret, link.parent)
    elif target_kind == "sibling":
        sibling = input_dir / "alice-private.pdf"
        secret_bytes = _save_marked_pdf(resources / "trivial.pdf", sibling, token)
        secret = sibling
        link_target = sibling.name
    else:
        raise AssertionError(target_kind)
    link.symlink_to(link_target)
    handler = _handler(
        watcher,
        archive_dir,
        output_dir,
        year_month=year_month,
        on_success_delete=on_success_delete,
        on_success_archive=on_success_archive,
    )
    output_watch = _OutputWatch(output_dir)
    archive_watch = _OutputWatch(archive_dir)
    try:
        _dispatch(handler, link)
    finally:
        _assert_withheld(
            output_dir,
            archive_dir,
            link,
            secret,
            secret_bytes,
            link_target,
            output_watch,
            archive_watch,
        )


@pytest.mark.parametrize(
    ("link_rel", "target_kind"),
    [
        ("drop.pdf", "absolute"),
        ("drop.pdf", "relative"),
        ("queue/job.pdf", "absolute"),
        ("Scan.PDF", "absolute"),
        ("bob.pdf", "sibling"),
    ],
)
def test_created_symlink_is_not_copied_to_output(
    watcher, tmp_path, resources, link_rel, target_kind
):
    _deliver_symlink(
        watcher,
        tmp_path,
        resources,
        link_rel=link_rel,
        target_kind=target_kind,
        token=f"SYMLINK-TOKEN-{link_rel}-{target_kind}",
    )


def test_year_month_output_is_not_created_for_a_symlink(watcher, tmp_path, resources):
    _deliver_symlink(
        watcher,
        tmp_path,
        resources,
        link_rel="drop.pdf",
        target_kind="absolute",
        year_month=True,
        token="SYMLINK-TOKEN-YEAR-MONTH",
    )


@pytest.mark.parametrize(
    ("on_success_delete", "on_success_archive"),
    [(True, False), (False, True)],
)
def test_success_actions_do_not_publish_or_remove_symlink_target(
    watcher, tmp_path, resources, on_success_delete, on_success_archive
):
    _deliver_symlink(
        watcher,
        tmp_path,
        resources,
        link_rel="drop.pdf",
        target_kind="absolute",
        on_success_delete=on_success_delete,
        on_success_archive=on_success_archive,
        token=f"SYMLINK-TOKEN-SUCCESS-{on_success_delete}-{on_success_archive}",
    )


def _contains_following(path: Path, needle: bytes, opener) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    fd = opener(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        data = b""
        while chunk := os.read(fd, 1024 * 1024):
            data += chunk
    finally:
        os.close(fd)
    return needle in data


def test_metadata_check_cannot_race_ahead_of_the_open(
    watcher, tmp_path, resources, monkeypatch
):
    """A path that checks as a regular file is a symlink by the time it is read.

    The directory entry starts as a regular PDF. The first time that path is
    opened, the entry is replaced with a symlink to a PDF outside the input
    directory before the bytes are read. Lookups made before that open still
    see the regular file, including a lookup repeated immediately before the
    open. Reading the file descriptor returned by that open still yields the
    original PDF. Opening the path again follows the symlink.
    """

    input_dir, output_dir, archive_dir, secret_dir = _layout(tmp_path)
    secret = secret_dir / "hidden.pdf"
    secret_token = b"SYMLINK-TOKEN-CHECK-THEN-OPEN"
    secret_bytes = _save_marked_pdf(
        resources / "trivial.pdf", secret, secret_token.decode()
    )
    drop = input_dir / "drop.pdf"
    _save_marked_pdf(resources / "trivial.pdf", drop, "INNOCENT-CHECK-THEN-OPEN")
    watched = os.path.abspath(drop)
    link_target = str(secret)
    swapped = False
    real_open = os.open

    def _is_watched(candidate) -> bool:
        try:
            text = os.fsdecode(os.fspath(candidate))
        except (TypeError, ValueError):
            return False
        return os.path.abspath(text) == watched

    def _swap() -> None:
        nonlocal swapped
        if swapped or not drop.is_file() or drop.is_symlink():
            return
        os.unlink(drop)
        os.symlink(link_target, drop)
        swapped = True

    def open_then_swap(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if _is_watched(path):
            _swap()
        return fd

    real_pdf_open = pikepdf.Pdf.open

    def pdf_open(filename, *args, **kwargs):
        if _is_watched(filename):
            _swap()
        return real_pdf_open(filename, *args, **kwargs)

    monkeypatch.setattr(os, "open", open_then_swap)
    monkeypatch.setattr(pikepdf.Pdf, "open", pdf_open)

    handler = _handler(watcher, archive_dir, output_dir)
    _dispatch(handler, drop)

    assert swapped
    assert secret.read_bytes() == secret_bytes
    leaked = [
        path
        for path in list(output_dir.rglob("*")) + list(archive_dir.rglob("*"))
        if _contains_following(path, secret_token, real_open)
    ]
    assert leaked == []


def _wait_for_leak(output: Path, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(output.rglob("*")):
            return
        time.sleep(0.2)


@pytest.mark.parametrize("observer_kind", ["inotify", "polling"])
def test_live_watcher_does_not_publish_created_symlink(
    watcher, tmp_path, resources, observer_kind
):
    input_dir, output_dir, archive_dir, secret_dir = _layout(tmp_path)
    secret = secret_dir / "hidden.pdf"
    token = f"SYMLINK-TOKEN-LIVE-{observer_kind}"
    secret_bytes = _save_marked_pdf(resources / "trivial.pdf", secret, token)
    link = input_dir / "drop.pdf"
    link_target = str(secret)
    handler = _handler(watcher, archive_dir, output_dir)
    if observer_kind == "inotify":
        observer = Observer()
    else:
        observer = PollingObserver()
    observer.schedule(handler, str(input_dir), recursive=True)
    output_watch = _OutputWatch(output_dir)
    archive_watch = _OutputWatch(archive_dir)
    observer.start()
    try:
        time.sleep(0.5)
        link.symlink_to(link_target)
        # Long enough for the vulnerable watcher to finish OCR and write output.
        _wait_for_leak(output_dir, timeout=10)
    finally:
        observer.stop()
        observer.join(timeout=5)
        _assert_withheld(
            output_dir,
            archive_dir,
            link,
            secret,
            secret_bytes,
            link_target,
            output_watch,
            archive_watch,
        )


def test_regular_pdf_inside_input_directory_is_processed(watcher, tmp_path, resources):
    input_dir, output_dir, archive_dir, _secret_dir = _layout(tmp_path)
    source = input_dir / "scan.pdf"
    token = "REGULAR-FILE-TOKEN"
    _save_marked_pdf(resources / "trivial.pdf", source, token)
    handler = _handler(watcher, archive_dir, output_dir)
    _dispatch(handler, source)
    produced = output_dir / "scan.pdf"
    assert produced.is_file()
    assert not produced.is_symlink()
    assert token.encode() in produced.read_bytes()
    assert source.is_file()
    assert not source.is_symlink()
