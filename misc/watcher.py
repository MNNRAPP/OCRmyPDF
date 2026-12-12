#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2019 Ian Alexander <https://github.com/ianalexander>
# SPDX-FileCopyrightText: 2020 James R Barlow <https://github.com/jbarlow83>
# SPDX-License-Identifier: MIT

"""Watch a directory for new PDFs and OCR them."""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any

import pikepdf
import typer
from dotenv import load_dotenv
from watchdog.events import PatternMatchingEventHandler
from watchdog.observers import Observer
from watchdog.observers.polling import PollingObserver

import ocrmypdf

load_dotenv()


# pylint: disable=logging-format-interpolation
app = typer.Typer(name="ocrmypdf-watcher")

log = logging.getLogger('ocrmypdf-watcher')


class LoggingLevelEnum(str, Enum):
    """Enum for logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def get_output_path(root: Path, basename: str, output_dir_year_month: bool) -> Path:
    assert '/' not in basename, "basename must not contain '/'"
    if output_dir_year_month:
        today = datetime.today()
        output_directory_year_month = root / str(today.year) / f'{today.month:02d}'
        if not output_directory_year_month.exists():
            output_directory_year_month.mkdir(parents=True, exist_ok=True)
        output_path = Path(output_directory_year_month) / Path(basename).with_suffix(
            '.pdf'
        )
    else:
        output_path = root / Path(basename).with_suffix('.pdf')
    return output_path


class InputFile:
    """A regular file inside the input directory, opened without following links.

    Anyone who can write to the input directory controls what appears there,
    so every read goes through the file descriptor opened here rather than
    through the path, which could be replaced by a symlink at any time.
    """

    def __init__(self, input_dir: Path, file_path: Path):  # noqa: D107
        self.path = file_path
        self.name = file_path.name
        self.fd = -1
        self.dir_fd = -1
        try:
            relative = file_path.relative_to(input_dir)
        except ValueError as e:
            raise PermissionError(f"{file_path} is not inside {input_dir}") from e
        if not relative.parts or '..' in relative.parts:
            raise PermissionError(f"{file_path} is not inside {input_dir}")
        try:
            self.dir_fd = os.open(
                input_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
            )
            for part in relative.parts[:-1]:
                parent_fd = os.open(
                    part,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                    dir_fd=self.dir_fd,
                )
                os.close(self.dir_fd)
                self.dir_fd = parent_fd
            # O_NONBLOCK keeps a FIFO from stalling the watcher; it has no
            # effect on regular files.
            self.fd = os.open(
                file_path,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            )
            st = os.fstat(self.fd)
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError(f"{file_path} is not a regular file")
            if st.st_nlink != 1:
                raise PermissionError(f"{file_path} has other hard links")
            self.identity = (st.st_dev, st.st_ino)
            self.verify()
        except BaseException:
            self.close()
            raise

    def verify(self) -> None:
        """Refuse if the name in the input directory is no longer this file."""
        st = os.stat(self.name, dir_fd=self.dir_fd, follow_symlinks=False)
        if (st.st_dev, st.st_ino) != self.identity or not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"{self.path} was replaced")

    def copy_to(self, dest: Path) -> None:
        offset = 0
        with open(dest, 'wb') as out:
            while chunk := os.pread(self.fd, 1024 * 1024, offset):
                out.write(chunk)
                offset += len(chunk)

    def unlink(self) -> None:
        self.verify()
        os.unlink(self.name, dir_fd=self.dir_fd)

    def close(self) -> None:
        for fd in (self.fd, self.dir_fd):
            if fd >= 0:
                os.close(fd)
        self.fd = self.dir_fd = -1


def wait_for_file_ready(
    input_file: InputFile,
    snapshot: Path,
    poll_new_file_seconds: int,
    retries_loading_file: int,
):
    # This loop waits to make sure that the file is completely loaded on
    # disk before attempting to read. Docker sometimes will publish the
    # watchdog event before the file is actually fully on disk, causing
    # pikepdf to fail.

    file_path = input_file.path
    tries = retries_loading_file + 1
    while tries:
        try:
            input_file.copy_to(snapshot)
            with pikepdf.Pdf.open(snapshot) as pdf:
                log.debug(f"{file_path} ready with {pdf.pages} pages")
                return True
        except (FileNotFoundError, OSError) as e:
            log.info(f"File {file_path} is not ready yet")
            log.debug("Exception was", exc_info=e)
            time.sleep(poll_new_file_seconds)
            tries -= 1
        except pikepdf.PdfError as e:
            log.info(f"File {file_path} is not full written yet")
            log.debug("Exception was", exc_info=e)
            time.sleep(poll_new_file_seconds)
            tries -= 1

    return False


def execute_ocrmypdf(
    *,
    file_path: Path,
    input_dir: Path | None = None,
    archive_dir: Path,
    output_dir: Path,
    ocrmypdf_kwargs: dict[str, Any],
    on_success_delete: bool,
    on_success_archive: bool,
    poll_new_file_seconds: int,
    retries_loading_file: int,
    output_dir_year_month: bool,
):
    log.info("-" * 20)
    try:
        input_file = InputFile(
            input_dir if input_dir is not None else file_path.parent, file_path
        )
    except OSError as e:
        log.warning(f'Skipping {file_path}: {e}')
        return
    try:
        with tempfile.TemporaryDirectory(prefix='ocrmypdf-watcher-') as tmpdir:
            snapshot = Path(tmpdir) / f'input{file_path.suffix}'
            _ocr_input_file(
                input_file=input_file,
                snapshot=snapshot,
                archive_dir=archive_dir,
                output_dir=output_dir,
                ocrmypdf_kwargs=ocrmypdf_kwargs,
                on_success_delete=on_success_delete,
                on_success_archive=on_success_archive,
                poll_new_file_seconds=poll_new_file_seconds,
                retries_loading_file=retries_loading_file,
                output_dir_year_month=output_dir_year_month,
            )
    finally:
        input_file.close()


def _ocr_input_file(
    *,
    input_file: InputFile,
    snapshot: Path,
    archive_dir: Path,
    output_dir: Path,
    ocrmypdf_kwargs: dict[str, Any],
    on_success_delete: bool,
    on_success_archive: bool,
    poll_new_file_seconds: int,
    retries_loading_file: int,
    output_dir_year_month: bool,
):
    file_path = input_file.path
    log.info(f'New file: {file_path}. Waiting until fully written...')
    if not wait_for_file_ready(
        input_file, snapshot, poll_new_file_seconds, retries_loading_file
    ):
        log.info(f"Gave up waiting for {file_path} to become ready")
        return
    output_path = get_output_path(output_dir, file_path.name, output_dir_year_month)
    log.info(f'Attempting to OCRmyPDF to: {output_path}')

    log.debug(
        f'OCRmyPDF input_file={file_path} output_file={output_path} '
        f'kwargs: {ocrmypdf_kwargs}'
    )
    exit_code = ocrmypdf.ocr(
        input_file=snapshot,
        output_file=output_path,
        **ocrmypdf_kwargs,
    )
    if exit_code == 0:
        try:
            if on_success_delete:
                log.info(f'OCR is done. Deleting: {file_path}')
                input_file.unlink()
            elif on_success_archive:
                log.info(f'OCR is done. Archiving {file_path.name} to {archive_dir}')
                input_file.verify()
                shutil.move(file_path, f'{archive_dir}/{file_path.name}')
            else:
                log.info('OCR is done')
        except PermissionError as e:
            log.warning(f'Leaving {file_path} in place: {e}')
    else:
        log.info('OCR is done')


class HandleObserverEvent(PatternMatchingEventHandler):
    def __init__(  # noqa: D107
        self,
        patterns=None,
        ignore_patterns=None,
        ignore_directories=False,
        case_sensitive=False,
        settings={},
        input_dir: Path | None = None,
    ):
        super().__init__(
            patterns=patterns,
            ignore_patterns=ignore_patterns,
            ignore_directories=ignore_directories,
            case_sensitive=case_sensitive,
        )
        self._settings = settings
        self._input_dir = input_dir

    def on_any_event(self, event):
        if event.event_type in ['created']:
            execute_ocrmypdf(
                file_path=Path(os.path.abspath(event.src_path)),
                input_dir=self._input_dir,
                **self._settings,
            )


@app.command()
def main(
    input_dir: Annotated[
        Path,
        typer.Argument(
            envvar='OCR_INPUT_DIRECTORY',
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            resolve_path=True,
        ),
    ] = '/input',
    output_dir: Annotated[
        Path,
        typer.Argument(
            envvar='OCR_OUTPUT_DIRECTORY',
            exists=True,
            file_okay=False,
            dir_okay=True,
            writable=True,
            resolve_path=True,
        ),
    ] = '/output',
    archive_dir: Annotated[
        Path,
        typer.Argument(
            envvar='OCR_ARCHIVE_DIRECTORY',
            exists=True,
            file_okay=False,
            dir_okay=True,
            writable=True,
            resolve_path=True,
        ),
    ] = '/processed',
    output_dir_year_month: Annotated[
        bool,
        typer.Option(
            envvar='OCR_OUTPUT_DIRECTORY_YEAR_MONTH',
            help='Create a subdirectory in the output directory for each year/month',
        ),
    ] = False,
    on_success_delete: Annotated[
        bool,
        typer.Option(
            envvar='OCR_ON_SUCCESS_DELETE',
            help='Delete the input file after successful OCR',
        ),
    ] = False,
    on_success_archive: Annotated[
        bool,
        typer.Option(
            envvar='OCR_ON_SUCCESS_ARCHIVE',
            help='Archive the input file after successful OCR',
        ),
    ] = False,
    deskew: Annotated[
        bool,
        typer.Option(
            envvar='OCR_DESKEW',
            help='Deskew the input file before OCR',
        ),
    ] = False,
    ocr_json_settings: Annotated[
        str,
        typer.Option(
            envvar='OCR_JSON_SETTINGS',
            help='JSON settings to pass to OCRmyPDF (JSON string or file path)',
        ),
    ] = None,
    poll_new_file_seconds: Annotated[
        int,
        typer.Option(
            envvar='OCR_POLL_NEW_FILE_SECONDS',
            help='Seconds to wait before polling a new file',
            min=0,
        ),
    ] = 1,
    use_polling: Annotated[
        bool,
        typer.Option(
            envvar='OCR_USE_POLLING',
            help='Use polling instead of filesystem events',
        ),
    ] = False,
    retries_loading_file: Annotated[
        int,
        typer.Option(
            envvar='OCR_RETRIES_LOADING_FILE',
            help='Number of times to retry loading a file before giving up',
            min=0,
        ),
    ] = 5,
    loglevel: Annotated[
        LoggingLevelEnum,
        typer.Option(
            envvar='OCR_LOGLEVEL',
            help='Logging level',
        ),
    ] = LoggingLevelEnum.INFO,
    patterns: Annotated[
        str,
        typer.Option(
            envvar='OCR_PATTERNS',
            help='File patterns to watch',
        ),
    ] = '*.pdf,*.PDF',
):
    ocrmypdf.configure_logging(
        verbosity=(
            ocrmypdf.Verbosity.default
            if loglevel != LoggingLevelEnum.DEBUG
            else ocrmypdf.Verbosity.debug
        ),
        manage_root_logger=True,
    )
    log.setLevel(loglevel.value)
    log.info(
        f"Starting OCRmyPDF watcher with config:\n"
        f"Input Directory: {input_dir}\n"
        f"Output Directory: {output_dir}\n"
        f"Output Directory Year & Month: {output_dir_year_month}\n"
        f"Archive Directory: {archive_dir}"
    )
    log.info(
        f"INPUT_DIRECTORY: {input_dir}\n"
        f"OUTPUT_DIRECTORY: {output_dir}\n"
        f"ARCHIVE_DIRECTORY: {archive_dir}\n"
        f"OUTPUT_DIRECTORY_YEAR_MONTH: {output_dir_year_month}\n"
        f"ON_SUCCESS_DELETE: {on_success_delete}\n"
        f"ON_SUCCESS_ARCHIVE: {on_success_archive}\n"
        f"DESKEW: {deskew}\n"
        f"ARGS: {ocr_json_settings}\n"
        f"POLL_NEW_FILE_SECONDS: {poll_new_file_seconds}\n"
        f"RETRIES_LOADING_FILE: {retries_loading_file}\n"
        f"USE_POLLING: {use_polling}\n"
        f"LOGLEVEL: {loglevel.value}"
    )

    if ocr_json_settings and Path(ocr_json_settings).exists():
        json_settings = json.loads(Path(ocr_json_settings).read_text())
    else:
        json_settings = json.loads(ocr_json_settings or '{}')

    if 'input_file' in json_settings or 'output_file' in json_settings:
        log.error(
            'OCR_JSON_SETTINGS (--ocr-json-settings) may not specify input/output file'
        )
        sys.exit(1)

    handler = HandleObserverEvent(
        input_dir=input_dir,
        patterns=patterns.split(','),
        settings={
            'archive_dir': archive_dir,
            'output_dir': output_dir,
            'ocrmypdf_kwargs': json_settings | {'deskew': deskew},
            'on_success_delete': on_success_delete,
            'on_success_archive': on_success_archive,
            'poll_new_file_seconds': poll_new_file_seconds,
            'retries_loading_file': retries_loading_file,
            'output_dir_year_month': output_dir_year_month,
        },
    )
    if use_polling:
        observer = PollingObserver()
    else:
        observer = Observer()
    observer.schedule(handler, input_dir, recursive=True)
    observer.start()
    typer.echo(f"Watching {input_dir} for new PDFs. Press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(30)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    app()
