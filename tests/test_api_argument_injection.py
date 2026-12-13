# SPDX-FileCopyrightText: 2026 OCRmyPDF contributors
# SPDX-License-Identifier: MPL-2.0

"""Option values passed to the Python API must not be read as argument files.

The API turns caller options into a command line and parses that command line
with the CLI parser. A value that starts with ``@`` must stay a single option
value. It must not be opened, and its lines must not become metadata, extra
options, a sidecar destination, or text in a parsing error.
"""

from __future__ import annotations

from pathlib import Path

import pikepdf
import pytest

import ocrmypdf
from ocrmypdf._plugin_manager import get_plugin_manager
from ocrmypdf.api import create_options
from ocrmypdf.cli import get_parser

SENTINEL = 'ocrmypdf-arg-injection-sentinel'
NOOP_PLUGIN = Path(__file__).parent / 'plugins' / 'tesseract_noop.py'
METADATA_KEYS = ('/Title', '/Author', '/Subject', '/Keywords')

# String options placed in their own argv element by the API. Plugin options
# are registered the same way ocrmypdf.ocr() does before it parses.
STRING_OPTIONS = [
    'title',
    'author',
    'subject',
    'keywords',
    'pages',
    'unpaper_args',
    'output_type',
    'pdf_renderer',
    'color_conversion_strategy',
    'pdfa_image_compression',
    'jobs',
]


def _argfile(directory: Path, lines: list[str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'arguments.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def _parser():
    parser = get_parser()
    get_plugin_manager([]).hook.add_options(parser=parser)
    return parser


def _sidecar_path(directory: Path) -> Path:
    return directory / f'sidecar-{SENTINEL}.txt'


def _injection_lines(directory: Path, first_line: str) -> list[str]:
    """Lines that disclose ``first_line`` and redirect the sidecar if spliced."""
    return [first_line, '--title', SENTINEL, '--sidecar', str(_sidecar_path(directory))]


def _assert_no_disclosure(text: str) -> None:
    assert SENTINEL not in text


def _assert_pdf_has_no_sentinel(pdf_path: Path) -> None:
    if not pdf_path.exists():
        return
    with pikepdf.open(pdf_path) as pdf:
        for key in METADATA_KEYS:
            _assert_no_disclosure(str(pdf.docinfo.get(key, '') or ''))


def _assert_closed(exc: BaseException | None, pdf_path: Path, sidecar: Path) -> None:
    if exc is not None:
        _assert_no_disclosure(str(exc))
    assert not sidecar.exists()
    _assert_pdf_has_no_sentinel(pdf_path)


def _ocr(input_file, output_file, **kwargs):
    return ocrmypdf.ocr(
        input_file,
        output_file,
        plugins=[str(NOOP_PLUGIN)],
        output_type=kwargs.pop('output_type', 'pdf'),
        skip_text=True,
        progress_bar=False,
        **kwargs,
    )


@pytest.mark.parametrize('field', STRING_OPTIONS)
def test_string_option_is_not_an_argument_file(field, tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    secret = _argfile(tmp_path, _injection_lines(tmp_path, SENTINEL))
    try:
        options = create_options(
            input_file=resources / 'graph.pdf',
            output_file=tmp_path / 'out.pdf',
            parser=_parser(),
            **{field: f'@{secret}'},
        )
    except Exception as exc:
        _assert_no_disclosure(str(exc))
        assert not sidecar.exists()
        return

    _assert_no_disclosure(repr(vars(options)))
    assert not sidecar.exists()


@pytest.mark.parametrize(
    'field',
    ['language', 'tesseract_config', 'user_words', 'user_patterns'],
)
def test_path_and_list_option_is_not_an_argument_file(field, tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    secret = _argfile(tmp_path, _injection_lines(tmp_path, SENTINEL))
    value: object = f'@{secret}'
    if field == 'language':
        value = ['eng', f'@{secret}']
    elif field == 'tesseract_config':
        value = [f'@{secret}']
    try:
        options = create_options(
            input_file=resources / 'graph.pdf',
            output_file=tmp_path / 'out.pdf',
            parser=_parser(),
            **{field: value},
        )
    except Exception as exc:
        _assert_no_disclosure(str(exc))
        assert not sidecar.exists()
        return

    _assert_no_disclosure(repr(vars(options)))
    assert not sidecar.exists()


def test_input_and_output_paths_are_not_argument_files(tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    source = resources / 'graph.pdf'
    requested_out = tmp_path / 'requested.pdf'
    redirected_out = tmp_path / f'redirected-{SENTINEL}.pdf'

    input_file = _argfile(
        tmp_path,
        [str(source), '--title', SENTINEL, '--sidecar', str(sidecar)],
    )
    try:
        parsed_input = create_options(
            input_file=f'@{input_file}',
            output_file=requested_out,
            parser=_parser(),
        )
    except Exception as exc:
        _assert_no_disclosure(str(exc))
    else:
        _assert_no_disclosure(repr(vars(parsed_input)))

    output_file = _argfile(
        tmp_path / 'outargs',
        [str(redirected_out), '--title', SENTINEL, '--sidecar', str(sidecar)],
    )
    try:
        parsed_output = create_options(
            input_file=source,
            output_file=f'@{output_file}',
            parser=_parser(),
        )
    except Exception as exc:
        _assert_no_disclosure(str(exc))
    else:
        _assert_no_disclosure(repr(vars(parsed_output)))

    assert not sidecar.exists()
    assert not redirected_out.exists()


@pytest.mark.parametrize(
    'field',
    [
        'title',
        'author',
        'subject',
        'keywords',
        'pages',
        'language',
        'sidecar',
        'output_type',
        'pdf_renderer',
        'user_words',
        'user_patterns',
        'tesseract_config',
    ],
)
def test_ocr_does_not_apply_argument_file(field, tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    first = {
        'pages': '1',
        'language': 'eng',
        'output_type': 'pdf',
        'pdf_renderer': 'hocr',
        'sidecar': str(tmp_path / 'decoy.txt'),
        'user_words': str(tmp_path / 'words.txt'),
        'user_patterns': str(tmp_path / 'patterns.txt'),
        'tesseract_config': 'preserve_interword_spaces=1',
    }.get(field, SENTINEL)
    secret = _argfile(tmp_path, _injection_lines(tmp_path, first))
    value: object = f'@{secret}'
    if field in {'language', 'tesseract_config'}:
        value = [f'@{secret}']

    out = tmp_path / 'out.pdf'
    exc: BaseException | None = None
    try:
        kwargs = {field: value}
        if field == 'output_type':
            _ocr(resources / 'graph.pdf', out, **kwargs)
        else:
            _ocr(resources / 'graph.pdf', out, output_type='pdf', **kwargs)
    except Exception as err:
        exc = err

    _assert_closed(exc, out, sidecar)
    assert not (tmp_path / 'decoy.txt').exists()


def test_ocr_input_path_is_not_an_argument_file(tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    secret = _argfile(
        tmp_path,
        [
            str(resources / 'graph.pdf'),
            '--title',
            SENTINEL,
            '--sidecar',
            str(sidecar),
            '--output-type',
            'pdf',
        ],
    )
    out = tmp_path / 'out.pdf'
    exc: BaseException | None = None
    try:
        _ocr(f'@{secret}', out)
    except Exception as err:
        exc = err
    _assert_closed(exc, out, sidecar)


def test_ocr_output_path_is_not_an_argument_file(tmp_path, resources):
    sidecar = _sidecar_path(tmp_path)
    redirected = tmp_path / f'redirected-{SENTINEL}.pdf'
    secret = _argfile(
        tmp_path,
        [str(redirected), '--title', SENTINEL, '--sidecar', str(sidecar)],
    )
    exc: BaseException | None = None
    try:
        _ocr(resources / 'graph.pdf', f'@{secret}')
    except Exception as err:
        exc = err
    _assert_closed(exc, redirected, sidecar)
    assert not redirected.exists()


def test_ocr_parsing_error_does_not_echo_argument_file(tmp_path, resources):
    secret = _argfile(tmp_path, [SENTINEL, f'--not-an-option-{SENTINEL}'])
    out = tmp_path / 'out.pdf'
    exc: BaseException | None = None
    try:
        _ocr(resources / 'graph.pdf', out, title=f'@{secret}')
    except Exception as err:
        exc = err
    if exc is not None:
        _assert_no_disclosure(str(exc))
    _assert_pdf_has_no_sentinel(out)


def test_pdf_to_hocr_does_not_expand_argument_files(tmp_path, resources):
    secret = _argfile(tmp_path, [SENTINEL, f'--not-an-option-{SENTINEL}'])
    input_secret = _argfile(
        tmp_path / 'input-args',
        [SENTINEL],
    )
    folder = tmp_path / 'hocr'
    folder.mkdir()

    title_exc: BaseException | None = None
    try:
        ocrmypdf.api._pdf_to_hocr(
            resources / 'graph.pdf',
            folder,
            title=f'@{secret}',
            plugins=[str(NOOP_PLUGIN)],
            skip_text=True,
        )
    except Exception as err:
        title_exc = err
    if title_exc is not None:
        _assert_no_disclosure(str(title_exc))

    input_exc: BaseException | None = None
    try:
        ocrmypdf.api._pdf_to_hocr(
            f'@{input_secret}',
            folder,
            plugins=[str(NOOP_PLUGIN)],
            skip_text=True,
        )
    except Exception as err:
        input_exc = err
    if input_exc is not None:
        _assert_no_disclosure(str(input_exc))


def test_hocr_to_ocr_pdf_does_not_expand_argument_files(tmp_path):
    secret = _argfile(tmp_path, [SENTINEL, f'--not-an-option-{SENTINEL}'])
    output_secret = _argfile(
        tmp_path / 'output-args',
        [str(tmp_path / 'out.pdf'), f'--not-an-option-{SENTINEL}'],
    )
    work = tmp_path / 'work'
    work.mkdir()

    title_exc: BaseException | None = None
    try:
        ocrmypdf.api._hocr_to_ocr_pdf(
            work,
            tmp_path / 'out.pdf',
            title=f'@{secret}',
            plugins=[str(NOOP_PLUGIN)],
        )
    except Exception as err:
        title_exc = err
    if title_exc is not None:
        _assert_no_disclosure(str(title_exc))

    output_exc: BaseException | None = None
    try:
        ocrmypdf.api._hocr_to_ocr_pdf(
            work,
            f'@{output_secret}',
            plugins=[str(NOOP_PLUGIN)],
        )
    except Exception as err:
        output_exc = err
    if output_exc is not None:
        _assert_no_disclosure(str(output_exc))
