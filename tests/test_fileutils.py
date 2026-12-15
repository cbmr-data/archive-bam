# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import gzip
import io
from pathlib import Path

import pytest

import archive_bam.fileutils
from archive_bam.fileutils import open_ro

DATA = "@r1\nACGT\n+\nIIII\n"


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(DATA.encode(), id="plain"),
        pytest.param(gzip.compress(DATA.encode()), id="gzip"),
        pytest.param(b"", id="empty"),
        pytest.param(b"\x1f", id="partial-gzip-magic"),
    ],
)
def test_open_ro(tmp_path: Path, data: bytes) -> None:
    filename = tmp_path / "reads.fq"
    filename.write_bytes(data)

    expected = data.decode() if not data.startswith(b"\x1f\x8b") else DATA
    with open_ro(filename) as handle:
        assert handle.read() == expected


def test_open_ro__closes_file_on_close(tmp_path: Path) -> None:
    filename = tmp_path / "reads.fq.gz"
    filename.write_bytes(gzip.compress(DATA.encode()))

    handle = open_ro(filename)
    assert isinstance(handle, io.TextIOWrapper)
    gzip_handle = handle.buffer
    assert isinstance(gzip_handle, archive_bam.fileutils._IGzipFile)
    raw_handle = gzip_handle.fileobj
    assert isinstance(raw_handle, io.BufferedReader)

    handle.close()
    assert gzip_handle.closed
    assert raw_handle.closed


def test_open_ro__closes_file_on_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    filename = tmp_path / "reads.fq.gz"
    filename.write_bytes(gzip.compress(DATA.encode()))
    handles: list[io.BufferedReader] = []

    class _FailingGzipFile:
        def __init__(self, *, fileobj: io.BufferedReader, mode: str) -> None:
            assert mode == "rb"
            handles.append(fileobj)
            raise OSError("simulated error")

    monkeypatch.setattr(archive_bam.fileutils, "_IGzipFile", _FailingGzipFile)

    with pytest.raises(OSError, match="simulated error"):
        open_ro(filename)

    (handle,) = handles
    assert handle.closed


@pytest.mark.parametrize("compressed", [False, True])
def test_open_ro__lines_are_only_terminated_by_lf(
    tmp_path: Path,
    *,
    compressed: bool,
) -> None:
    data = b"@r1\rmeta\r\nAC\rGT\n+\r\n\rIIII"
    filename = tmp_path / "reads.fq"
    filename.write_bytes(gzip.compress(data) if compressed else data)

    with open_ro(filename) as handle:
        assert handle.readlines() == ["@r1\rmeta\r\n", "AC\rGT\n", "+\r\n", "\rIIII"]


@pytest.mark.parametrize("compressed", [False, True])
def test_open_ro__non_ascii_bytes_are_preserved(
    tmp_path: Path,
    *,
    compressed: bool,
) -> None:
    data = bytes(range(256))
    filename = tmp_path / "reads.fq"
    filename.write_bytes(gzip.compress(data) if compressed else data)

    with open_ro(filename) as handle:
        text = handle.read()

    assert text[:128] == data[:128].decode("ascii")
    assert all(0xDC80 <= ord(it) <= 0xDCFF for it in text[128:])
    assert text.encode("ascii", "surrogateescape") == data


def test_open_ro__encoding_does_not_depend_on_the_locale(tmp_path: Path) -> None:
    filename = tmp_path / "reads.fq"
    filename.write_bytes(DATA.encode())

    with open_ro(filename) as handle:
        assert isinstance(handle, io.TextIOWrapper)
        assert (handle.encoding, handle.errors) == ("ascii", "surrogateescape")
