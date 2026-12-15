# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
"""Fault injection: corrupt inputs, I/O errors, and interrupts must result in errors"""

import errno
import logging
import os
import struct
from collections.abc import Buffer, Iterator, Sequence
from pathlib import Path
from typing import Self, override
from unittest.mock import Mock

import pysam
import pytest
from isal.igzip import IGzipFile

import archive_bam.archive
import archive_bam.commands.archive
from archive_bam.archive import (
    ArchiveWriter,
    UnarchivalError,
    create_alignment_archive,
)

from .pipeline import Dataset, Environment, Simulator, Template
from .testutils import BGZF_EOF, run_cli, run_main


@pytest.fixture(scope="module")
def simulator() -> Simulator:
    return Simulator(seed=7)


@pytest.fixture(scope="module")
def templates(simulator: Simulator) -> list[Template]:
    # enough reads for multiple BGZF blocks
    return simulator.se_templates() * 10


@pytest.fixture
def dataset(tmp_path: Path, simulator: Simulator, templates: list[Template]) -> Dataset:
    return Dataset.build(tmp_path, simulator, templates, Environment())


@pytest.fixture
def archive(tmp_path: Path, dataset: Dataset) -> Path:
    archive = tmp_path / "archive.bam"
    run_main("archive", *dataset.archive_args, "--output", archive)

    return archive


def _exception_trail(error: BaseException | None) -> str:
    """Returns the message of an exception and any exceptions it was raised from"""
    messages: list[str] = []
    while error is not None:
        messages.append(str(error))
        error = error.__context__

    return "\n".join(messages)


def _bgzf_blocks(data: bytes) -> Iterator[tuple[int, int]]:
    """Yields the start and end offset of every BGZF block"""
    offset = 0
    while offset < len(data):
        (bsize,) = struct.unpack_from("<H", data, offset + 16)
        yield offset, offset + bsize + 1
        offset += bsize + 1


def _damage(source: Path, destination: Path, how: str) -> Path:
    data = source.read_bytes()
    blocks = list(_bgzf_blocks(data))
    assert len(blocks) > 3
    assert data[blocks[-1][0] :] == BGZF_EOF

    start, end = blocks[len(blocks) // 2]
    match how:
        case "missing-eof":
            data = data[: blocks[-1][0]]
        case "truncated-file":
            data = data[: (start + end) // 2]
        case "truncated-block":
            data = data[: (start + end) // 2] + BGZF_EOF
        case "corrupt-block":
            data = data[: (start + end) // 2] + b"\xff" + data[(start + end) // 2 + 1 :]
        case "crc-mismatch":
            data = data[: end - 5] + bytes([data[end - 5] ^ 0xFF]) + data[end - 4 :]
        case _:
            raise ValueError(how)

    destination.write_bytes(data)
    return destination


DAMAGE = [
    pytest.param("missing-eof", "no BGZF EOF marker", id="missing-eof"),
    pytest.param("truncated-file", "no BGZF EOF marker", id="truncated-file"),
    pytest.param("truncated-block", "truncated file", id="truncated-block"),
    pytest.param("corrupt-block", "truncated file", id="corrupt-block"),
    pytest.param("crc-mismatch", "truncated file", id="crc-mismatch"),
]


########################################################################################
## Corrupt BAM files


@pytest.mark.slow
@pytest.mark.parametrize(("how", "message"), DAMAGE)
def test_dump__corrupt_archive(
    tmp_path: Path,
    archive: Path,
    how: str,
    message: str,
) -> None:
    damaged = _damage(archive, tmp_path / "damaged.bam", how)

    with pytest.raises(OSError) as error:  # noqa: PT011
        run_main("dump", "--alignment", damaged, "--output-prefix", tmp_path / "dump")

    assert message in _exception_trail(error.value)


@pytest.mark.parametrize("position", ["middle", "last"])
def test_dump__archive_truncated_at_block_boundary(
    tmp_path: Path,
    archive: Path,
    position: str,
) -> None:
    # a valid BAM file, since records do not span BGZF blocks
    data = archive.read_bytes()
    blocks = list(_bgzf_blocks(data))
    assert len(blocks) > 3
    index = len(blocks) // 2 if position == "middle" else len(blocks) - 2
    damaged = tmp_path / "damaged.bam"
    damaged.write_bytes(data[: blocks[index][0]] + BGZF_EOF)

    with pytest.raises(UnarchivalError, match="no summary record found;"):
        run_main("dump", "--alignment", damaged, "--output-prefix", tmp_path / "dump")


@pytest.mark.parametrize(("how", "message"), DAMAGE)
def test_archive__corrupt_alignments(
    tmp_path: Path,
    dataset: Dataset,
    how: str,
    message: str,
) -> None:
    assert dataset.alignment is not None
    damaged = _damage(dataset.alignment, tmp_path / "damaged.bam", how)
    args = [damaged if it == dataset.alignment else it for it in dataset.archive_args]

    with pytest.raises(OSError) as error:  # noqa: PT011
        run_main("archive", *args, "--output", tmp_path / "archive.bam")

    assert message in _exception_trail(error.value)


########################################################################################
## I/O errors


def _no_space_left() -> OSError:
    return OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))


class _FullDiskGzipFile(IGzipFile):
    @override
    def write(self, data: Buffer) -> int:
        raise _no_space_left()


class _FullDiskAlignmentFile:
    def __init__(self, handle: ArchiveWriter) -> None:
        self._handle = handle
        self.header = handle.header

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._handle.close()

    def write(self, _: pysam.AlignedSegment) -> int:
        raise _no_space_left()


def test_dump__no_space_left_on_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, archive: Path
) -> None:
    monkeypatch.setattr("archive_bam.commands.dump.IGzipFile", _FullDiskGzipFile)

    with pytest.raises(OSError, match="No space left on device") as error:
        run_main("dump", "--alignment", archive, "--output-prefix", tmp_path / "dump")

    assert error.value.errno == errno.ENOSPC


@pytest.mark.parametrize("aligned", [True, False])
def test_archive__no_space_left_on_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset: Dataset,
    *,
    aligned: bool,
) -> None:
    def _create(
        filename: str,
        *,
        force: bool,
        arguments: Sequence[str],
        header: pysam.AlignmentHeader | None = None,
        threads: int = 1,
    ) -> _FullDiskAlignmentFile:
        handle = create_alignment_archive(
            filename, force=force, arguments=arguments, header=header, threads=threads
        )
        return _FullDiskAlignmentFile(handle)

    monkeypatch.setattr(
        archive_bam.commands.archive, "create_alignment_archive", _create
    )
    args = dataset.archive_args if aligned else ["--fastq1", dataset.fastqs[0]]

    with pytest.raises(OSError, match="No space left on device") as error:
        run_main("archive", *args, "--output", tmp_path / "archive.bam")

    assert error.value.errno == errno.ENOSPC


def test_dump__read_only_output_directory(tmp_path: Path, archive: Path) -> None:
    output = tmp_path / "output"
    output.mkdir(mode=0o555)

    with pytest.raises(PermissionError):
        run_main("dump", "--alignment", archive, "--output-prefix", output / "dump")

    assert list(output.iterdir()) == []


def test_archive__read_only_output_directory(tmp_path: Path, dataset: Dataset) -> None:
    output = tmp_path / "output"
    output.mkdir(mode=0o555)

    with pytest.raises(OSError, match="Permission denied"):
        run_main("archive", *dataset.archive_args, "--output", output / "archive.bam")

    assert list(output.iterdir()) == []


########################################################################################
## Interrupts


def test_dump__keyboard_interrupt(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    archive: Path,
) -> None:
    _unarchive_record = Mock()
    _unarchive_record.side_effect = KeyboardInterrupt

    monkeypatch.setattr("archive_bam.commands.dump.unarchive_record", _unarchive_record)

    exit_code = run_cli(
        "dump", "--alignment", archive, "--output-prefix", tmp_path / "dump"
    )

    assert exit_code == 130
    assert caplog.record_tuples == [
        ("archive_bam.main", logging.CRITICAL, "terminating due to keyboard interrupt")
    ]


def test_archive__keyboard_interrupt(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dataset: Dataset,
) -> None:
    _archive_se_record = Mock()
    _archive_se_record.side_effect = KeyboardInterrupt

    monkeypatch.setattr(archive_bam.archive, "archive_se_record", _archive_se_record)

    exit_code = run_cli(
        "archive", *dataset.archive_args, "--output", tmp_path / "archive.bam"
    )

    assert exit_code == 130
    assert caplog.record_tuples == [
        ("archive_bam.main", logging.CRITICAL, "terminating due to keyboard interrupt")
    ]
