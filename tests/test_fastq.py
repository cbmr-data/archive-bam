# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import gzip
import re
from collections.abc import Iterable
from itertools import combinations_with_replacement
from pathlib import Path
from typing import get_args

import pytest

from archive_bam.bam import array_to_phred33
from archive_bam.checksum import Checksum
from archive_bam.fastq import (
    MATE_SEPARATORS,
    Fastq,
    FASTQError,
    MateSuffix,
    _read_fastq,
    read_fastq_pe,
    read_fastq_se,
)

from .testutils import Compression, write_fastq

READS_1 = [("r1/1 meta data", "ACGTN", "!#5I~"), ("r2/1", "GGCCA", "IIIII")]
READS_2 = [("r1/2 meta data", "TTGCA", "~I5#!"), ("r2/2", "CCA", "III")]


def _summarize(
    reads: Iterable[Fastq],
) -> list[tuple[str, str | None, str | None, str, str | None]]:
    return [
        (read.name, read.mate, read.meta, read.seq, array_to_phred33(read.qual))
        for read in reads
    ]


@pytest.mark.parametrize("compression", get_args(Compression))
def test_read_fastq_se__compression(
    tmp_path: Path,
    compression: Compression,
) -> None:
    filename = write_fastq(tmp_path / "reads.fq.gz", READS_1, compression=compression)

    assert _summarize(read_fastq_se(filename)) == [
        ("r1", "/1", "meta data", "ACGTN", "!#5I~"),
        ("r2", "/1", None, "GGCCA", "IIIII"),
    ]


@pytest.mark.parametrize(
    ("compression_1", "compression_2"),
    tuple(combinations_with_replacement(get_args(Compression), r=2)),
)
def test_read_fastq_pe__compression(
    tmp_path: Path,
    compression_1: Compression,
    compression_2: Compression,
) -> None:
    filename_1: Path = write_fastq(
        tmp_path / "reads_1.fq.gz",
        READS_1,
        compression=compression_1,
    )
    filename_2 = write_fastq(
        tmp_path / "reads_2.fq.gz",
        READS_2,
        compression=compression_2,
    )

    reads = list(read_fastq_pe(filename_1, filename_2))
    assert _summarize(read for read, _ in reads) == [
        ("r1", "/1", "meta data", "ACGTN", "!#5I~"),
        ("r2", "/1", None, "GGCCA", "IIIII"),
    ]
    assert _summarize(read for _, read in reads) == [
        ("r1", "/2", "meta data", "TTGCA", "~I5#!"),
        ("r2", "/2", None, "CCA", "III"),
    ]


########################################################################################
## Checksums


def _checksum(reads: Iterable[bytes]) -> Checksum:
    checksum = Checksum()
    for read in reads:
        checksum.add(read)

    return checksum


def _raw_checksum(reads: Iterable[tuple[str, str, str]]) -> Checksum:
    return _checksum(f"@{h}\n{s}\n+\n{q}\n".encode() for h, s, q in reads)


@pytest.mark.parametrize("mate_suffix", ["auto", "none", "/"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_read_fastq_se__checksum(
    tmp_path: Path,
    newline: str,
    mate_suffix: MateSuffix,
) -> None:
    records = [
        ("r1/1", "ACGTN", "!#5I~"),
        ("r2/2 meta", "GGCCA", "IIIII"),
        ("r3/1\tmeta", "", ""),
    ]
    filename = write_fastq(tmp_path / "reads.fq", records, newline=newline)
    checksum = Checksum()
    reads = list(read_fastq_se(filename, mate_suffix=mate_suffix, checksum=checksum))

    assert checksum == _raw_checksum(records)
    assert checksum == _checksum(read.to_bytes() for read in reads)


@pytest.mark.parametrize("mate_suffix", ["auto", "/"])
def test_read_fastq_pe__checksums(tmp_path: Path, mate_suffix: MateSuffix) -> None:
    filename_1 = write_fastq(tmp_path / "reads_1.fq", READS_1)
    filename_2 = write_fastq(tmp_path / "reads_2.fq", READS_2)
    checksums = (Checksum(), Checksum())
    reads = list(
        read_fastq_pe(
            filename_1, filename_2, mate_suffix=mate_suffix, checksums=checksums
        )
    )

    assert checksums == (_raw_checksum(READS_1), _raw_checksum(READS_2))
    assert checksums[0] == _checksum(read.to_bytes() for read, _ in reads)
    assert checksums[1] == _checksum(read.to_bytes() for _, read in reads)


def test_read_fastq__checksum_excludes_separator_line(tmp_path: Path) -> None:
    filename = tmp_path / "reads.fq"
    filename.write_bytes(b"@r1 meta\nACGTN\n+r1 meta\n!#5I~\n")
    checksum = Checksum()
    list(_read_fastq(filename, checksum))

    assert checksum == _checksum([b"@r1 meta\nACGTN\n+\n!#5I~\n"])


def test_read_fastq__checksum_of_raw_bytes(tmp_path: Path) -> None:
    # lowercase bases are hashed as is, and so are non-ASCII bytes
    data = b"@r1 baf\xe9\nacgt.\n+\n!#5I~\n"
    filename = tmp_path / "reads.fq"
    filename.write_bytes(data)
    checksum = Checksum()
    (read,) = _read_fastq(filename, checksum)

    assert checksum == _checksum([data])
    assert read.to_bytes() == data


def test_fastq__to_bytes() -> None:
    read = Fastq("r1", mate="/1", meta="meta", seq="ACGT", qual="!#5I", separator="\t")
    assert read.to_bytes() == b"@r1/1\tmeta\nACGT\n+\n!#5I\n"

    read = Fastq("r1", mate=None, meta=None, seq="", qual="")
    assert read.to_bytes() == b"@r1\n\n+\n\n"


########################################################################################
## _read_fastq


def _parse(tmp_path: Path, data: bytes) -> list[tuple[str, str | None, str, str]]:
    filename = tmp_path / "reads.fq"
    filename.write_bytes(data)

    return [
        (read.name, read.meta, read.seq, str(array_to_phred33(read.qual)))
        for read in _read_fastq(filename)
    ]


def _location(tmp_path: Path, line: int, filename: str = "reads.fq") -> str:
    """Returns a regexp matching the location of a FASTQ error"""
    return re.escape(f"in record at line {line} of {tmp_path / filename}")


RECORDS = b"@r1 meta\nACGTN\n+\n!#5I~\n@r2\nGGCCA\n+\nIIIII\n"
PARSED = [("r1", "meta", "ACGTN", "!#5I~"), ("r2", None, "GGCCA", "IIIII")]


def test_read_fastq__empty_file(tmp_path: Path) -> None:
    assert _parse(tmp_path, b"") == []


def test_read_fastq__zero_length_reads(tmp_path: Path) -> None:
    assert _parse(tmp_path, b"@r1\n\n+\n\n@r2\nA\n+\nI\n@r3\n\n+\n\n") == [
        ("r1", None, "", ""),
        ("r2", None, "A", "I"),
        ("r3", None, "", ""),
    ]


@pytest.mark.parametrize("final_newline", [True, False])
def test_read_fastq__crlf_line_endings(tmp_path: Path, *, final_newline: bool) -> None:
    data = RECORDS.replace(b"\n", b"\r\n")
    if not final_newline:
        data = data.removesuffix(b"\n")

    assert _parse(tmp_path, data) == PARSED


def test_read_fastq__no_final_newline(tmp_path: Path) -> None:
    assert _parse(tmp_path, RECORDS[:-1]) == PARSED


def test_read_fastq__separator_with_name(tmp_path: Path) -> None:
    data = b"@r1 meta\nACGTN\n+r1 meta\n!#5I~\n@r2\nGGCCA\n+r2\nIIIII\n"

    assert _parse(tmp_path, data) == PARSED


def test_read_fastq__qualities_starting_with_header_or_separator_chars(
    tmp_path: Path,
) -> None:
    data = b"@r1\nACGT\n+\n@III\n@r2\nACGT\n+\n+III\n@r3\nA\n+\n@\n"

    assert _parse(tmp_path, data) == [
        ("r1", None, "ACGT", "@III"),
        ("r2", None, "ACGT", "+III"),
        ("r3", None, "A", "@"),
    ]


def test_read_fastq__lone_cr_does_not_terminate_lines(tmp_path: Path) -> None:
    with pytest.raises(
        FASTQError, match=f"invalid character in sequence {_location(tmp_path, 1)}"
    ):
        _parse(tmp_path, b"@r1\nAC\rGT\n+\nIIIII\n")


def test_read_fastq__malformed_records__no_at_in_header(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=f"malformed header {_location(tmp_path, 1)}"):
        _parse(tmp_path, b"r1\nACGT\n+\nIIII\n")


def test_read_fastq__malformed_records__fasta_header(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=f"malformed header {_location(tmp_path, 5)}"):
        _parse(tmp_path, b"@r1\nACGT\n+\nIIII\n>r2\nACGT\n+\nIIII\n")


@pytest.mark.parametrize("header", [b"@", b"@ meta", b"@\tmeta"])
def test_read_fastq__malformed_records__empty_name(
    tmp_path: Path,
    header: bytes,
) -> None:
    with pytest.raises(FASTQError, match=f"empty read name {_location(tmp_path, 1)}"):
        _parse(tmp_path, header + b"\nACGT\n+\nIIII\n")


def test_read_fastq__malformed_records__bad_separator(tmp_path: Path) -> None:
    with pytest.raises(
        FASTQError, match=f"wrong separator .* {_location(tmp_path, 1)}"
    ):
        _parse(tmp_path, b"@r1\nACGT\n-\nIIII\n")


def test_read_fastq__malformed_records__short_qualities(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=f"mismatching {_location(tmp_path, 1)}"):
        _parse(tmp_path, b"@r1\nACGT\n+\nIII\n")


def test_read_fastq__malformed_records__short_sequence(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=f"mismatching {_location(tmp_path, 1)}"):
        _parse(tmp_path, b"@r1\nACG\n+\nIIII\n")


@pytest.mark.parametrize(
    "char",
    [b"\x00", b"\x1f", b"\x7f", b"\x80", b"\xe9", b"\xff"],
)
def test_read_fastq__invalid_characters_in_name(tmp_path: Path, char: bytes) -> None:
    location = _location(tmp_path, 5)

    with pytest.raises(FASTQError, match=f"invalid character in read name {location}"):
        _parse(tmp_path, b"@r1\nACGT\n+\nIIII\n@r" + char + b"2 meta\nACGT\n+\nIIII\n")


@pytest.mark.parametrize(
    "char",
    [b" ", b"\t", b"\r", b"\x00", b"\x7f", b"\x80", b"\xe9", b"\xff"],
)
def test_read_fastq__invalid_characters_in_sequence(
    tmp_path: Path,
    char: bytes,
) -> None:
    location = _location(tmp_path, 5)

    with pytest.raises(FASTQError, match=f"invalid character in sequence {location}"):
        _parse(tmp_path, b"@r1\nACGT\n+\nIIII\n@r2\nAC" + char + b"T\n+\nIIII\n")


@pytest.mark.parametrize(
    "char",
    [b" ", b"\t", b"\r", b"\x00", b"\x7f", b"\x80", b"\xe9", b"\xff"],
)
def test_read_fastq__invalid_characters_in_qualities(
    tmp_path: Path,
    char: bytes,
) -> None:
    location = _location(tmp_path, 5)

    with pytest.raises(FASTQError, match=f"invalid character in qualities {location}"):
        _parse(tmp_path, b"@r1\nACGT\n+\nIIII\n@r2\nACGT\n+\nII" + char + b"I\n")


def test_read_fastq__no_multi_line_records__split_sequence(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=_location(tmp_path, 1)):
        _parse(tmp_path, b"@r1\nACGT\nACGT\n+\nIIIIIIII\n")


def test_read_fastq__no_multi_line_records__split_qualities(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=_location(tmp_path, 1)):
        _parse(tmp_path, b"@r1\nACGTACGT\n+\nIIII\nIIII\n")


def test_read_fastq__no_multi_line_records__split_both(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=_location(tmp_path, 1)):
        _parse(tmp_path, b"@r1\nAC\nGT\n+\nII\nII\n")


def test_read_fastq__no_multi_line_records__second_record(tmp_path: Path) -> None:
    with pytest.raises(FASTQError, match=_location(tmp_path, 5)):
        _parse(tmp_path, b"@r1\nACGT\n+\nIIII\n@r2\nAC\nGT\n+\nII\nII\n")


# Offsets within the last record of `RECORDS`, excluding the final newline
TRUNCATED_OFFSETS = range(
    len(RECORDS) - len(b"@r2\nGGCCA\n+\nIIIII\n") + 1, len(RECORDS) - 1
)


@pytest.mark.parametrize("offset", TRUNCATED_OFFSETS)
def test_read_fastq__truncated_records_are_rejected(
    tmp_path: Path,
    offset: int,
) -> None:
    with pytest.raises(FASTQError, match=_location(tmp_path, 5)):
        _parse(tmp_path, RECORDS[:offset])


@pytest.mark.parametrize(
    "offset",
    [
        pytest.param(10, id="header"),
        pytest.param(-20, id="body"),
        pytest.param(-5, id="trailer"),
    ],
)
def test_read_fastq__truncated_gzip_file_is_rejected(
    tmp_path: Path,
    offset: int,
) -> None:
    filename = tmp_path / "reads.fq.gz"
    filename.write_bytes(gzip.compress(RECORDS)[:offset])

    message = f"error reading {re.escape(str(filename))}: Compressed file ended"
    with pytest.raises(FASTQError, match=message):
        list(_read_fastq(filename))


def test_read_fastq__gzip_crc_mismatch_is_rejected(tmp_path: Path) -> None:
    data = bytearray(gzip.compress(RECORDS))
    data[-8] ^= 0xFF  # CRC32 of the uncompressed data

    filename = tmp_path / "reads.fq.gz"
    filename.write_bytes(data)

    message = f"error reading {re.escape(str(filename))}: CRC check failed"
    with pytest.raises(FASTQError, match=message):
        list(_read_fastq(filename))


def test_read_fastq__invalid_deflate_block_is_rejected(tmp_path: Path) -> None:
    data = bytearray(gzip.compress(RECORDS))
    data[10] ^= 0xFF  # first byte of the deflate stream

    filename = tmp_path / "reads.fq.gz"
    filename.write_bytes(data)

    message = f"error reading {re.escape(str(filename))}: .*Invalid deflate block"
    with pytest.raises(FASTQError, match=message):
        list(_read_fastq(filename))


########################################################################################
## Header parsing


def _parse_header(tmp_path: Path, header: str) -> tuple[str, str, str | None]:
    filename = tmp_path / "reads.fq"
    filename.write_bytes(
        f"@{header}\nACGT\n+\nIIII\n".encode("ascii", "surrogateescape")
    )

    (read,) = _read_fastq(filename)
    assert read.header == header

    return read.name, read.separator, read.meta


@pytest.mark.parametrize(
    ("header", "name", "separator", "meta"),
    [
        pytest.param("r1", "r1", " ", None, id="name-only"),
        pytest.param("r1 meta", "r1", " ", "meta", id="single-space"),
        pytest.param("r1 meta data", "r1", " ", "meta data", id="spaces-in-meta"),
        pytest.param("r1  meta  data", "r1", " ", " meta  data", id="multiple-spaces"),
        pytest.param("r1 ", "r1", " ", "", id="trailing-space"),
        pytest.param("r1\tmeta", "r1", "\t", "meta", id="tab"),
        pytest.param("r1\t", "r1", "\t", "", id="trailing-tab"),
        pytest.param("r1 \tmeta", "r1", " ", "\tmeta", id="space-and-tab"),
        pytest.param(
            # as written by `samtools fastq -T`
            "r1\tBC:Z:ACGT\tRX:Z:TTGA",
            "r1",
            "\t",
            "BC:Z:ACGT\tRX:Z:TTGA",
            id="samtools-tags",
        ),
        pytest.param("r1\vmeta", "r1", "\v", "meta", id="vertical-tab"),
        pytest.param("r1\fmeta", "r1", "\f", "meta", id="form-feed"),
        pytest.param("r1\rmeta", "r1", "\r", "meta", id="carriage-return"),
        pytest.param("r1 baf\udce9", "r1", " ", "baf\udce9", id="non-ascii-meta"),
        pytest.param("r1 a\x00b", "r1", " ", "a\x00b", id="control-chars-in-meta"),
        pytest.param(
            "A00123:8:H5KJ7DSXX:1:1101:15589:1000 1:N:0:ACGTACGT+TGCATGCA",
            "A00123:8:H5KJ7DSXX:1:1101:15589:1000",
            " ",
            "1:N:0:ACGTACGT+TGCATGCA",
            id="illumina",
        ),
        pytest.param(
            "SRR390728.1 1 length=72",
            "SRR390728.1",
            " ",
            "1 length=72",
            id="sra",
        ),
        pytest.param(
            "0d4f2a3e-1b2c-4d5e-8f90-123456789abc runid=8e1f7c ch=42 "
            "start_time=2026-01-01T00:00:00Z",
            "0d4f2a3e-1b2c-4d5e-8f90-123456789abc",
            " ",
            "runid=8e1f7c ch=42 start_time=2026-01-01T00:00:00Z",
            id="ont",
        ),
    ],
)
def test_read_fastq__header_parsing(
    tmp_path: Path,
    header: str,
    name: str,
    separator: str,
    meta: str | None,
) -> None:
    assert _parse_header(tmp_path, header) == (name, separator, meta)


########################################################################################
## Mate suffixes


def _write_named_reads(path: Path, names: Iterable[str]) -> Path:
    return write_fastq(path, [(name, "ACGT", "IIII") for name in names])


def _names_and_mates(reads: Iterable[Fastq]) -> list[tuple[str, str | None]]:
    return [(read.name, read.mate) for read in reads]


def _read_se(
    tmp_path: Path,
    names: Iterable[str],
    mate_suffix: MateSuffix = "auto",
) -> list[tuple[str, str | None]]:
    filename = _write_named_reads(tmp_path / "reads.fq", names)

    return _names_and_mates(read_fastq_se(filename, mate_suffix=mate_suffix))


def test_mate_suffix__choices() -> None:
    assert get_args(MateSuffix) == ("auto", "none", *MATE_SEPARATORS)


@pytest.mark.parametrize("mate_suffix", get_args(MateSuffix))
def test_read_fastq_se__empty_file(tmp_path: Path, mate_suffix: MateSuffix) -> None:
    assert _read_se(tmp_path, [], mate_suffix) == []


def test_read_fastq_se__auto__slash_suffixes_are_removed(tmp_path: Path) -> None:
    names = ["r1/1", "r2/2", "r3", "r4/1", "r5/3", "r6/1/2"]

    assert _read_se(tmp_path, names) == [
        ("r1", "/1"),
        ("r2", "/2"),
        ("r3", None),
        ("r4", "/1"),
        ("r5/3", None),
        ("r6/1", "/2"),
    ]


@pytest.mark.parametrize(
    "name",
    [
        "r1.1",
        "r1.2",
        "r1:1",
        "r1:2",
        "SRR390728.1",
        "A00123:8:H5KJ7DSXX:1:1101:15589:1",
        "/1",
        "/2",
    ],
)
def test_read_fastq_se__auto__other_names_are_unchanged(
    tmp_path: Path,
    name: str,
) -> None:
    assert _read_se(tmp_path, [name]) == [(name, None)]


def test_read_fastq_se__none(tmp_path: Path) -> None:
    names = ["r1/1", "r2/2", "r3.1", "r4"]

    assert _read_se(tmp_path, names, "none") == [(name, None) for name in names]


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
def test_read_fastq_se__separator(tmp_path: Path, separator: MateSuffix) -> None:
    names = [f"r1{separator}1", f"r2{separator}2", f"r.3:{separator}1"]

    assert _read_se(tmp_path, names, separator) == [
        ("r1", f"{separator}1"),
        ("r2", f"{separator}2"),
        ("r.3:", f"{separator}1"),
    ]


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
@pytest.mark.parametrize("name", ["r2", "r2#1", "r2{}3", "{}1"])
def test_read_fastq_se__separator__suffix_not_found(
    tmp_path: Path,
    separator: MateSuffix,
    name: str,
) -> None:
    name = name.format(separator)
    message = re.escape(
        f"mate suffix {separator}1 or {separator}2 not found in read name {name!r} "
        f"in record at line 5 of {tmp_path / 'reads.fq'}"
    )

    with pytest.raises(FASTQError, match=message):
        _read_se(tmp_path, [f"r1{separator}1", name], separator)


def _read_pe(
    tmp_path: Path,
    names_1: Iterable[str],
    names_2: Iterable[str],
    mate_suffix: MateSuffix = "auto",
) -> list[tuple[tuple[str, str | None], tuple[str, str | None]]]:
    filename_1 = _write_named_reads(tmp_path / "reads_1.fq", names_1)
    filename_2 = _write_named_reads(tmp_path / "reads_2.fq", names_2)

    return [
        ((read_1.name, read_1.mate), (read_2.name, read_2.mate))
        for read_1, read_2 in read_fastq_pe(
            filename_1, filename_2, mate_suffix=mate_suffix
        )
    ]


def _pe_location(tmp_path: Path, line: int) -> str:
    return re.escape(
        f"in records at line {line} of {tmp_path / 'reads_1.fq'} and "
        f"{tmp_path / 'reads_2.fq'}"
    )


@pytest.mark.parametrize("mate_suffix", get_args(MateSuffix))
def test_read_fastq_pe__empty_files(tmp_path: Path, mate_suffix: MateSuffix) -> None:
    assert _read_pe(tmp_path, [], [], mate_suffix) == []


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
def test_read_fastq_pe__auto__suffixes_are_removed(
    tmp_path: Path,
    separator: str,
) -> None:
    names_1 = [f"r1{separator}1", f"r2{separator}1"]
    names_2 = [f"r1{separator}2", f"r2{separator}2"]

    assert _read_pe(tmp_path, names_1, names_2) == [
        (("r1", f"{separator}1"), ("r1", f"{separator}2")),
        (("r2", f"{separator}1"), ("r2", f"{separator}2")),
    ]


@pytest.mark.parametrize(
    "name",
    [
        "r1",
        "r1/1",
        "r1.2",
        "SRR390728.1",
        "A00123:8:H5KJ7DSXX:1:1101:15589:1",
    ],
)
def test_read_fastq_pe__auto__identical_names_are_unchanged(
    tmp_path: Path,
    name: str,
) -> None:
    assert _read_pe(tmp_path, [name], [name]) == [((name, None), (name, None))]


def test_read_fastq_pe__auto__suffixes_are_removed_per_pair(tmp_path: Path) -> None:
    names_1 = ["r1/1", "r2", "r3.1", "r4:1"]
    names_2 = ["r1/2", "r2", "r3.2", "r4:2"]

    assert _read_pe(tmp_path, names_1, names_2) == [
        (("r1", "/1"), ("r1", "/2")),
        (("r2", None), ("r2", None)),
        (("r3", ".1"), ("r3", ".2")),
        (("r4", ":1"), ("r4", ":2")),
    ]


@pytest.mark.parametrize(
    ("name_1", "name_2"),
    [
        pytest.param("r1/1", "r1", id="suffix-in-mate-1-only"),
        pytest.param("r1", "r1/2", id="suffix-in-mate-2-only"),
        pytest.param("r1/1", "r1.2", id="different-separators"),
        pytest.param("r1/2", "r1/1", id="swapped-mate-numbers"),
        pytest.param("r1/1", "r1/3", id="invalid-mate-number"),
        pytest.param("/1", "/2", id="suffix-only"),
    ],
)
def test_read_fastq_pe__auto__mismatching_names(
    tmp_path: Path,
    name_1: str,
    name_2: str,
) -> None:
    message = (
        f"read names {re.escape(repr(name_1))} and {re.escape(repr(name_2))} do not "
        f"match {_pe_location(tmp_path, 5)}"
    )

    with pytest.raises(FASTQError, match=message):
        _read_pe(tmp_path, ["r0/1", name_1], ["r0/2", name_2])


def test_read_fastq_pe__none(tmp_path: Path) -> None:
    assert _read_pe(tmp_path, ["r1/1"], ["r1/1"], "none") == [
        (("r1/1", None), ("r1/1", None))
    ]


def test_read_fastq_pe__none__suffixes_are_not_removed(tmp_path: Path) -> None:
    message = f"read names 'r1/1' and 'r1/2' do not match {_pe_location(tmp_path, 1)}"

    with pytest.raises(FASTQError, match=message):
        _read_pe(tmp_path, ["r1/1"], ["r1/2"], "none")


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
def test_read_fastq_pe__separator(tmp_path: Path, separator: MateSuffix) -> None:
    names_1 = [f"r1{separator}1", f"r2{separator}1"]
    names_2 = [f"r1{separator}2", f"r2{separator}2"]

    assert _read_pe(tmp_path, names_1, names_2, separator) == [
        (("r1", f"{separator}1"), ("r1", f"{separator}2")),
        (("r2", f"{separator}1"), ("r2", f"{separator}2")),
    ]


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
@pytest.mark.parametrize(
    ("name_1", "name_2"),
    [
        pytest.param("r2", "r2", id="no-suffixes"),
        pytest.param("r2{}1", "r2", id="mate-1-only"),
        pytest.param("r2", "r2{}2", id="mate-2-only"),
        pytest.param("r2{}2", "r2{}1", id="swapped-mate-numbers"),
    ],
)
def test_read_fastq_pe__separator__suffixes_not_found(
    tmp_path: Path,
    separator: MateSuffix,
    name_1: str,
    name_2: str,
) -> None:
    name_1 = name_1.format(separator)
    name_2 = name_2.format(separator)
    message = re.escape(
        f"mate suffixes {separator}1 and {separator}2 not found in read names "
        f"{name_1!r} and {name_2!r} "
    ) + _pe_location(tmp_path, 5)

    with pytest.raises(FASTQError, match=message):
        _read_pe(
            tmp_path,
            [f"r1{separator}1", name_1],
            [f"r1{separator}2", name_2],
            separator,
        )


def test_read_fastq_pe__name_mismatch(tmp_path: Path) -> None:
    message = f"read names 'r2' and 'r3' do not match {_pe_location(tmp_path, 5)}"

    with pytest.raises(FASTQError, match=message):
        _read_pe(tmp_path, ["r1/1", "r2/1"], ["r1/2", "r3/2"])


@pytest.mark.parametrize(
    ("names_1", "names_2", "shorter", "longer"),
    [
        pytest.param(["r1/1", "r2/1"], ["r1/2"], 2, 1, id="mate-2-shorter"),
        pytest.param(["r1/1"], ["r1/2", "r2/2"], 1, 2, id="mate-1-shorter"),
        pytest.param([], ["r1/2"], 1, 2, id="mate-1-empty"),
    ],
)
def test_read_fastq_pe__differing_number_of_reads(
    tmp_path: Path,
    names_1: list[str],
    names_2: list[str],
    shorter: int,
    longer: int,
) -> None:
    message = re.escape(
        f"{tmp_path / f'reads_{shorter}.fq'} contains fewer reads than "
        f"{tmp_path / f'reads_{longer}.fq'}"
    )

    with pytest.raises(FASTQError, match=message):
        _read_pe(tmp_path, names_1, names_2)


@pytest.mark.parametrize("mate", [1, 2])
def test_read_fastq_pe__errors_name_the_file(tmp_path: Path, mate: int) -> None:
    filename_1 = _write_named_reads(tmp_path / "reads_1.fq", ["r1/1", "r2/1"])
    filename_2 = _write_named_reads(tmp_path / "reads_2.fq", ["r1/2", "r2/2"])
    filename = filename_1 if mate == 1 else filename_2
    filename.write_bytes(filename.read_bytes().replace(b"@r2", b"r2"))

    location = _location(tmp_path, 5, filename.name)
    with pytest.raises(FASTQError, match=f"malformed header {location}"):
        list(read_fastq_pe(filename_1, filename_2))
