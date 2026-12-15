# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import gzip
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

import pysam
import pytest

from archive_bam.main import entrypoint, run

__all__ = [
    "BGZF_EOF",
    "AlignmentFormat",
    "Compression",
    "create_header",
    "create_record",
    "get_aligned_bases",
    "parse_command_line",
    "read_alignments",
    "read_archive",
    "read_archived_bam",
    "read_bam",
    "requires_bash",
    "run_cli",
    "run_main",
    "run_subprocess",
    "to_dict",
    "write_alignments",
    "write_bam",
    "write_fastq",
]

type AlignmentFormat = Literal["bam", "sam", "cram"]
type Compression = Literal["none", "gzip", "multi-member", "bgzip"]

# The empty BGZF block that terminates valid BGZF files (SAMv1, section 4.1.2)
BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def create_header(refs: dict[str, int]) -> pysam.AlignmentHeader:
    return pysam.AlignmentHeader.from_references(tuple(refs), tuple(refs.values()))


def create_record(
    header: pysam.AlignmentHeader,
    *,
    name: str,
    flag: int = 0,
    ref_name: str | None = None,
    ref_pos: int | None = None,
    map_quality: int = 0,
    cigar: str | None = None,
    next_ref_name: str | None = None,
    next_ref_pos: int | None = None,
    length: int = 0,
    seq: str | None = None,
    qual: array.array[int] | str | None = None,
    tags: Sequence[
        tuple[str, str | int | bytes] | tuple[str, str | int | bytes, str]
    ] = (),
) -> pysam.AlignedSegment:
    r = pysam.AlignedSegment(header)
    r.query_name = name
    r.flag = flag

    if ref_name is not None:
        if ref_name not in header.references:
            raise KeyError(f"unknown reference name {ref_name!r}")
        elif ref_pos is None:
            raise ValueError(f"no reference start position on {ref_name!r}")

        r.reference_name = ref_name

        index = header.references.index(ref_name)
        ref_size = header.lengths[index]
        if ref_pos < 0 or ref_pos >= ref_size:
            raise ValueError(f"invalid reference start position {ref_pos!r}")
        r.reference_start = ref_pos
    elif ref_pos is not None:
        raise ValueError("no reference name")

    r.mapping_quality = map_quality
    r.cigarstring = cigar
    if next_ref_name is not None:
        r.next_reference_name = next_ref_name
    if next_ref_pos is not None:
        r.next_reference_start = next_ref_pos
    r.template_length = length
    r.query_sequence = seq
    if isinstance(qual, array.array):
        r.query_qualities = qual
    elif isinstance(qual, str):
        r.query_qualities = array.array("B", (ord(c) - 33 for c in qual))
    if tags:
        r.set_tags(tags)

    return r


def to_dict(value: pysam.AlignedSegment | pysam.AlignmentHeader) -> dict[str, object]:
    """Helper function to serialize alignments that also silences type warnings"""
    return value.to_dict()  # type: ignore[any, no-untyped-call]


def get_aligned_bases(
    record: pysam.AlignedSegment,
) -> list[tuple[int | None, str | None, int | None]]:
    """Returns reference position, base, and quality for every aligned, inserted, or
    deleted bases.
    """
    seq = record.query_sequence
    qual = record.query_qualities
    start = record.query_alignment_start
    end = record.query_alignment_end

    bases: list[tuple[int | None, str | None, int | None]] = []
    for query_pos, ref_pos in record.get_aligned_pairs():
        if query_pos is None:
            bases.append((ref_pos, None, None))
        elif start <= query_pos < end:
            bases.append(
                (
                    ref_pos,
                    None if seq is None else seq[query_pos],
                    None if qual is None else qual[query_pos],
                )
            )

    return bases


def write_alignments(
    path: Path,
    header: pysam.AlignmentHeader,
    records: Iterable[pysam.AlignedSegment],
    *,
    fmt: AlignmentFormat = "bam",
    reference: Path | None = None,
) -> Path:
    """Writes records in SAM, BAM, or CRAM format; CRAM requires a reference"""
    mode = {"bam": "wb", "sam": "w", "cram": "wc"}[fmt]
    if fmt == "cram" and reference is None:
        raise ValueError("writing CRAM requires a reference")

    with pysam.AlignmentFile(
        str(path),
        mode,
        header=header,
        reference_filename=None if reference is None else str(reference),
    ) as handle:
        for record in records:
            handle.write(record)

    return path


def write_bam(
    path: Path,
    header: pysam.AlignmentHeader,
    records: Iterable[pysam.AlignedSegment],
) -> Path:
    return write_alignments(path, header, records, fmt="bam")


def read_alignments(
    path: Path,
    *,
    reference: Path | None = None,
) -> tuple[pysam.AlignmentHeader, list[pysam.AlignedSegment]]:
    """Returns the header and the records of a SAM/BAM/CRAM file"""
    with pysam.AlignmentFile(
        str(path),
        check_sq=False,
        reference_filename=None if reference is None else str(reference),
    ) as handle:
        return handle.header, list(handle)


def read_bam(path: Path) -> tuple[str, list[dict[str, object]]]:
    """Returns BAM as text and BAM records as dicts"""
    header, records = read_alignments(path)

    return str(header), [to_dict(it) for it in records]


def _is_summary(record: pysam.AlignedSegment) -> bool:
    flags = record.get_tag("Af") if record.has_tag("Af") else 0
    return isinstance(flags, int) and bool(flags & 0b10000)


def read_archive(
    path: Path,
) -> tuple[pysam.AlignmentHeader, list[pysam.AlignedSegment]]:
    """Returns the header and the records of an archive, except for the summary record,
    which must be the last record (and the only summary record)"""
    header, records = read_alignments(path)
    if not (records and _is_summary(records[-1])):
        raise AssertionError(f"last record of {path} is not a summary record")
    elif any(_is_summary(it) for it in records[:-1]):
        raise AssertionError(f"{path} contains multiple summary records")

    return header, records[:-1]


def read_archived_bam(path: Path) -> tuple[str, list[dict[str, object]]]:
    """Returns an archived BAM as text and its records as dicts; see `read_archive`"""
    header, records = read_archive(path)

    return str(header), [to_dict(it) for it in records]


def write_fastq(
    path: Path,
    reads: Iterable[tuple[str, str, str]],
    *,
    compression: Compression = "none",
    newline: str = "\n",
) -> Path:
    """Writes (header, sequence, qualities) tuples as FASTQ records. Multi-member
    gzip files (one member per record) mimic the structure of bgzip files, while
    `bgzip` writes actual BGZF files"""
    records = [
        newline.join((f"@{header}", seq, "+", qual, "")).encode()
        for header, seq, qual in reads
    ]

    match compression:
        case "none":
            path.write_bytes(b"".join(records))
        case "gzip":
            path.write_bytes(gzip.compress(b"".join(records)))
        case "multi-member":
            path.write_bytes(b"".join(gzip.compress(record) for record in records))
        case "bgzip":
            with pysam.BGZFile(str(path), "wb", index=None) as handle:
                handle.write(b"".join(records))

    return path


requires_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="requires bash")


def parse_command_line(command: str) -> list[bytes]:
    """Returns the words of a command line, as parsed by bash"""
    proc = subprocess.run(
        ["bash", "-c", f"printf '%s\\0' {command}"],
        capture_output=True,
        check=True,
    )

    return proc.stdout.split(b"\0")[:-1]


def run_main(*args: str | Path) -> None:
    """Runs `archive-bam` in-process; exceptions are propagated to the caller"""
    run([str(arg) for arg in args])


def run_cli(*args: str | Path) -> int | str | None:
    """Runs `archive-bam` in-process like the `archive-bam` executable, returning the
    exit code (0 if the run returned without `sys.exit`). Use `caplog` to check the
    logged messages"""
    try:
        entrypoint([str(arg) for arg in args])
    except SystemExit as error:
        return error.code

    return 0


def run_subprocess(
    *args: str | Path,
    stdin: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Runs `archive-bam` in a sub-process, capturing stdout/stderr as bytes"""
    return subprocess.run(
        [sys.executable, "-m", "archive_bam.main", *(str(arg) for arg in args)],
        input=stdin,
        capture_output=True,
        check=False,
    )
