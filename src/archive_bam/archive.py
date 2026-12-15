# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from __future__ import annotations

import array
import enum
import importlib.metadata
import itertools
import logging
import re
import shlex
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Literal, Self, cast

import pysam

from archive_bam.bam import (
    append_soft_clipping,
    get_cigar_query_length,
    get_read_group,
    group_alignments,
    prepend_soft_clipping,
)
from archive_bam.checksum import Checksum, ReadChecksums
from archive_bam.common import try_next
from archive_bam.fastq import HEADER_SEPARATORS, Fastq

__all__ = [
    "ArchiveWriter",
    "archive_pe_records",
    "archive_se_record",
    "create_alignment_archive",
    "create_archival_header",
    "create_summary_record",
    "get_archival_format_version",
    "get_archive_ids",
    "get_dumped_checksum",
    "is_summary_record",
    "parse_summary_record",
]


type Missing = Literal["add", "abort"]

# Reference position, CIGAR without leading/trailing clipping, and the query bases and
# qualities consumed by that CIGAR; see `_get_alignment`
type Alignment = tuple[int, list[tuple[int, int]], str, array.array[int]]

# CIGAR operations for soft and hard clipping
_CIGAR_CLIPPING = (pysam.CSOFT_CLIP, pysam.CHARD_CLIP)

# postfix used to flag records that have been modified during post-processing
MODIFIED_READ_SUFFIX = ":::modified"

# Program name (PN) of the @PG header line that marks a file as an archive, and the
# name of the command recorded in its command line (CL)
ARCHIVAL_PROGRAM = "archive-bam"

# Version of the archival format, recorded as `format=${version} id=${archive_id}` in
# the description (DS) of the @PG line. Archives without a recorded version use
# version 1. The archive ID is also recorded in the summary record of the archive
ARCHIVAL_FORMAT_VERSION = 1
_ARCHIVAL_FORMAT_PATTERN = re.compile(r"format=([1-9][0-9]*)(?: id=([!-~]+))?")
# Archive IDs consist of printable, non-space ASCII characters
_ARCHIVE_ID_PATTERN = re.compile(r"[!-~]+")

# Prefix of the name of the summary record, followed by the archive ID
SUMMARY_RECORD_PREFIX = "archive-bam:summary:"


class ArchivalTag(enum.StrEnum):
    MateNumber = "An"
    MetaData = "Am"
    Flags = "Af"
    # Tags of summary records
    ArchiveId = "Au"
    ReadCounts = "Ac"
    ReadHashes = "Ah"


class ArchivalFlag(enum.IntFlag):
    Skip = 0b1  # Read must not be dumped
    Archived = 0b10  # Unmapped copy of original read
    Modified = 0b100  # Archived because mappped seq/quals were modified beyond trimming
    Merged = 0b1000  # Archived because read pair was merged
    Summary = 0b10000  # Read counts and hashes of the archived FASTQ files


class ArchivalError(RuntimeError):
    """Error raised when archival of a read fails"""


class UnarchivalError(RuntimeError):
    """Error raised when unarchival of a read fails"""


class ArchiveWriter:
    """Writes records to an archive, and keeps checksums of the reads that `dump`
    restores from these records; see `get_dumped_checksum`"""

    def __init__(self, handle: pysam.AlignmentFile, *, archive_id: str) -> None:
        self.handle = handle
        self.archive_id = archive_id
        self.checksums = ReadChecksums()

    @property
    def header(self) -> pysam.AlignmentHeader:
        return self.handle.header

    def write(self, record: pysam.AlignedSegment) -> None:
        if (checksum := get_dumped_checksum(self.checksums, record)) is not None:
            checksum.add(unarchive_record(record).to_bytes())

        self.handle.write(record)

    def write_summary(self, checksums: ReadChecksums) -> None:
        """Writes the summary record with the checksums of the archived FASTQ files"""
        self.handle.write(
            create_summary_record(
                self.header,
                archive_id=self.archive_id,
                checksums=checksums,
            )
        )

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def create_alignment_archive(
    filename: str,
    *,
    force: bool,
    arguments: Sequence[str],
    header: pysam.AlignmentHeader | None = None,
    threads: int = 1,
) -> ArchiveWriter:
    """Creates alignment archive with a new archive ID, and returns a writer. See
    `create_archival_header` for `arguments`. With `threads` > 1, the output is
    compressed in the background."""
    archive_id = str(uuid.uuid4())
    if header is None:
        header = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.0"}, "SQ": []})
    header = create_archival_header(
        header,
        arguments=arguments,
        archive_id=archive_id,
    )

    if filename != "-" and not force and Path(filename).exists():
        raise FileExistsError(
            f"output file already exists: {shlex.quote(filename)}; use --force "
            "to overwrite existing output files"
        )

    mode = "wbu" if filename == "-" else "wb"
    handle = pysam.AlignmentFile(filename, mode, header=header, threads=threads)

    return ArchiveWriter(handle, archive_id=archive_id)


def create_archival_header(
    template: pysam.AlignmentHeader,
    *,
    arguments: Sequence[str],
    archive_id: str,
) -> pysam.AlignmentHeader:
    """Creates header from template with @PG record marking it as an archive with the
    ID `archive_id`. The command-line `arguments` (without the program name) are
    recorded in the CL field, as a command that can be run in a POSIX shell. Raises
    `ArchivalError` if the template already contains such a marker, i.e. if it is the
    header of an archive"""
    if not _is_valid_archive_id(archive_id):
        raise ValueError(f"invalid archive ID {archive_id!r}")

    header = template.to_dict()
    if any(_is_archival_program(program) for program in header.get("PG", ())):
        raise ArchivalError(
            "input appears to be an archive created by `archive-bam archive` (found "
            f"@PG line with PN:{ARCHIVAL_PROGRAM}); archives cannot be re-archived"
        )

    program_ids: list[str] = []
    referenced_ids: list[str] = []

    for program in header.get("PG", ()):
        if (program_id := program.get("ID")) is not None:
            program_ids.append(program_id)

        # program used before this one
        if (program_id := program.get("PP")) is not None:
            referenced_ids.append(program_id)

    program_id = ARCHIVAL_PROGRAM
    for idx in itertools.count(1):
        if program_id not in program_ids:
            break

        program_id = f"{ARCHIVAL_PROGRAM}.{idx}"

    program = {
        "ID": program_id,
        "PN": ARCHIVAL_PROGRAM,
        "VN": importlib.metadata.version("archive-bam"),
        "DS": f"format={ARCHIVAL_FORMAT_VERSION} id={archive_id}",
        "CL": " ".join(map(_quote_argument, [ARCHIVAL_PROGRAM, *arguments])),
    }

    if unreferenced := [id for id in program_ids if id not in referenced_ids]:
        program["PP"] = unreferenced[-1]

    header.setdefault("PG", []).append(program)

    return pysam.AlignmentHeader.from_dict(header)


def _quote_argument(value: str) -> str:
    """Quotes a command-line argument for a POSIX shell. Arguments containing
    non-printable characters (e.g. tabs or newlines, which would corrupt the header)
    use ANSI-C quoting (`$'...'`), with these characters written as UTF-8 bytes. Bytes
    that could not be decoded (`surrogateescape`) are written as they were."""
    if value.isprintable():
        return shlex.quote(value)

    chars: list[str] = []
    for char in value:
        if char in "\\'":
            chars.append(f"\\{char}")
        elif char.isprintable():
            chars.append(char)
        elif "\udc80" <= char <= "\udcff":
            chars.append(f"\\x{ord(char) - 0xDC00:02x}")
        else:
            chars.extend(f"\\x{it:02x}" for it in char.encode("utf-8", "surrogatepass"))

    return "$'{}'".format("".join(chars))


def _is_archival_program(program: dict[str, str]) -> bool:
    """Returns true if a @PG record is the marker added by `create_archival_header`"""
    return program.get("PN") == ARCHIVAL_PROGRAM


def get_archival_format_version(header: pysam.AlignmentHeader) -> int | None:
    """Returns the format version recorded in the marker added by
    `create_archival_header`, or None if the header contains no such marker. Raises
    `UnarchivalError` if the version is invalid or unsupported, or if the header
    contains markers with different versions (e.g. after merging archives)."""
    versions = {version for _, version, _ in _get_archival_markers(header)}
    if not versions:
        return None
    elif len(versions) > 1:
        raise UnarchivalError(
            "archive contains @PG lines with different archival format versions: "
            + ", ".join(map(str, sorted(versions)))
        )

    (version,) = versions
    if version > ARCHIVAL_FORMAT_VERSION:
        raise UnarchivalError(
            f"unsupported archival format version {version}; this version of "
            f"archive-bam supports versions up to {ARCHIVAL_FORMAT_VERSION}"
        )

    return version


def get_archive_ids(header: pysam.AlignmentHeader) -> dict[str, str]:
    """Returns the archive IDs recorded in the markers added by `create_archival_header`
    and the IDs of the @PG lines in which they were found. Raises `UnarchivalError` if
    the description of a marker is invalid"""
    archive_ids: dict[str, str] = {}
    for program_id, _, archive_id in _get_archival_markers(header):
        if archive_id is not None:
            archive_ids.setdefault(archive_id, program_id)

    return archive_ids


def _get_archival_markers(
    header: pysam.AlignmentHeader,
) -> Iterable[tuple[str, int, str | None]]:
    """Yields the ID, format version, and archive ID (if any) of every marker added by
    `create_archival_header`"""
    # the header is assumed to be well formed
    for program in header.to_dict().get("PG", ()):
        if not _is_archival_program(program):
            continue

        program_id = str(program.get("ID"))
        description = program.get("DS")
        if description is None:
            yield program_id, 1, None
        elif match := _ARCHIVAL_FORMAT_PATTERN.fullmatch(description):
            yield program_id, int(match.group(1)), match.group(2)
        else:
            raise UnarchivalError(
                f"invalid archival format version in @PG line {program_id!r}: "
                f"DS:{description}"
            )


def _is_valid_archive_id(value: str) -> bool:
    return _ARCHIVE_ID_PATTERN.fullmatch(value) is not None


def create_summary_record(
    header: pysam.AlignmentHeader,
    *,
    archive_id: str,
    checksums: ReadChecksums,
) -> pysam.AlignedSegment:
    """Creates the summary record of an archive: an unpaired, unmapped record without
    SEQ and QUAL, flagged as `Skip` and `Summary`, with the archive ID and the read
    counts and hashes of the archived FASTQ files (see `ReadChecksums.to_tags`)"""
    if not _is_valid_archive_id(archive_id):
        raise ValueError(f"invalid archive ID {archive_id!r}")

    counts, hashes = checksums.to_tags()

    record = pysam.AlignedSegment(header=header)
    record.query_name = f"{SUMMARY_RECORD_PREFIX}{archive_id}"
    record.flag = 0x4
    record.set_tag(ArchivalTag.Flags, ArchivalFlag.Skip | ArchivalFlag.Summary, "i")
    record.set_tag(ArchivalTag.ArchiveId, archive_id, "Z")
    record.set_tag(ArchivalTag.ReadCounts, counts, "Z")
    record.set_tag(ArchivalTag.ReadHashes, hashes, "Z")

    return record


def is_summary_record(record: pysam.AlignedSegment) -> bool:
    return bool(get_read_flags(record) & ArchivalFlag.Summary.value)


def parse_summary_record(record: pysam.AlignedSegment) -> tuple[str, ReadChecksums]:
    """Returns the archive ID and the checksums of a summary record created with
    `create_summary_record`. Raises `UnarchivalError` if the record is invalid"""
    flags = get_read_flags(record)
    if flags != ArchivalFlag.Skip | ArchivalFlag.Summary:
        raise UnarchivalError(
            f"invalid summary record {record.query_name!r}: "
            f"{ArchivalTag.Flags.value}:i:{flags}"
        )

    archive_id = try_get_tag(record, ArchivalTag.ArchiveId)
    counts = try_get_tag(record, ArchivalTag.ReadCounts)
    hashes = try_get_tag(record, ArchivalTag.ReadHashes)
    if archive_id is None or counts is None or hashes is None:
        raise UnarchivalError(
            f"invalid summary record {record.query_name!r}: missing tag(s)"
        )
    elif not _is_valid_archive_id(archive_id):
        raise UnarchivalError(
            f"invalid summary record {record.query_name!r}: archive ID {archive_id!r}"
        )

    try:
        checksums = ReadChecksums.from_tags(counts, hashes)
    except ValueError as error:
        raise UnarchivalError(
            f"invalid summary record {record.query_name!r}: {error}"
        ) from error

    return archive_id, checksums


def get_dumped_checksum(
    checksums: ReadChecksums,
    record: pysam.AlignedSegment,
) -> Checksum | None:
    """Returns the checksum of the reads that `dump` writes to the same file as the
    read restored from this record, or None if `dump` does not restore a read from it
    (non-primary, `Skip`, and summary records)"""
    if record.flag & 0x900 or get_read_flags(record) & ArchivalFlag.Skip.value:
        return None
    elif not record.is_paired:
        return checksums.unpaired
    elif record.is_read1:
        return checksums.mate1
    elif record.is_read2:
        return checksums.mate2

    raise UnarchivalError(f"unsupported BAM segment for {record.query_name!r}")


def archive_read(
    read: Fastq,
    *,
    header: pysam.AlignmentHeader,
    readgroup: str | None = None,
) -> pysam.AlignedSegment:
    record = pysam.AlignedSegment(header=header)
    record.query_name = read.name
    record.query_sequence = read.seq
    record.query_qualities = read.qual

    _add_tags(record, read)

    if readgroup is not None:
        record.set_tag("RG", readgroup, "Z")

    return record


def archive_se_record(
    record: pysam.AlignedSegment,
    fastq: Fastq,
    *,
    header: pysam.AlignmentHeader,
    readgroup: str | None = None,
    extra: Iterable[pysam.AlignedSegment] = (),
) -> Iterable[pysam.AlignedSegment]:
    extra = tuple(extra)
    _check_input_records(record, *extra)

    if record.is_paired:
        raise ValueError(f"unexpected paired reads found: {record.query_name}")

    # BAM alignments are recorded relative to the positive strand
    fastq_pos = fastq.reverse_complement() if record.is_reverse else fastq
    if (fastq_match := _match_record(record, fastq_pos)) == "mismatch":
        yield _mark_as_modified(record)

        for it in extra:
            if it.is_paired:
                raise ValueError(f"unexpected paired extra read found: {it.query_name}")

            yield _mark_as_modified(it)

        aln = archive_read(fastq, header=header, readgroup=readgroup)
        # Flag as paired/unpaired, unmapped, and which segment if paired
        aln.flag = 0x4
        yield flag_read(aln, ArchivalFlag.Archived | ArchivalFlag.Modified)
    else:
        yield _update_and_validate_alignment(record, fastq_pos, fastq_match)

        for it in extra:
            if it.is_paired:
                raise ValueError(f"unexpected paired extra read found: {it.query_name}")

            yield it


def archive_pe_records(
    record1: pysam.AlignedSegment,
    record2: pysam.AlignedSegment | None,
    fastq1: Fastq,
    fastq2: Fastq,
    *,
    header: pysam.AlignmentHeader,
    readgroup: str | None = None,
    extra: Iterable[pysam.AlignedSegment] = (),
) -> Iterable[pysam.AlignedSegment]:
    extra = tuple(extra)
    _check_input_records(record1, record2, *extra)

    flags: ArchivalFlag | None = None
    if record2 is None:
        if record1.is_paired:
            raise ValueError("missing record2")

        # assumed to be a merged read; original reads must be recorded separately
        flags = ArchivalFlag.Archived | ArchivalFlag.Merged
    else:
        fastq_pos_1 = fastq1.reverse_complement() if record1.is_reverse else fastq1
        fastq_pos_2 = fastq2.reverse_complement() if record2.is_reverse else fastq2

        # validate and match
        match_1 = _match_record(record1, fastq_pos_1)
        match_2 = _match_record(record2, fastq_pos_2)

        if match_1 != "mismatch" and match_2 != "mismatch":
            yield _update_and_validate_alignment(record1, fastq_pos_1, match_1)
            yield _update_and_validate_alignment(record2, fastq_pos_2, match_2)
        else:
            # either or both records have been modified beyond 5'/3' trimming
            flags = ArchivalFlag.Archived | ArchivalFlag.Modified

    if flags is not None:
        for record in (record1, record2, *extra):
            if record is not None:
                yield _mark_as_modified(record)

        for fastq, samflags in ((fastq1, 0x4D), (fastq2, 0x8D)):
            aln = archive_read(fastq, header=header, readgroup=readgroup)
            # Query names are modified to (hopefully) perserve name order
            aln.flag = samflags  # pair, both unmapped, first or last segment
            yield flag_read(aln, flags)
    else:
        yield from extra


_ARCHIVAL_TAGS = tuple(tag.value for tag in ArchivalTag)


def _check_input_records(*records: pysam.AlignedSegment | None) -> None:
    """Rejects input records with archival tags, since these change how `dump`
    restores (or skips) reads"""
    for record in records:
        if record is not None and (
            tags := [tag for tag in _ARCHIVAL_TAGS if record.has_tag(tag)]
        ):
            raise ArchivalError(
                f"input record {record.query_name!r} has tag(s) reserved for archival: "
                + ", ".join(tags)
            )


def process_se(
    *,
    alignments: Iterable[pysam.AlignedSegment],
    fastqs: Iterable[Fastq],
    missing: Missing,
    header: pysam.AlignmentHeader,
) -> Iterable[pysam.AlignedSegment]:
    readgroup = get_read_group(header)
    fastq_iter = iter(fastqs)
    group_iter = iter(group_alignments(alignments))

    fastq = try_next(fastq_iter)
    group = try_next(group_iter)
    while fastq is not None and group is not None:
        if fastq.name != group.name:
            match missing:
                case "add":
                    yield archive_read(fastq, header=header, readgroup=readgroup)
                    fastq = try_next(fastq_iter)
                case "abort":
                    raise ArchivalError(f"alignment for {fastq.name!r} not found")
            continue

        yield from archive_se_record(
            group.read1,
            fastq,
            extra=group.extra,
            header=header,
            readgroup=readgroup,
        )

        fastq = try_next(fastq_iter)
        group = try_next(group_iter)

    if group is not None:
        raise ArchivalError("alignment contains more records than fastq reads")
    elif fastq is not None:
        match missing:
            case "add":
                while fastq is not None:
                    yield archive_read(fastq, header=header, readgroup=readgroup)
                    fastq = try_next(fastq_iter)
            case "abort":
                raise ArchivalError(f"alignment for {fastq.name!r} not found")


def process_pe(
    *,
    alignments: Iterable[pysam.AlignedSegment],
    fastqs: Iterable[tuple[Fastq, Fastq]],
    missing: Missing,
    header: pysam.AlignmentHeader,
) -> Iterable[pysam.AlignedSegment]:
    readgroup = get_read_group(header)
    fastq_iter = iter(fastqs)
    group_iter = iter(group_alignments(alignments))

    fastq_pair = try_next(fastq_iter)
    group = try_next(group_iter)

    def add_pair(fastq1: Fastq, fastq2: Fastq) -> Iterable[pysam.AlignedSegment]:
        aln = archive_read(fastq1, header=header, readgroup=readgroup)
        aln.flag = 0x4D  # pair, both unmapped, first segment
        yield aln

        aln = archive_read(fastq2, header=header, readgroup=readgroup)
        aln.flag = 0x8D  # pair, both unmapped, last segment
        yield aln

    while fastq_pair is not None and group is not None:
        fastq_1, fastq2 = fastq_pair
        if fastq_1.name != group.name:
            match missing:
                case "add":
                    yield from add_pair(fastq_1, fastq2)
                    fastq_pair = try_next(fastq_iter)
                case "abort":
                    raise ArchivalError(f"alignment for {fastq_1.name!r} not found")
            continue

        yield from archive_pe_records(
            record1=group.read1,
            record2=group.read2,
            fastq1=fastq_1,
            fastq2=fastq2,
            extra=group.extra,
            header=header,
            readgroup=readgroup,
        )

        fastq_pair = try_next(fastq_iter)
        group = try_next(group_iter)

    if group is not None:
        raise ArchivalError("alignment contains more records than FASTQ reads")
    elif fastq_pair is not None:
        match missing:
            case "add":
                while fastq_pair is not None:
                    fastq_1, fastq2 = fastq_pair
                    yield from add_pair(fastq_1, fastq2)
                    fastq_pair = try_next(fastq_iter)
            case "abort":
                raise ArchivalError(f"alignment for {fastq_pair[0].name!r} not found")


def unarchive_record(record: pysam.AlignedSegment) -> Fastq:
    if (name := record.query_name) is None:
        raise ArchivalError("Unnamed alignments are not supported")

    # Empty sequences and qualities may be caused by trimming without length filtering
    if (seq := record.query_sequence) is None:
        seq = ""
    if (qual := record.query_qualities) is None:
        qual = array.array("B", ())

    # TODO: Should `bool(seq) != bool(qual)` throw or be handled gracefully?

    meta, separator = _get_meta_data(record)
    fastq = Fastq(
        name=name,
        mate=try_get_tag(record, ArchivalTag.MateNumber),
        meta=meta,
        seq=seq,
        qual=cast("array.array[int]", qual),
        separator=separator,
    )

    return fastq.reverse_complement() if record.is_reverse else fastq


def _get_meta_data(record: pysam.AlignedSegment) -> tuple[str | None, str]:
    """Returns the meta-data of a read and the separator that precedes it"""
    if not record.has_tag(ArchivalTag.MetaData):
        return None, " "

    value, value_type = record.get_tag(ArchivalTag.MetaData, with_value_type=True)

    if value_type == "Z" and isinstance(value, str):
        return value, " "
    elif value_type == "BC" and isinstance(value, array.array):
        # the header following the read name/mate, starting with the separator
        comment = value.tobytes().decode("ascii", "surrogateescape")
        if comment[:1] in HEADER_SEPARATORS:
            return comment[1:], comment[0]

    raise UnarchivalError(
        f"tag '{ArchivalTag.MetaData}' is invalid: {value!r}/{value_type!r}"
    )


def get_read_flags(record: pysam.AlignedSegment) -> int:
    if not record.has_tag(ArchivalTag.Flags):
        return 0

    value, value_type = record.get_tag(ArchivalTag.Flags, with_value_type=True)

    if not (isinstance(value, int) and value_type in "cCsSiI"):
        raise ArchivalError(
            f"{record.query_name!r} already has invalid {ArchivalTag.Flags} tag: "
            f"{value!r}/{value_type!r}"
        )

    return value


def flag_read(
    record: pysam.AlignedSegment,
    flags: ArchivalFlag,
) -> pysam.AlignedSegment:
    if record.has_tag(ArchivalTag.Flags):
        raise ArchivalError(f"{record.query_name} already has {ArchivalTag.Flags} tag")

    record.set_tag(ArchivalTag.Flags, flags, value_type="i")

    return record


def _mark_as_modified(record: pysam.AlignedSegment) -> pysam.AlignedSegment:
    # Query names are modified to (hopefully) perserve name order of dumped reads
    record.query_name = f"{record.query_name}{MODIFIED_READ_SUFFIX}"

    # Primary lines must be skipped when dumping FASTQ
    if record.flag & 0x900 == 0:
        record = flag_read(record, ArchivalFlag.Skip)

    return record


type MatchingFastq = (
    Literal["identical", "mismatch", "empty"] | tuple[Literal["match"], int]
)


def _match_record(
    record: pysam.AlignedSegment,
    fastq: Fastq,
) -> MatchingFastq:
    """Attempts to locate a query sequence in the FASTQ read from which the query was
    originally derived.

    Returns
      - `identical` if bases and qualities are identical (no changes needed)
      - `mismatch` if there are differences beyond trimming (e.g. masking/merging)
      - `empty` if the record has no bases/qualities
      - `match` if the record matches (part of) the read. Includes offset in read
    """
    cigar = record.cigartuples
    sequence = record.query_sequence
    qualities = record.query_qualities
    query_len = record.query_length

    if (sequence is None) != (qualities is None):
        raise ArchivalError("both or neither sequence and qualities must be set")
    elif sequence is None:
        if cigar is not None:
            raise ArchivalError(f"{record.query_name!r} has cigar but no sequence")

        return "empty"
    elif sequence == fastq.seq and qualities == fastq.qual:
        return "identical"
    # FIXME: Check for len(record) > len(fastq)?

    start = 0
    # FIXME: Use query_qualities_str and search qual/seq at the same time: update each
    #        position, using the other as start, until they match or is one -1; switch
    #        Fastq.quals to str
    while (index := fastq.seq.find(sequence, start)) != -1:
        # Simple repeats may result in multiple valid positions for the trimmed
        # sequence, but trimmed qualities likely only match one of these positions
        if fastq.qual[index : index + query_len] == qualities:
            return ("match", index)

        start = index + 1

    log = logging.getLogger(__name__)
    log.debug("cannot update read %r; seq/qual are modified", record.query_name)

    return "mismatch"


def _update_and_validate_alignment(
    record: pysam.AlignedSegment,
    fastq_pos: Fastq,
    fastq_match: MatchingFastq,
) -> pysam.AlignedSegment:
    match fastq_match:
        case "empty":
            record.query_sequence = fastq_pos.seq
            record.query_qualities = fastq_pos.qual
        case ("match", index):
            alignment = _get_alignment(record)
            _update_alignment(record, fastq_pos, index)
            # verify that the alignment is unchanged after changing qual/seq
            _verify_sequence_and_qualities(record, fastq_pos, alignment)
        case "identical":
            pass
        case other:
            raise ValueError(f"unexpeced result: {other!r}")

    _add_tags(record, fastq_pos)

    return record


def _update_alignment(
    record: pysam.AlignedSegment,
    read: Fastq,
    index: int,
) -> None:
    cigar = record.cigartuples

    # trimmed reads may or may not be aligned
    if cigar is not None:
        if index > 0:
            cigar = prepend_soft_clipping(cigar, index)

        trailing_clipped = len(read.seq) - index - record.query_length
        if trailing_clipped > 0:
            cigar = append_soft_clipping(cigar, trailing_clipped)

    record.query_sequence = read.seq
    record.query_qualities = read.qual
    record.cigartuples = cigar


def _verify_sequence_and_qualities(
    record: pysam.AlignedSegment,
    read: Fastq,
    original_alignment: Alignment,
) -> None:
    """Verify that the query"""

    # FIXME: These two checks are probably pointless
    qseq = record.query_sequence
    qqual = record.query_qualities
    if qseq != read.seq:
        raise ArchivalError(f"sequence not restored: {qseq!r} != {read.qual!r}")
    elif qqual is None or qqual != read.qual:
        raise ArchivalError(f"qualities not restored: {qqual} != {read.qual}")

    if len(qseq) != len(qqual):
        raise ArchivalError("sequence/qualities length mismatch")

    # Verify that the updated CIGAR covers the entire query
    if (
        cigar_query_length := get_cigar_query_length(record.cigartuples)
    ) is not None and cigar_query_length != len(read.seq):
        raise ArchivalError(
            f"cigar length ({cigar_query_length}) does not match query length "
            f"({len(read.seq)}): {record.cigartuples}"
        )

    updated_alignment = _get_alignment(record)
    if original_alignment != updated_alignment:
        raise ArchivalError(
            f"alignment mismatch {original_alignment} != {updated_alignment}"
        )


def _add_tags(record: pysam.AlignedSegment, read: Fastq) -> None:
    if read.meta is not None:
        if read.separator == " " and read.meta.isascii() and read.meta.isprintable():
            _add_tag(record, ArchivalTag.MetaData, read.meta)
        else:
            # Z tags are limited to printable ASCII characters; other meta-data and
            # separators are stored as the raw bytes following the read name/mate
            comment = f"{read.separator}{read.meta}"
            value = array.array("B", comment.encode("ascii", "surrogateescape"))
            _add_tag(record, ArchivalTag.MetaData, value)

    if read.mate:
        _add_tag(record, ArchivalTag.MateNumber, read.mate)


def _add_tag(
    record: pysam.AlignedSegment,
    key: str,
    value: str | array.array[int],
) -> None:
    if record.has_tag(key):
        raise ArchivalError(f"{record.query_name!r} already has tag {key!r}")

    if isinstance(value, str):
        record.set_tag(key, value, value_type="Z")
    else:
        # the type of B tags is derived from the array (`B:C` for unsigned bytes)
        record.set_tag(key, value)


def _get_alignment(record: pysam.AlignedSegment) -> Alignment:
    """Returns the aligned part of a record: the reference position, the CIGAR without
    leading/trailing soft/hard clipping, and the query bases and qualities consumed by
    the remaining CIGAR operations. Clipping is omitted, since it is expected to differ
    between the original and the archived alignment. These values determine the
    reference position, base, and quality of every aligned (non-clipped) position."""
    cigar = record.cigartuples or []

    start, end = 0, len(cigar)
    while start < end and cigar[start][0] in _CIGAR_CLIPPING:
        start += 1
    while end > start and cigar[end - 1][0] in _CIGAR_CLIPPING:
        end -= 1

    # soft-clipped bases, followed by the bases consumed by the remaining operations
    query_start = get_cigar_query_length(cigar[:start]) or 0
    query_end = query_start + (get_cigar_query_length(cigar[start:end]) or 0)

    seq = record.query_sequence or ""
    qual = record.query_qualities or array.array("B")

    return (
        record.reference_start,
        cigar[start:end],
        seq[query_start:query_end],
        qual[query_start:query_end],
    )


def try_get_tag(record: pysam.AlignedSegment, tag: str) -> str | None:
    if not record.has_tag(tag):
        return None

    value, value_type = record.get_tag(tag, with_value_type=True)

    if value_type != "Z" or not isinstance(value, str):  # printable string
        raise UnarchivalError(f"tag {tag!r} is invalid: {value!r}/{value_type!r}")

    return value
