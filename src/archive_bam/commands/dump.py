# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from __future__ import annotations

import dataclasses
import logging
import os
import shlex
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Literal

import pysam
import typed_argparse as tap
from isal.igzip import IGzipFile

import archive_bam.logging
from archive_bam.archive import (
    ArchivalFlag,
    UnarchivalError,
    get_archival_format_version,
    get_archive_ids,
    get_dumped_checksum,
    get_read_flags,
    is_summary_record,
    parse_summary_record,
    unarchive_record,
)
from archive_bam.bam import group_alignments
from archive_bam.checksum import ReadChecksums
from archive_bam.logging import LogLevel


@dataclasses.dataclass
class _Stats:
    emitted: int = 0
    archived: int = 0
    archived_merged: int = 0
    archived_modified: int = 0
    archived_other: int = 0
    skipped: int = 0
    extra: int = 0
    # Checksums of the reads written to each output file
    checksums: ReadChecksums = dataclasses.field(default_factory=ReadChecksums)


def _dump_read(
    record: pysam.AlignedSegment,
    stats: _Stats,
    *,
    out_1: IGzipFile,
    out_2: IGzipFile,
    out_se: IGzipFile,
) -> None:
    flags = get_read_flags(record)
    if (checksum := get_dumped_checksum(stats.checksums, record)) is not None:
        fastq = unarchive_record(record)
        if flags & ArchivalFlag.Archived:
            stats.archived += 1
            if flags & ArchivalFlag.Modified:
                stats.archived_modified += 1
            elif flags & ArchivalFlag.Merged:
                stats.archived_merged += 1
            else:
                stats.archived_other += 1

        read = fastq.to_bytes()
        if checksum is stats.checksums.mate1:
            out_1.write(read)
        elif checksum is stats.checksums.mate2:
            out_2.write(read)
        else:
            out_se.write(read)

        checksum.add(read)
        stats.emitted += 1
    else:
        stats.skipped += 1


def _collect_summaries(
    records: Iterable[pysam.AlignedSegment],
    summaries: dict[str, ReadChecksums],
) -> Iterator[pysam.AlignedSegment]:
    """Yields records other than summary records; the checksums of summary records are
    added to `summaries` by archive ID"""
    for record in records:
        if is_summary_record(record):
            archive_id, checksums = parse_summary_record(record)
            if archive_id in summaries:
                raise UnarchivalError(
                    f"found multiple summary records for archive {archive_id!r}; the "
                    "archive may have been merged with itself"
                )

            summaries[archive_id] = checksums
        else:
            yield record


def _verify_and_write_checksums(
    header: pysam.AlignmentHeader,
    summaries: dict[str, ReadChecksums],
    observed: ReadChecksums,
    prefix: str,
) -> None:
    """Verifies that the reads written to each output file (`observed`) are those
    recorded in the summary records of the archive, of which there must be one for
    every archive ID recorded in the header"""
    log = logging.getLogger(__name__)
    if not summaries:
        raise UnarchivalError(
            "no summary record found; the archive appears to have been filtered or is "
            "otherwise incomplete"
        )

    for archive_id, program_id in get_archive_ids(header).items():
        if archive_id not in summaries:
            raise UnarchivalError(
                f"no summary record found for archive {archive_id!r} (@PG line "
                f"{program_id!r}); the archive appears to have been filtered or is "
                "otherwise incomplete"
            )

    expected = sum(summaries.values(), ReadChecksums())
    log.info("Found %i summary record(s)", len(summaries))

    filenames = {
        "mate1": f"{prefix}_1.fq.gz",
        "mate2": f"{prefix}_2.fq.gz",
        "unpaired": f"{prefix}.fq.gz",
    }
    for name, archived, written in expected.differences(observed):
        raise UnarchivalError(
            f"reads written to {shlex.quote(filenames[name])} do not match the "
            f"archived FASTQ reads: expected {archived}, but wrote {written}; the "
            "archive appears to have been filtered, modified, or is otherwise "
            "incomplete"
        )


class Args(tap.TypedArgs):
    alignment: str = tap.arg(
        default="-",
        help="Alignment file created using the `archive_bam archive` command. The file "
        "must be in name order for paired reads",
    )

    output_prefix: str = tap.arg(
        default="output",
        help="The prefix used for dumped FASTQ reads. The following files will be "
        "created: `${prefix}.fq.gz` for SE/singleton reads, and `${prefix}_1.fq.gz` "
        "and `${prefix}_2.fq.gz` for paired reads",
    )
    force: bool = tap.arg(help="Overwrite existing output files")

    log_level: LogLevel = tap.arg(
        help="Log verbosity level; one of 'DEBUG', 'INFO', 'WARNING', 'ERROR', or "
        "'CRITICAL'",
        default="INFO",
    )


def main(args: Args) -> None:
    # main may be called from tests
    if os.environ.get("PYTEST_VERSION") is None:
        archive_bam.logging.install(args.log_level)

    log = logging.getLogger(__name__)
    log.info("Dumping original FASTQ reads from '%s'", args.alignment)

    mode: Literal["xb", "wb"] = "wb"
    if not args.force:
        mode = "xb"
        for suffix in ("_1.fq.gz", "_2.fq.gz", ".fq.gz"):
            filename = f"{args.output_prefix}{suffix}"
            if Path(filename).exists():
                raise FileExistsError(
                    f"output file already exists: {shlex.quote(filename)}; use --force "
                    "to overwrite existing output files"
                )

    stats = _Stats()
    with pysam.AlignmentFile(args.alignment, check_sq=False) as alignments:
        version = get_archival_format_version(alignments.header)
        if version is None:
            raise UnarchivalError(
                f"{args.alignment!r} does not appear to have been created by "
                "`archive-bam archive`: @PG tag not found in header"
            )

        log.info("Archival format version %i", version)

        with (
            IGzipFile(f"{args.output_prefix}_1.fq.gz", mode, compresslevel=1) as out_1,
            IGzipFile(f"{args.output_prefix}_2.fq.gz", mode, compresslevel=1) as out_2,
            IGzipFile(f"{args.output_prefix}.fq.gz", mode, compresslevel=1) as out_se,
        ):
            summaries: dict[str, ReadChecksums] = {}
            records = _collect_summaries(alignments, summaries)
            for group in group_alignments(records):
                _dump_read(group.read1, stats, out_1=out_1, out_2=out_2, out_se=out_se)
                if group.read2 is not None:
                    _dump_read(
                        group.read2, stats, out_1=out_1, out_2=out_2, out_se=out_se
                    )

                stats.extra += len(group.extra)

            log.info("Emitted %i FASTQ reads", stats.emitted)
            log.info("Found %i archived reads", stats.archived)
            log.info("   - %i from merged reads", stats.archived_merged)
            log.info("   - %i from modified reads", stats.archived_modified)
            log.info("   - %i from other reads", stats.archived_other)
            log.info("Skipped %i reads replaced by archived reads", stats.skipped)
            log.info("Skipped %i non-primary reads", stats.extra)

            if 2 * stats.skipped != stats.archived_merged + 2 * (
                stats.archived_modified + stats.archived_other
            ):
                raise UnarchivalError(
                    f"found {stats.skipped} reads replaced by archived copies, but "
                    f"{stats.archived} archived copies; the archive appears to have  "
                    "been filtered or is otherwise incomplete"
                )

            _verify_and_write_checksums(
                alignments.header,
                summaries,
                stats.checksums,
                args.output_prefix,
            )
