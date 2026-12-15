# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import logging
import os
import shlex
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal, TypeAlias

import pysam
import typed_argparse as tap

import archive_bam.logging
from archive_bam.archive import (
    ArchivalError,
    ArchiveWriter,
    archive_read,
    create_alignment_archive,
    process_pe,
    process_se,
)
from archive_bam.checksum import Checksum, ReadChecksums
from archive_bam.fastq import MateSuffix, read_fastq_pe, read_fastq_se
from archive_bam.logging import LogLevel

Missing: TypeAlias = Literal["add", "abort"]  # noqa: UP040

# Default number of threads used to compress the output BAM file
DEFAULT_THREADS = 1


def _threads(value: str) -> int:
    """Parses the number of threads; at least 1"""
    try:
        threads = int(value)
    except ValueError:
        threads = 0

    if threads < 1:
        raise argparse.ArgumentTypeError(f"invalid number of threads: {value!r}")

    return threads


class Args(tap.TypedArgs):
    alignment: Path | None = tap.arg(
        help="Alignment file containing mapped or unmapped reads sorted by query name. "
        "If this file is omitted, the input FASTQ reads will be archived as unmapped "
        "alignments."
    )
    fastq1: Path = tap.arg(help="Mate 1 reads in FASTQ format")
    fastq2: Path | None = tap.arg(
        help="Mate 2 reads in FASTQ format; may be omitted if the alignment file does "
        "not contain mate 2 reads and when archiving SE FASTQ reads"
    )
    missing: Missing = tap.arg(
        help="How to handle reads not found in the BAM input: 'add' to emit "
        "them as unmapped, QC-failed reads; or 'abort' if any reads are not "
        "found",
        default="abort",
    )
    mate_suffix: MateSuffix = tap.arg(
        help="How mate numbers are removed from read names, which must match the "
        "names in the alignment file: 'auto' removes '/1' and '/2' (like e.g. bwa and "
        "samtools import), and for PE reads also '.1'/'.2' and ':1'/':2', but only if "
        "the names of the mates differ; 'none' keeps read names as they are; and '/', "
        "'.', or ':' requires that every read name ends with that character followed "
        "by the mate number",
        default="auto",
    )

    output: str = tap.arg(
        default="-",
        help="Output BAM filename, or '-' to write to STDOUT",
    )
    force: bool = tap.arg(help="Overwrite the output file if it already exists")
    threads: int = tap.arg(
        type=_threads,
        default=DEFAULT_THREADS,
        help="Number of threads used to compress the output BAM file in the "
        "background; with 1, the output is compressed by the main thread",
    )

    log_level: LogLevel = tap.arg(
        help="Log verbosity level; one of 'DEBUG', 'INFO', 'WARNING', 'ERROR', or "
        "'CRITICAL'",
        default="INFO",
    )


def archive_reads_se(
    mate1: Path,
    header: pysam.AlignmentHeader,
    *,
    mate_suffix: MateSuffix,
    checksum: Checksum,
) -> Iterable[pysam.AlignedSegment]:
    log = logging.getLogger(__name__)
    log.info("Creating archival BAM from '%s'", mate1)

    reads = read_fastq_se(mate1, mate_suffix=mate_suffix, checksum=checksum)

    return (archive_read(read, header=header) for read in reads)


def archive_reads_pe(
    mate1: Path,
    mate2: Path,
    header: pysam.AlignmentHeader,
    *,
    mate_suffix: MateSuffix,
    checksums: tuple[Checksum, Checksum],
) -> Iterable[pysam.AlignedSegment]:
    log = logging.getLogger(__name__)
    log.info("Creating archival BAM from '%s' and '%s'", mate1, mate2)

    reads = read_fastq_pe(mate1, mate2, mate_suffix=mate_suffix, checksums=checksums)
    for read1, read2 in reads:
        aln = archive_read(read1, header=header)
        aln.flag = 0x4D  # pair (0x1), r1/r2 unmapped (0x4 | 0x8), first (0x40)
        yield aln

        aln = archive_read(read2, header=header)
        aln.flag = 0x8D  # pair (0x1), r1/r2 unmapped (0x4 | 0x8), last (0x80)
        yield aln


def _write_summary_records(
    out: ArchiveWriter, checksums: ReadChecksums, args: Args
) -> None:
    """Writes the summary record, after checking that `dump` restores exactly the
    reads found in the FASTQ files (`checksums`) from the records written to `out`"""
    filenames = {"mate1": args.fastq1, "mate2": args.fastq2, "unpaired": args.fastq1}
    for name, expected, observed in checksums.differences(out.checksums):
        raise ArchivalError(
            f"archive cannot reproduce the reads in "
            f"{shlex.quote(str(filenames[name]))}: found {expected}, but `dump` "
            f"would write {observed}; this may be caused by bases that cannot be "
            "stored in SAM/BAM/CRAM files, such as lowercase or non-IUPAC bases "
            "(e.g. '.')"
        )

    out.write_summary(checksums)

    log = logging.getLogger(__name__)
    log.info("Archived %s from %s", checksums.mate1 + checksums.unpaired, args.fastq1)
    if args.fastq2 is not None:
        log.info("Archived %s from %s", checksums.mate2, args.fastq2)


def main(args: Args, *, arguments: Sequence[str]) -> None:
    """Runs the `archive` command; `arguments` are the command-line arguments that
    were parsed into `args`, and are recorded in the header of the archive"""
    # main may be called from tests
    if os.environ.get("PYTEST_VERSION") is None:
        archive_bam.logging.install(args.log_level)

    checksums = ReadChecksums()
    if args.alignment is None:
        with create_alignment_archive(
            args.output,
            force=args.force,
            arguments=arguments,
            threads=args.threads,
        ) as out:
            if args.fastq2 is None:
                reads = archive_reads_se(
                    args.fastq1,
                    out.header,
                    mate_suffix=args.mate_suffix,
                    checksum=checksums.unpaired,
                )
            else:
                reads = archive_reads_pe(
                    args.fastq1,
                    args.fastq2,
                    out.header,
                    mate_suffix=args.mate_suffix,
                    checksums=(checksums.mate1, checksums.mate2),
                )

            for read in reads:
                out.write(read)

            _write_summary_records(out, checksums, args)
    else:
        with (
            pysam.AlignmentFile(args.alignment, "rb") as alignments,
            create_alignment_archive(
                args.output,
                header=alignments.header,
                force=args.force,
                arguments=arguments,
                threads=args.threads,
            ) as out,
        ):
            if args.fastq2 is None:
                reads = process_se(
                    alignments=alignments,
                    fastqs=read_fastq_se(
                        args.fastq1,
                        mate_suffix=args.mate_suffix,
                        checksum=checksums.unpaired,
                    ),
                    missing=args.missing,
                    header=out.header,
                )
            else:
                reads = process_pe(
                    alignments=alignments,
                    fastqs=read_fastq_pe(
                        args.fastq1,
                        args.fastq2,
                        mate_suffix=args.mate_suffix,
                        checksums=(checksums.mate1, checksums.mate2),
                    ),
                    missing=args.missing,
                    header=out.header,
                )

            for read in reads:
                out.write(read)

            _write_summary_records(out, checksums, args)
