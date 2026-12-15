# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from __future__ import annotations

import logging
import sys
from importlib import metadata

import typed_argparse as tap

from archive_bam.archive import ArchivalError, UnarchivalError
from archive_bam.bam import BAMError
from archive_bam.commands.archive import Args as ArchiveArgs
from archive_bam.commands.archive import main as archive_main
from archive_bam.commands.dump import Args as DumpArgs
from archive_bam.commands.dump import main as dump_main
from archive_bam.fastq import FASTQError

# Errors reported without a traceback; other exceptions indicate bugs. This includes
# `BrokenPipeError`, and errors writing to a closed pipe reported by htslib
EXPECTED_ERRORS = (
    ArchivalError,
    UnarchivalError,
    BAMError,
    FASTQError,
    ValueError,
    OSError,
)


def run(args: list[str]) -> None:
    """Runs the `archive-bam` command `args`; exceptions are propagated"""
    parser = tap.Parser(
        tap.SubParserGroup(
            tap.SubParser(
                "archive",
                ArchiveArgs,
                help="Create archival BAM using original FASTQ reads",
            ),
            tap.SubParser(
                "dump",
                DumpArgs,
                help="Dump FASTQ reads from name-sorted archival BAM",
            ),
        ),
        description=f"archive-bam v{_version()}",
    ).bind(
        tap.Binding(ArchiveArgs, lambda parsed: archive_main(parsed, arguments=args)),
        dump_main,
    )

    parser.run(raw_args=args)


def entrypoint(args: list[str] | None = None) -> None:
    """Runs `archive-bam` with `args` (default `sys.argv[1:]`). Expected errors are
    logged as CRITICAL, and exit with exit code 1"""
    log = logging.getLogger(__name__)

    try:
        run(sys.argv[1:] if args is None else args)
    except KeyboardInterrupt:
        log.critical("terminating due to keyboard interrupt")
        sys.exit(130)  # 2 (SIGINT) + 128
    except EXPECTED_ERRORS as error:
        _log_error(log, error)
        sys.exit(1)


def _log_error(log: logging.Logger, error: BaseException) -> None:
    """Logs an error and any errors that it was raised while handling, starting with
    the original error: pysam, for example, replaces errors in corrupt files with an
    error from closing the file (`Closing failed: Success`)"""
    errors = [error]
    # errors raised `from` another error are assumed to describe it
    while error.__cause__ is None and not error.__suppress_context__:
        if error.__context__ is None:
            break

        error = error.__context__
        errors.append(error)

    log.critical("%s", _describe(errors[-1]))
    for error in reversed(errors[:-1]):
        log.critical("followed by error: %s", _describe(error))

    log.debug("traceback of error:", exc_info=errors[0])


def _describe(error: BaseException) -> str:
    return str(error) or type(error).__name__


def _version() -> str:
    try:
        return metadata.version("archive-bam")
    except metadata.PackageNotFoundError:  # pragma: no cover - source checkout
        return "unknown"


if __name__ == "__main__":
    entrypoint()
