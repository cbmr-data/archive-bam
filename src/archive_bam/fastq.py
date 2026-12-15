# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import dataclasses
import gzip
import itertools
import re
import shlex
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO, Literal, TypeAlias

from isal.igzip_lib import IsalError

from archive_bam.bam import array_to_phred33, phred33_to_array
from archive_bam.checksum import Checksum
from archive_bam.common import reverse_complement
from archive_bam.fileutils import open_ro

# How mate numbers are removed from read names (see `read_fastq_se`/`read_fastq_pe`):
# automatically, never, or a separator that must precede the mate number in every read
MateSuffix: TypeAlias = Literal["auto", "none", "/", ".", ":"]  # noqa: UP040

# Characters that may separate mate numbers from the rest of the read name
MATE_SEPARATORS = "/.:"

# Read names end at the first whitespace character (C `isspace`), like with mappers
HEADER_SEPARATORS = frozenset(" \t\v\f\r")
_HEADER_SEPARATOR = re.compile("[ \t\v\f\r]")


class FASTQError(RuntimeError):
    pass


@dataclasses.dataclass(init=False)
class Fastq:
    name: str
    mate: str | None
    meta: str | None
    seq: str
    qual: array.array[int]
    # The whitespace character separating the read name and the meta-data
    separator: str

    def __init__(
        self,
        name: str,
        mate: str | None,
        meta: str | None,
        seq: str,
        qual: array.array[int] | str,
        *,
        separator: str = " ",
    ) -> None:
        self.name = name
        self.mate = mate
        self.meta = meta
        self.seq = seq
        self.qual = phred33_to_array(qual) if isinstance(qual, str) else qual
        self.separator = separator

    @property
    def header(self) -> str:
        """Returns the header of the FASTQ record, without the leading `@`"""
        header = self.name if self.mate is None else f"{self.name}{self.mate}"

        return header if self.meta is None else f"{header}{self.separator}{self.meta}"

    def to_bytes(self) -> bytes:
        """Returns the FASTQ record as bytes"""
        quals = array_to_phred33(self.qual)
        # meta-data may contain non-ASCII bytes, decoded as lone surrogates
        text = f"@{self.header}\n{self.seq}\n+\n{quals}\n"

        return text.encode("ascii", "surrogateescape")

    def reverse_complement(self) -> "Fastq":
        return Fastq(
            name=self.name,
            mate=self.mate,
            meta=self.meta,
            seq=reverse_complement(self.seq),
            qual=self.qual[::-1],
            separator=self.separator,
        )


def _quote(filename: Path) -> str:
    return shlex.quote(str(filename))


def _is_graphic(value: str) -> bool:
    """Returns true if the value only contains printable, non-space ASCII characters"""
    return value.isascii() and value.isprintable() and " " not in value


def _read_fastq(filename: Path, checksum: Checksum | None = None) -> Iterator[Fastq]:
    try:
        with open_ro(filename) as handle:
            yield from _parse_fastq(handle, filename, checksum)
    except (EOFError, gzip.BadGzipFile, IsalError) as error:  # ty: ignore[invalid-exception-caught]
        raise FASTQError(f"error reading {_quote(filename)}: {error}") from error


def _parse_fastq(
    handle: IO[str],
    filename: Path,
    checksum: Checksum | None,
) -> Iterator[Fastq]:
    """Parses FASTQ records; if `checksum` is set, then every record is added to it as
    the raw lines, except for line terminators and the content of the `+` line"""
    line = 1

    def _error(message: str) -> FASTQError:
        return FASTQError(f"{message} in record at line {line} of {_quote(filename)}")

    readline = handle.readline
    while raw_header := readline():
        header = raw_header.removesuffix("\n").removesuffix("\r")
        seq = readline().removesuffix("\n").removesuffix("\r")
        sep = readline().removesuffix("\n").removesuffix("\r")
        qual = readline().removesuffix("\n").removesuffix("\r")

        if not header.startswith("@"):
            raise _error("malformed header")

        separator = " "
        name, meta = header[1:], None
        if match := _HEADER_SEPARATOR.search(name):
            separator = match.group()
            name, meta = name[: match.start()], name[match.end() :]

        if not name:
            raise _error("empty read name")
        elif not _is_graphic(name):
            raise _error("invalid character in read name")
        elif not sep.startswith("+"):
            raise _error("wrong separator char")
        elif len(seq) != len(qual):
            raise _error("sequence/quality length mismatching")
        elif not _is_graphic(seq):
            raise _error("invalid character in sequence")
        elif not _is_graphic(qual):
            raise _error("invalid character in qualities")

        record = Fastq(
            name=name,
            mate=None,
            meta=meta,
            seq=seq,
            qual=qual,
            separator=separator,
        )

        if checksum is not None:
            raw = f"{header}\n{seq}\n+\n{qual}\n"
            checksum.add(raw.encode("ascii", "surrogateescape"))

        yield record

        line += 4


def _remove_mate_suffix(read: Fastq, suffixes: Iterable[str]) -> bool:
    for suffix in suffixes:
        if len(read.name) > len(suffix) and read.name.endswith(suffix):
            read.name = read.name[: -len(suffix)]
            read.mate = suffix
            return True

    return False


def read_fastq_se(
    filename: Path,
    *,
    mate_suffix: MateSuffix = "auto",
    checksum: Checksum | None = None,
) -> Iterator[Fastq]:
    """Reads SE reads. With `auto`, `/1` and `/2` suffixes are removed from the read
    names where present, like `samtools import` and mappers such as `bwa` do. With a
    separator, every read name must end with that separator and `1` or `2`, which is
    removed. With `none`, read names are not changed. Every read is added to
    `checksum`, if set, as found in the FASTQ file."""
    for index, read in enumerate(_read_fastq(filename, checksum)):
        match mate_suffix:
            case "auto":
                _remove_mate_suffix(read, ("/1", "/2"))
            case "none":
                pass
            case separator:
                suffixes = (f"{separator}1", f"{separator}2")
                if not _remove_mate_suffix(read, suffixes):
                    raise FASTQError(
                        f"mate suffix {' or '.join(suffixes)} not found in read name "
                        f"{read.name!r} in record at line {4 * index + 1} of "
                        f"{_quote(filename)}"
                    )

        yield read


def _remove_mate_suffixes(read_1: Fastq, read_2: Fastq, separator: str) -> bool:
    suffix_1, suffix_2 = f"{separator}1", f"{separator}2"
    if not (
        len(read_1.name) > len(suffix_1)
        and len(read_2.name) > len(suffix_2)
        and read_1.name.endswith(suffix_1)
        and read_2.name.endswith(suffix_2)
    ):
        return False

    _remove_mate_suffix(read_1, (suffix_1,))
    _remove_mate_suffix(read_2, (suffix_2,))

    return True


def read_fastq_pe(
    filename_1: Path,
    filename_2: Path,
    *,
    mate_suffix: MateSuffix = "auto",
    checksums: tuple[Checksum, Checksum] | None = None,
) -> Iterator[tuple[Fastq, Fastq]]:
    """Reads PE reads. With `auto`, mate suffixes are only removed if the names of
    mates differ, in which case they must end with the same separator (`/`, `.`, or
    `:`) followed by `1` for mate 1 and `2` for mate 2. With a separator, every read
    name must end with that suffix. With `none`, read names are not changed. Mates must
    have the same names once suffixes have been removed. Every read is added to the
    checksum of its mate, if set, as found in the FASTQ files."""
    checksum_1, checksum_2 = (None, None) if checksums is None else checksums

    def _location(index: int) -> str:
        return (
            f"in records at line {4 * index + 1} of {_quote(filename_1)} and "
            f"{_quote(filename_2)}"
        )

    reads = itertools.zip_longest(
        _read_fastq(filename_1, checksum_1),
        _read_fastq(filename_2, checksum_2),
    )
    for index, (read_1, read_2) in enumerate(reads):
        if read_1 is None or read_2 is None:
            shorter, longer = filename_1, filename_2
            if read_2 is None:
                shorter, longer = longer, shorter

            raise FASTQError(
                f"{_quote(shorter)} contains fewer reads than {_quote(longer)}"
            )

        match mate_suffix:
            case "auto":
                if read_1.name != read_2.name:
                    for separator in MATE_SEPARATORS:
                        if _remove_mate_suffixes(read_1, read_2, separator):
                            break
            case "none":
                pass
            case separator:
                if not _remove_mate_suffixes(read_1, read_2, separator):
                    raise FASTQError(
                        f"mate suffixes {separator}1 and {separator}2 not found in "
                        f"read names {read_1.name!r} and {read_2.name!r} "
                        f"{_location(index)}"
                    )

        if read_1.name != read_2.name:
            raise FASTQError(
                f"read names {read_1.name!r} and {read_2.name!r} do not match "
                f"{_location(index)}"
            )

        yield (read_1, read_2)
