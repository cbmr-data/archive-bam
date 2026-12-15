# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import dataclasses
import itertools
from collections.abc import Iterable
from typing import Protocol, cast

import pysam


class NamedRecord(Protocol):
    query_name: str | None
    flag: int


class BAMError(RuntimeError):
    pass


@dataclasses.dataclass
class GroupedRecords[R]:
    name: str | None
    read1: R
    read2: R | None = None
    extra: list[R] = dataclasses.field(default_factory=list[R])


def group_alignments[R: NamedRecord](
    handle: Iterable[R],
) -> Iterable[GroupedRecords[R]]:
    nrecords = 1
    for query_name, records in itertools.groupby(handle, lambda it: it.query_name):
        if query_name is None:
            query_name = f"<{nrecords}+ unnamed record(s)>"

        read1: R | None = None
        read2: R | None = None
        extra: list[R] = []

        for record in records:
            nrecords += 1

            if record.flag & 0x900 == 0:  # primary line, c.f. spec 1.4
                if record.flag & 0x1:  # segmented
                    if record.flag & 0x40:  # first segment
                        if read1 is not None:
                            raise BAMError(f"multiple read1 records for {query_name!r}")
                        read1 = record
                    elif record.flag & 0x80:  # last segment
                        if read2 is not None:
                            raise BAMError(f"multiple read2 records for {query_name!r}")
                        read2 = record
                    else:
                        raise BAMError(f"unsupported BAM segment for {query_name!r}")
                elif read1 is not None:
                    raise BAMError(f"multiple records named {query_name!r}")
                else:
                    read1 = record
            else:
                extra.append(record)

        if read1 is None and read2 is None:
            raise BAMError(f"no primary line for {query_name!r}")
        elif read1 is None:
            raise BAMError(f"read1 not found for {query_name!r}")
        elif read1.flag & 0x1 and read2 is None:
            raise BAMError(f"read2 not found for {query_name!r}")

        yield GroupedRecords[R](
            name=query_name,
            read1=read1,
            read2=read2,
            extra=extra,
        )


def get_read_group(header: pysam.AlignmentHeader) -> str | None:
    readgroups = header.get("RG", ())  # ty: ignore[missing-attribute]

    if len(readgroups) == 1:
        return cast("str", readgroups[0]["ID"])
    elif len(readgroups) > 1:
        raise BAMError("BAM file contains multiple read groups")
    else:
        return None


def append_soft_clipping(
    cigar: list[tuple[int, int]] | None,
    count: int,
) -> list[tuple[int, int]]:
    """Append `count` soft-clipped bases to the alignment. If the alignment contains
    trailing hard-clipped bases, then `count` must be <= than the number of hard-clipped
    bases. Any trailing hard-clipped bases are placed 1:1 with soft-clipped bases."""

    if not cigar:
        return [(4, count)]

    if cigar[-1][0] == 5:
        if cigar[-1][1] > count:
            raise BAMError("mismatch between hard and soft-clipping")
        cigar.pop()

    if cigar and cigar[-1][0] == 4:
        count += cigar.pop()[1]

    cigar.append((4, count))
    return cigar


def prepend_soft_clipping(
    cigar: list[tuple[int, int]] | None,
    count: int,
) -> list[tuple[int, int]]:
    """Prepend `count` soft-clipped bases to the alignment. If the alignment contains
    leading hard-clipped bases, then `count` must be <= than the number of hard-clipped
    bases. Any leading hard-clipped bases are placed 1:1 with soft-clipped bases."""

    if not cigar:
        return [(4, count)]

    cigar.reverse()
    append_soft_clipping(cigar, count)
    cigar.reverse()

    return cigar


def get_cigar_query_length(cigar: list[tuple[int, int]] | None) -> int | None:
    if cigar is not None:
        query_length = 0
        for op, count in cigar:
            if op in (0, 1, 4, 7, 8):
                query_length += count

        return query_length

    return None


# Translation tables between Phred+33 encoded qualities and scores; characters outside
# of `!` to DEL (score 94) are mapped to 0xFF, which is not a valid score
_PHRED33_DECODE = bytes(i - 33 if 33 <= i < 128 else 0xFF for i in range(256))
_PHRED33_ENCODE = bytes((i + 33) & 0xFF for i in range(256))


def phred33_to_array(value: str) -> array.array[int]:
    scores = value.encode("ascii").translate(_PHRED33_DECODE)
    if b"\xff" in scores:
        raise ValueError(f"invalid Phred+33 qualities {value!r}")

    return array.array("B", scores)


def array_to_phred33(value: array.array[int]) -> str:
    return value.tobytes().translate(_PHRED33_ENCODE).decode("ascii")
