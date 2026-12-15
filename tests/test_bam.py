# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import dataclasses
import re

import pysam
import pytest

from archive_bam.bam import (
    BAMError,
    GroupedRecords,
    append_soft_clipping,
    array_to_phred33,
    get_cigar_query_length,
    get_read_group,
    group_alignments,
    phred33_to_array,
    prepend_soft_clipping,
)

from .testutils import create_header, create_record

# A (op, len) tuple for every CIGAR operation in legal order
ALL_CIGAR_OPS = [
    (5, 2),  # Hard clipping (H)
    (4, 3),  # Soft clipping (C)
    (0, 4),  # Alignment match (M)
    (1, 5),  # Insertion (I)
    (2, 6),  # Deletion (D)
    (3, 7),  # Skipped region (S)
    (6, 8),  # Padding (P)
    (7, 9),  # Sequence match (=)
    (8, 10),  # Sequence mismatch (X)
]

########################################################################################
## append_soft_clipping / prepend_soft_clipping


def test_append_soft_clipping() -> None:
    assert append_soft_clipping(None, 15) == [(4, 15)]
    assert append_soft_clipping([], 15) == [(4, 15)]
    assert append_soft_clipping([(0, 10)], 15) == [(0, 10), (4, 15)]
    assert append_soft_clipping([(0, 10), (1, 5), (0, 13)], 15) == [
        (0, 10),
        (1, 5),
        (0, 13),
        (4, 15),
    ]
    assert append_soft_clipping([(0, 10), (4, 5)], 15) == [(0, 10), (4, 20)]
    assert append_soft_clipping([(0, 10), (5, 15)], 15) == [(0, 10), (4, 15)]
    assert append_soft_clipping([(0, 10), (4, 5), (5, 10)], 15) == [(0, 10), (4, 20)]

    with pytest.raises(BAMError, match="mismatch between hard and soft"):
        append_soft_clipping([(0, 10), (5, 15)], 10)


def test_prepend_soft_clipping() -> None:
    assert prepend_soft_clipping(None, 15) == [(4, 15)]
    assert prepend_soft_clipping([], 15) == [(4, 15)]
    assert prepend_soft_clipping([(0, 10)], 15) == [(4, 15), (0, 10)]
    assert prepend_soft_clipping([(0, 13), (1, 5), (0, 10)], 15) == [
        (4, 15),
        (0, 13),
        (1, 5),
        (0, 10),
    ]
    assert prepend_soft_clipping([(4, 5), (0, 10)], 15) == [(4, 20), (0, 10)]
    assert prepend_soft_clipping([(5, 15), (0, 10)], 15) == [(4, 15), (0, 10)]
    assert prepend_soft_clipping([(5, 10), (4, 5), (0, 10)], 15) == [(4, 20), (0, 10)]

    with pytest.raises(BAMError, match="mismatch between hard and soft"):
        prepend_soft_clipping([(5, 15), (0, 10)], 10)


@pytest.mark.parametrize("count", [10, 15])
def test_append_soft_clipping__hard_clipping_only(count: int) -> None:
    assert append_soft_clipping([(5, 10)], count) == [(4, count)]


@pytest.mark.parametrize("count", [10, 15])
def test_prepend_soft_clipping__hard_clipping_only(count: int) -> None:
    assert prepend_soft_clipping([(5, 10)], count) == [(4, count)]


def test_append_soft_clipping__other_operations_are_untouched() -> None:
    cigar = [*ALL_CIGAR_OPS[:-1], (8, 10), (4, 3), (5, 2)]

    assert append_soft_clipping(list(cigar), 7) == [*cigar[:-2], (4, 10)]


def test_prepend_soft_clipping__other_operations_are_untouched() -> None:
    cigar = ALL_CIGAR_OPS

    assert prepend_soft_clipping(list(cigar), 7) == [(4, 10), *cigar[2:]]


########################################################################################
## get_cigar_query_length


@pytest.mark.parametrize(
    ("op", "consumes_query"),
    [
        (0, True),  # M
        (1, True),  # I
        (2, False),  # D
        (3, False),  # N
        (4, True),  # S
        (5, False),  # H
        (6, False),  # P
        (7, True),  # =
        (8, True),  # X
    ],
)
def test_get_cigar_query_length__operations(op: int, *, consumes_query: bool) -> None:
    assert get_cigar_query_length([(op, 7)]) == (7 if consumes_query else 0)


def test_get_cigar_query_length__no_cigar() -> None:
    assert get_cigar_query_length(None) is None
    assert get_cigar_query_length([]) == 0


def test_get_cigar_query_length__agrees_with_pysam() -> None:
    record = create_record(create_header({"chr": 1000}), name="test")
    record.cigartuples = ALL_CIGAR_OPS

    assert get_cigar_query_length(ALL_CIGAR_OPS) == record.infer_query_length()
    assert get_cigar_query_length(ALL_CIGAR_OPS) == 3 + 4 + 5 + 9 + 10


########################################################################################
## phred33_to_array / array_to_phred33


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("", []),
        ("!", [0]),
        ("~", [93]),
        ("!5I~", [0, 20, 40, 93]),
    ],
)
def test_phred33_conversion(text: str, values: list[int]) -> None:
    assert phred33_to_array(text) == array.array("B", values)
    assert array_to_phred33(array.array("B", values)) == text


def test_phred33_conversion__all_valid_scores() -> None:
    text = "".join(chr(33 + score) for score in range(94))

    assert phred33_to_array(text) == array.array("B", range(94))
    assert array_to_phred33(phred33_to_array(text)) == text


########################################################################################
## get_read_group


def _header_with_read_groups(*names: str) -> pysam.AlignmentHeader:
    return pysam.AlignmentHeader.from_dict(
        {
            "HD": {"VN": "1.6"},
            "SQ": [{"SN": "chr", "LN": 1000}],
            "RG": [{"ID": name, "SM": "sample"} for name in names],
        }
    )


def test_get_read_group__no_read_groups() -> None:
    assert get_read_group(create_header({"chr": 1000})) is None


def test_get_read_group__one_read_group() -> None:
    assert get_read_group(_header_with_read_groups("lib1")) == "lib1"


def test_get_read_group__multiple_read_groups() -> None:
    with pytest.raises(BAMError, match="multiple read groups"):
        get_read_group(_header_with_read_groups("lib1", "lib2"))


########################################################################################
## group_alignments


@dataclasses.dataclass
class MockAlignment:
    query_name: str | None
    flag: int


def _group(
    *records: tuple[str | None, int],
) -> list[GroupedRecords[MockAlignment]]:
    return list(group_alignments(MockAlignment(name, flag) for name, flag in records))


def _summarize(
    *records: tuple[str | None, int],
) -> list[tuple[str | None, int, int | None, list[int]]]:
    return [
        (
            group.name,
            group.read1.flag,
            None if group.read2 is None else group.read2.flag,
            [it.flag for it in group.extra],
        )
        for group in _group(*records)
    ]


def test_group_alignments__no_alignments() -> None:
    records: list[MockAlignment] = []
    assert list(group_alignments(records)) == []


def test_group_alignments__single_end() -> None:
    assert _summarize(("a", 0x0), ("b", 0x10), ("c", 0x4)) == [
        ("a", 0x0, None, []),
        ("b", 0x10, None, []),
        ("c", 0x4, None, []),
    ]


@pytest.mark.parametrize(
    "flags",
    [
        pytest.param((0x41, 0x81), id="read1-first"),
        pytest.param((0x81, 0x41), id="read2-first"),
    ],
)
def test_group_alignments__paired_end(flags: tuple[int, int]) -> None:
    assert _summarize(*(("a", flag) for flag in flags), ("b", 0x4D), ("b", 0x8D)) == [
        ("a", 0x41, 0x81, []),
        ("b", 0x4D, 0x8D, []),
    ]


@pytest.mark.parametrize(
    ("flags", "extra"),
    [
        pytest.param((0x100, 0x0), [0x100], id="secondary-before"),
        pytest.param((0x0, 0x100), [0x100], id="secondary-after"),
        pytest.param((0x800, 0x0), [0x800], id="supplementary-before"),
        pytest.param((0x0, 0x800, 0x100), [0x800, 0x100], id="both-after"),
    ],
)
def test_group_alignments__single_end_with_non_primary_records(
    flags: tuple[int, ...],
    extra: list[int],
) -> None:
    assert _summarize(*(("a", flag) for flag in flags)) == [("a", 0x0, None, extra)]


@pytest.mark.parametrize(
    ("flags", "extra"),
    [
        pytest.param((0x141, 0x41, 0x81), [0x141], id="before"),
        pytest.param((0x41, 0x881, 0x81), [0x881], id="between"),
        pytest.param((0x41, 0x81, 0x141, 0x881), [0x141, 0x881], id="after"),
        pytest.param((0x841, 0x81, 0x181, 0x41), [0x841, 0x181], id="interleaved"),
    ],
)
def test_group_alignments__paired_end_with_non_primary_records(
    flags: tuple[int, ...],
    extra: list[int],
) -> None:
    assert _summarize(*(("a", flag) for flag in flags)) == [("a", 0x41, 0x81, extra)]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        pytest.param((0x81,), "read1 not found for 'a'", id="missing-read1"),
        pytest.param((0x41,), "read2 not found for 'a'", id="missing-read2"),
        pytest.param(
            (0x41, 0x81, 0x41), "multiple read1 records for 'a'", id="duplicate-read1"
        ),
        pytest.param(
            (0x41, 0x81, 0x81), "multiple read2 records for 'a'", id="duplicate-read2"
        ),
        pytest.param((0x0, 0x0), "multiple records named 'a'", id="multiple-unpaired"),
        pytest.param((0x41, 0x0), "multiple records named 'a'", id="paired-unpaired"),
        pytest.param((0x0, 0x41), "multiple read1 records", id="unpaired-paired"),
        pytest.param((0x100, 0x800), "no primary line for 'a'", id="non-primary-only"),
        pytest.param((0x1,), "unsupported BAM segment for 'a'", id="no-segment-flag"),
    ],
)
def test_group_alignments__invalid_groups(
    flags: tuple[int, ...],
    message: str,
) -> None:
    with pytest.raises(BAMError, match=message):
        _group(("before", 0x0), *(("a", flag) for flag in flags), ("after", 0x0))


@pytest.mark.parametrize("flag", [0x40, 0x80])
def test_group_alignments__segment_flags_without_paired_flag_are_ignored(
    flag: int,
) -> None:
    # SAMv1 1.4: "If 0x1 is unset, no assumptions can be made about [...] 0x80"
    assert _summarize(("a", flag)) == [("a", flag, None, [])]


def test_group_alignments__unnamed_records_are_named_by_position() -> None:
    assert _summarize((None, 0x0), ("a", 0x41), ("a", 0x81), (None, 0x4)) == [
        ("<1+ unnamed record(s)>", 0x0, None, []),
        ("a", 0x41, 0x81, []),
        ("<4+ unnamed record(s)>", 0x4, None, []),
    ]


def test_group_alignments__consecutive_unnamed_records() -> None:
    with pytest.raises(
        BAMError, match=re.escape("multiple records named '<1+ unnamed record(s)>'")
    ):
        _group((None, 0x0), (None, 0x0))


def test_group_alignments__non_adjacent_duplicate_names_are_not_detected() -> None:
    assert _summarize(("a", 0x0), ("b", 0x0), ("a", 0x0)) == [
        ("a", 0x0, None, []),
        ("b", 0x0, None, []),
        ("a", 0x0, None, []),
    ]
