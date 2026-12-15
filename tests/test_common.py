# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import random

import pytest

from archive_bam.common import reverse_complement, try_next

from .testutils import create_header, create_record

########################################################################################
## reverse_complement


@pytest.mark.parametrize(
    ("seq", "expected"),
    [
        ("", ""),
        ("A", "T"),
        ("C", "G"),
        ("G", "C"),
        ("T", "A"),
        ("N", "N"),
        ("ACGTN", "NACGT"),
        ("AACCGGTTN", "NAACCGGTT"),
        # IUPAC codes
        ("R", "Y"),
        ("Y", "R"),
        ("S", "S"),
        ("W", "W"),
        ("K", "M"),
        ("M", "K"),
        ("B", "V"),
        ("V", "B"),
        ("D", "H"),
        ("H", "D"),
        ("ACGTRYSWKMBDHVN", "NBDHVKMWSRYACGT"),
        # lowercase bases and IUPAC codes
        ("acgtn", "nacgt"),
        ("ryswkmbdhvn", "nbdhvkmwsry"),
        ("AcGt", "aCgT"),
        # other characters are unchanged
        ("=.-*U", "U*-.="),
    ],
)
def test_reverse_complement(seq: str, expected: str) -> None:
    assert reverse_complement(seq) == expected


@pytest.mark.parametrize(
    "seq",
    [
        "",
        "A",
        "ACGTN",
        "NNAACGTTTGCA",
        "GATTACA",
        "ACGTRYSWKMBDHVN",
        "acgtryswkmbdhvn",
        "=.-*U",
    ],
)
def test_reverse_complement__is_its_own_inverse(seq: str) -> None:
    assert reverse_complement(reverse_complement(seq)) == seq


# Every base that can be represented in BAM records (SAMv1, section 4.2.3)
BAM_BASES = "=ACMGRSVTWYHKDBN"


@pytest.mark.parametrize(
    "seq",
    [
        "A",
        "ACGTN",
        "NNAACGTTTGCA",
        "GATTACA",
        *BAM_BASES,
        BAM_BASES,
        pytest.param("".join(random.Random(1).choices(BAM_BASES, k=1000)), id="random"),
    ],
)
def test_reverse_complement__agrees_with_pysam(seq: str) -> None:
    record = create_record(
        create_header({}),
        name="test",
        flag=0x10 | 0x4,
        seq=seq,
        qual="I" * len(seq),
    )

    assert record.get_forward_sequence() == reverse_complement(seq)


########################################################################################
## try_next


def test_try_next__returns_items_then_none() -> None:
    it = iter([1, 2])

    assert try_next(it) == 1
    assert try_next(it) == 2
    assert try_next(it) is None
    assert try_next(it) is None


def test_try_next__empty_iterator() -> None:
    assert try_next(iter(())) is None


def test_try_next__falsy_values_are_returned() -> None:
    it = iter([0, "", None])

    assert try_next(it) == 0
    assert try_next(it) == ""
    assert try_next(it) is None
    assert try_next(it) is None
