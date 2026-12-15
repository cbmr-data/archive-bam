# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import hashlib
import itertools

import pytest

from archive_bam.checksum import Checksum, ReadChecksums

READS = [b"@r1\nACGT\n+\nIIII\n", b"@r2 meta\nA\n+\n#\n", b"@r3\n\n+\n\n"]


def _hash(read: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(read, digest_size=8).digest(), "big")


def _checksum(reads: list[bytes]) -> Checksum:
    checksum = Checksum()
    for read in reads:
        checksum.add(read)

    return checksum


########################################################################################
## Checksum


def test_checksum__empty() -> None:
    assert Checksum() == Checksum(count=0, value=0)
    assert str(Checksum()) == "0 reads with hash 0000000000000000"


def test_checksum__is_sum_of_blake2b_hashes() -> None:
    checksum = _checksum(READS)

    assert checksum.count == 3
    assert checksum.value == sum(map(_hash, READS)) % 2**64
    assert str(checksum) == f"3 reads with hash {checksum.value:016x}"


def test_checksum__known_value() -> None:
    # blake2b with an 8-byte digest, interpreted as a big-endian number
    assert _checksum([b""]).value == 0xE4A6A0577479B2B4


def test_checksum__is_independent_of_order() -> None:
    expected = _checksum(READS)
    for reads in itertools.permutations(READS):
        assert _checksum(list(reads)) == expected


def test_checksum__identical_reads_do_not_cancel_out() -> None:
    single = _checksum(READS[:1])
    double = _checksum(READS[:1] * 2)

    assert double.count == 2
    assert double.value == (2 * single.value) % 2**64
    assert double.value != 0


@pytest.mark.parametrize(
    "read",
    [
        b"@r1\nACGT\n+\nIIIJ\n",  # quality
        b"@r1\nACGA\n+\nIIII\n",  # base
        b"@r1\nacgt\n+\nIIII\n",  # case
        b"@r1/1\nACGT\n+\nIIII\n",  # mate number
        b"@r1 \nACGT\n+\nIIII\n",  # empty meta-data
        b"@r1\nACGT\n+\nIIII",  # no final newline
    ],
)
def test_checksum__detects_changes(read: bytes) -> None:
    assert _checksum([read]) != _checksum(READS[:1])


def test_checksum__addition_is_modulo_2_64() -> None:
    lhs = Checksum(count=1, value=2**64 - 1)
    rhs = Checksum(count=2, value=2)

    assert lhs + rhs == Checksum(count=3, value=1)


def test_checksum__addition_equals_combined_reads() -> None:
    assert _checksum(READS[:1]) + _checksum(READS[1:]) == _checksum(READS)


########################################################################################
## ReadChecksums


def test_read_checksums__addition() -> None:
    lhs = ReadChecksums(Checksum(1, 2), Checksum(3, 4), Checksum(5, 6))
    rhs = ReadChecksums(Checksum(1, 1), Checksum(0, 0), Checksum(2, 2**64 - 6))

    assert lhs + rhs == ReadChecksums(Checksum(2, 3), Checksum(3, 4), Checksum(7, 0))
    assert sum([lhs, rhs], ReadChecksums()) == lhs + rhs


def test_read_checksums__differences() -> None:
    lhs = ReadChecksums(Checksum(1, 2), Checksum(3, 4), Checksum(5, 6))

    assert list(lhs.differences(lhs)) == []
    assert list(lhs.differences(ReadChecksums(Checksum(1, 2)))) == [
        ("mate2", Checksum(3, 4), Checksum()),
        ("unpaired", Checksum(5, 6), Checksum()),
    ]
    assert list(lhs.differences(ReadChecksums(Checksum(1, 3)))) == [
        ("mate1", Checksum(1, 2), Checksum(1, 3)),
        ("mate2", Checksum(3, 4), Checksum()),
        ("unpaired", Checksum(5, 6), Checksum()),
    ]


def test_read_checksums__tags() -> None:
    checksums = ReadChecksums(
        Checksum(0, 0), Checksum(12, 0xAB), Checksum(2**70, 2**64 - 1)
    )
    counts, hashes = checksums.to_tags()

    assert counts == f"0,12,{2**70}"
    assert hashes == "0000000000000000,00000000000000ab,ffffffffffffffff"
    assert ReadChecksums.from_tags(counts, hashes) == checksums


@pytest.mark.parametrize(
    ("counts", "hashes"),
    [
        ("0,0", "0000000000000000,0000000000000000,0000000000000000"),
        ("0,0,0", "0000000000000000,0000000000000000"),
        ("0,0,0,", "0000000000000000,0000000000000000,0000000000000000"),
        ("0,0,+1", "0000000000000000,0000000000000000,0000000000000000"),
        ("0,0, 1", "0000000000000000,0000000000000000,0000000000000000"),
        ("0,0,0", "0000000000000000,0000000000000000,00000000000000000"),
        ("0,0,0", "0000000000000000,0000000000000000,000000000000000"),
        ("0,0,0", "0000000000000000,0000000000000000,0x00000000000000"),
        ("0,0,0", "0000000000000000,0000000000000000,000000000000000A"),
    ],
)
def test_read_checksums__invalid_tags(counts: str, hashes: str) -> None:
    with pytest.raises(ValueError, match=r"expected 3|invalid"):
        ReadChecksums.from_tags(counts, hashes)
