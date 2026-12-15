# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from collections.abc import Iterator

# Complements of nucleotides and IUPAC codes; other characters are kept as is
REVERSE_COMPLEMENT = str.maketrans(
    "ACGTRYSWKMBDHVNacgtryswkmbdhvn",
    "TGCAYRSWMKVHDBNtgcayrswmkvhdbn",
)


def try_next[T](it: Iterator[T]) -> T | None:
    try:
        return next(it)
    except StopIteration:
        return None


def reverse_complement(seq: str) -> str:
    return seq[::-1].translate(REVERSE_COMPLEMENT)
