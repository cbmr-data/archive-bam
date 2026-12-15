# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator

# Hashes are summed modulo 2^64
_HASH_MASK = (1 << 64) - 1


@dataclasses.dataclass
class Checksum:
    """The number of reads in a FASTQ file and their order-independent hash"""

    count: int = 0
    value: int = 0

    def add(self, read: bytes) -> None:
        digest = hashlib.blake2b(read, digest_size=8).digest()

        self.count += 1
        self.value = (self.value + int.from_bytes(digest, "big")) & _HASH_MASK

    def __add__(self, other: Checksum) -> Checksum:
        return Checksum(
            count=self.count + other.count,
            value=(self.value + other.value) & _HASH_MASK,
        )

    def __str__(self) -> str:
        return f"{self.count} reads with hash {self.value:016x}"


@dataclasses.dataclass
class ReadChecksums:
    """Checksums of mate 1, mate 2, and unpaired reads"""

    mate1: Checksum = dataclasses.field(default_factory=Checksum)
    mate2: Checksum = dataclasses.field(default_factory=Checksum)
    unpaired: Checksum = dataclasses.field(default_factory=Checksum)

    def __add__(self, other: ReadChecksums) -> ReadChecksums:
        return ReadChecksums(
            mate1=self.mate1 + other.mate1,
            mate2=self.mate2 + other.mate2,
            unpaired=self.unpaired + other.unpaired,
        )

    def __iter__(self) -> Iterator[Checksum]:
        return iter((self.mate1, self.mate2, self.unpaired))

    def differences(
        self,
        other: ReadChecksums,
    ) -> Iterator[tuple[str, Checksum, Checksum]]:
        for label, lhs, rhs in (
            ("mate1", self.mate1, other.mate1),
            ("mate2", self.mate2, other.mate2),
            ("unpaired", self.unpaired, other.unpaired),
        ):
            if lhs != rhs:
                yield (label, lhs, rhs)

    def to_tags(self) -> tuple[str, str]:
        """Returns the counts (decimal) and hashes (hex) as comma-separated values, in
        the order mate 1, mate 2, and unpaired reads"""
        return (
            ",".join(str(it.count) for it in self),
            ",".join(f"{it.value:016x}" for it in self),
        )

    @classmethod
    def from_tags(cls, counts: str, hashes: str) -> ReadChecksums:
        """Parses values created with `to_tags`; raises ValueError if invalid"""
        count_values = counts.split(",")
        hash_values = hashes.split(",")
        if len(count_values) != 3 or len(hash_values) != 3:
            raise ValueError(f"expected 3 counts and hashes: {counts!r}, {hashes!r}")

        checksums: list[Checksum] = []
        for count, value in zip(count_values, hash_values, strict=True):
            if not (count.isdigit() and count.isascii()):
                raise ValueError(f"invalid read count {count!r}")
            elif not (
                len(value) == 16
                and value.isascii()
                and all(it in "0123456789abcdef" for it in value)
            ):
                raise ValueError(f"invalid hash {value!r}")

            checksums.append(Checksum(count=int(count), value=int(value, 16)))

        return cls(*checksums)
