# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
"""Simulated trimming and mapping pipeline"""

from __future__ import annotations

import array
import copy
import dataclasses
import itertools
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, get_args

import pysam

from .testutils import (
    AlignmentFormat,
    Compression,
    write_alignments,
    write_fastq,
)

__all__ = [
    "ALIGNMENTS",
    "LAYOUTS",
    "LOSSY_PROCESSING",
    "MISSING",
    "MODIFIED_SUFFIX",
    "NAME_STYLES",
    "ORIENTATIONS",
    "PROCESSING",
    "READ_GROUP",
    "Alignment",
    "Dataset",
    "Environment",
    "Layout",
    "Missing",
    "NameStyle",
    "Processing",
    "Read",
    "Simulator",
    "Template",
    "normalize",
    "pairwise",
    "reverse_complement",
]

BASES = "ACGT"
# Ambiguous IUPAC codes; all of these can be represented in SAM/BAM/CRAM
IUPAC = "RYSWKMBDHVN"
# Characters that can be represented in SAM/BAM/CRAM (SAMv1, section 4.2.3)
_BAM_BASES = frozenset("=ACMGRSVTWYHKDBN")
_HTSLIB_BASES = str.maketrans("0123U", "ACGTT")
_COMPLEMENT = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")

REFERENCE_NAME = "chr1"
REFERENCE_LENGTH = 10_000
READ_LENGTH = 50
READ_GROUP = "lib1"
MODIFIED_SUFFIX = ":::modified"

# CIGAR operations
M, I, D, N, S, H, P, EQ, X = range(9)  # noqa: E741

type Processing = Literal[
    "untouched",
    "trim-5p",
    "trim-3p",
    "trim-both",
    "empty",
    "masked",
    "requal",
    "lowercase",
    "non-iupac",
]

# Processing that results in reads that cannot be stored in SAM/BAM/CRAM files, which
# `archive` rejects; these are not included in the template libraries
LOSSY_PROCESSING: tuple[Processing, ...] = ("lowercase", "non-iupac")
PROCESSING: tuple[Processing, ...] = tuple(
    it for it in get_args(Processing.__value__) if it not in LOSSY_PROCESSING
)

type Alignment = Literal[
    "unmapped",
    "match",
    "soft-clipped",
    "hard-clipped-5p",
    "hard-clipped-3p",
    "complex",
]
ALIGNMENTS: tuple[Alignment, ...] = get_args(Alignment.__value__)

# Orientations of mate 1 and mate 2 (reverse strand or not)
ORIENTATIONS = ((False, True), (True, False), (False, False), (True, True))

type Layout = Literal["SE", "PE", "SE-unaligned", "PE-unaligned"]
LAYOUTS: tuple[Layout, ...] = get_args(Layout.__value__)

type NameStyle = Literal["plain", "slash", "dot", "colon", "illumina", "sra", "ont"]
NAME_STYLES: tuple[NameStyle, ...] = get_args(NameStyle.__value__)

type Missing = Literal["none", "start", "middle", "end"]
MISSING: tuple[Missing, ...] = get_args(Missing.__value__)

# Comments (separator and meta-data following the read name and mate suffix) used for
# name styles without a specific format
_COMMENTS = (
    "",
    " meta",
    " meta  with  spaces",
    "  leading space",
    " BC:Z:ACGT RX:Z:TTGA",
    # as written by `samtools fastq -T`
    "\tBC:Z:ACGT\tRX:Z:TTGA",
    # empty meta-data
    " ",
    "\t",
)


def reverse_complement(seq: str) -> str:
    return seq[::-1].translate(_COMPLEMENT)


def normalize(seq: str) -> str:
    """Applies the normalization of bases stored in SAM/BAM/CRAM files by htslib:
    lowercase bases are uppercased, `0123` and `U` become `ACGT` and `T`, and other
    characters outside of `=ACMGRSVTWYHKDBN` become `N`"""
    seq = seq.upper().translate(_HTSLIB_BASES)
    return "".join(it if it in _BAM_BASES else "N" for it in seq)


def pairwise(sizes: Sequence[int]) -> list[tuple[int, ...]]:
    """Returns combinations of indices into dimensions with the given sizes, covering
    every pair of values from any two dimensions at least once (greedy algorithm)"""
    dims = range(len(sizes))
    uncovered = {
        ((i, a), (j, b))
        for i, j in itertools.combinations(dims, 2)
        for a in range(sizes[i])
        for b in range(sizes[j])
    }

    def _pair(dim_a: int, a: int, dim_b: int, b: int) -> tuple[tuple[int, int], ...]:
        return ((dim_a, a), (dim_b, b)) if dim_a < dim_b else ((dim_b, b), (dim_a, a))

    def _score(case: dict[int, int], dim: int, value: int) -> tuple[int, int]:
        covered = sum(_pair(dim, value, k, v) in uncovered for k, v in case.items())
        return (covered, -value)

    cases: list[tuple[int, ...]] = []
    while uncovered:
        (i, a), (j, b) = min(uncovered)
        case = {i: a, j: b}
        for dim in dims:
            if dim not in case:
                scores = [_score(case, dim, value) for value in range(sizes[dim])]
                case[dim] = scores.index(max(scores))

        for i, j in itertools.combinations(dims, 2):
            uncovered.discard(((i, case[i]), (j, case[j])))

        cases.append(tuple(case[dim] for dim in dims))

    return cases


########################################################################################


@dataclasses.dataclass(frozen=True)
class Read:
    name: str
    mate: str
    comment: str
    seq: str
    qual: str

    @property
    def header(self) -> str:
        return f"{self.name}{self.mate}{self.comment}"

    def to_fastq(self) -> str:
        return f"@{self.header}\n{self.seq}\n+\n{self.qual}\n"


@dataclasses.dataclass(frozen=True)
class Template:
    """One (SE) or two (PE) FASTQ reads (sequences/qualities), and the alignments
    derived from them; names are assigned when a `Dataset` is built"""

    description: str
    reads: tuple[tuple[str, str], ...]
    records: tuple[pysam.AlignedSegment, ...]


@dataclasses.dataclass(frozen=True)
class _Mate:
    seq: str
    qual: str
    record: pysam.AlignedSegment
    extra: tuple[pysam.AlignedSegment, ...] = ()


class Simulator:
    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)
        self.reference = self.random_bases(REFERENCE_LENGTH)
        self.header = pysam.AlignmentHeader.from_dict(
            {
                "HD": {"VN": "1.6", "SO": "unsorted", "GO": "query"},
                "SQ": [{"SN": REFERENCE_NAME, "LN": REFERENCE_LENGTH}],
            }
        )

    def write_reference(self, path: Path) -> Path:
        lines = [self.reference[i : i + 60] for i in range(0, REFERENCE_LENGTH, 60)]
        path.write_text("".join(f"{line}\n" for line in [f">{REFERENCE_NAME}", *lines]))
        pysam.faidx(str(path))

        return path

    def random_bases(self, length: int, alphabet: str = BASES) -> str:
        return "".join(self._rng.choices(alphabet, k=length))

    def random_qualities(self, length: int) -> str:
        return "".join(chr(33 + self._rng.randint(2, 41)) for _ in range(length))

    ####################################################################################
    ## Template libraries

    def se_templates(
        self,
        processing: Sequence[Processing] = PROCESSING,
    ) -> list[Template]:
        """Every combination of read processing and alignment for SE reads"""
        templates: list[Template] = []
        for kind, alignment, reverse, extra in itertools.product(
            processing, ALIGNMENTS, (False, True), (False, True)
        ):
            # empty reads cannot be mapped, and unmapped reads have no strand/extras
            mapped = kind != "empty" and alignment != "unmapped"
            if not mapped and (reverse or extra or alignment != "unmapped"):
                continue

            mate = self.mate(
                processing=kind,
                alignment=alignment,
                reverse=reverse,
                extra=extra,
            )
            templates.append(
                Template(
                    description=f"{kind}/{alignment}/{reverse=}/{extra=}",
                    reads=((mate.seq, mate.qual),),
                    records=(mate.record, *mate.extra),
                )
            )

        return templates

    def pe_templates(
        self,
        processing: Sequence[Processing] = PROCESSING,
    ) -> list[Template]:
        """Every combination of read processing for mate 1 and 2, with alignments,
        orientations, and non-primary records assigned round-robin; merged reads with
        each alignment, and r1-only/r2-only singletons"""
        templates: list[Template] = []
        alignments = itertools.cycle(itertools.product(ALIGNMENTS, ALIGNMENTS[::-1]))
        orientations = itertools.cycle(ORIENTATIONS)
        extras = itertools.cycle([(False, False), (True, False), (False, True)])
        for processing_1, processing_2 in itertools.product(processing, processing):
            alignment_1, alignment_2 = next(alignments)
            reverse_1, reverse_2 = next(orientations)
            extra_1, extra_2 = next(extras)

            mate_1 = self.mate(
                processing=processing_1,
                alignment=alignment_1,
                reverse=reverse_1,
                extra=extra_1,
            )
            mate_2 = self.mate(
                processing=processing_2,
                alignment=alignment_2,
                reverse=reverse_2,
                extra=extra_2,
            )
            _pair(mate_1, mate_2)

            templates.append(
                Template(
                    description=f"{processing_1}/{alignment_1}/{reverse_1}+"
                    f"{processing_2}/{alignment_2}/{reverse_2}",
                    reads=((mate_1.seq, mate_1.qual), (mate_2.seq, mate_2.qual)),
                    records=(
                        mate_1.record,
                        *mate_1.extra,
                        mate_2.record,
                        *mate_2.extra,
                    ),
                )
            )

        for alignment, reverse in itertools.product(ALIGNMENTS, (False, True)):
            if alignment != "unmapped" or not reverse:
                templates.append(self.merged_template(alignment, reverse=reverse))

        singletons: tuple[tuple[Alignment, bool], ...] = (
            ("unmapped", False),
            ("match", False),
            ("match", True),
        )
        for (alignment, reverse), mate in itertools.product(singletons, (1, 2)):
            singleton = self.mate(
                processing="trim-3p", alignment=alignment, reverse=reverse
            )
            other = (self.random_bases(READ_LENGTH), self.random_qualities(READ_LENGTH))
            reads = [(singleton.seq, singleton.qual), other]
            if mate == 2:
                reads.reverse()

            templates.append(
                Template(
                    description=f"singleton/r{mate}/{alignment}/{reverse=}",
                    reads=tuple(reads),
                    records=(singleton.record,),
                )
            )

        return templates

    def merged_template(self, alignment: Alignment, *, reverse: bool) -> Template:
        length = 2 * READ_LENGTH - 30
        merged = self.mate(
            processing="untouched",
            alignment=alignment,
            reverse=reverse,
            length=length,
        )
        # mate 1 and mate 2 overlap by 30 bp, and both contain 5 bp of adapter sequence
        seq_1 = merged.seq[: READ_LENGTH - 5] + self.random_bases(5)
        seq_2 = reverse_complement(
            merged.seq[-(READ_LENGTH - 5) :]
        ) + self.random_bases(5)

        return Template(
            description=f"merged/{alignment}/{reverse=}",
            reads=(
                (seq_1, self.random_qualities(READ_LENGTH)),
                (seq_2, self.random_qualities(READ_LENGTH)),
            ),
            records=(merged.record,),
        )

    def random_template(self, *, iupac: bool) -> Template:
        """A SE template with random trimming, strand, masking, qualities, and CIGAR;
        trimmed bases are optionally drawn from all IUPAC codes"""
        rng = self._rng
        length = rng.randint(20, 80)
        trim_5p = rng.randint(0, 10)
        trim_3p = rng.randint(0, 10)
        reverse = rng.random() < 0.5
        cigar = self.random_cigar(length)

        mate = self.mate(
            processing=rng.choice(("untouched", "untouched", "masked", "requal")),
            alignment="match",
            reverse=reverse,
            cigar=cigar,
            length=length,
            trim=(trim_5p, trim_3p),
            flank_alphabet=BASES + IUPAC if iupac else BASES,
        )

        return Template(
            description=f"random/{trim_5p}/{trim_3p}/{reverse=}/{cigar}",
            reads=((mate.seq, mate.qual),),
            records=(mate.record,),
        )

    def random_cigar(self, length: int) -> list[tuple[int, int]]:
        """Returns a random, valid CIGAR consuming `length` query bases"""
        rng = self._rng
        clip_5p = rng.choice((0, 0, rng.randint(1, 5)))
        clip_3p = rng.choice((0, 0, rng.randint(1, 5)))
        cigar: list[tuple[int, int]] = []
        if clip_5p:
            cigar.append((rng.choice((S, H)), clip_5p))

        remaining = length - clip_5p - clip_3p
        while remaining > 0:
            # alignments start and end with aligned bases
            size = rng.randint(1, min(remaining, 15))
            if cigar and cigar[-1][0] in (M, EQ, X) and size < remaining:
                op = rng.choice((I, D, N, M, EQ, X))
            else:
                op = rng.choice((M, EQ, X))

            if op in (D, N):
                cigar.append(
                    (op, rng.randint(1, 5) if op == D else rng.randint(10, 200))
                )
            else:
                cigar.append((op, size))
                remaining -= size

        if clip_3p:
            cigar.append((rng.choice((S, H)), clip_3p))

        return cigar

    ####################################################################################
    ## Reads

    def mate(
        self,
        *,
        processing: Processing,
        alignment: Alignment,
        reverse: bool = False,
        extra: bool = False,
        length: int | None = None,
        cigar: list[tuple[int, int]] | None = None,
        trim: tuple[int, int] | None = None,
        flank_alphabet: str = BASES,
    ) -> _Mate:
        """Simulates a read and the alignment of the trimmed/processed read"""
        if processing == "empty":
            seq = self.random_bases(READ_LENGTH)
            qual = self.random_qualities(READ_LENGTH)
            record = self._record(flag=0x4, cigar=None, seq=None, qual=None)

            return _Mate(seq=seq, qual=qual, record=record)

        trim_5p, trim_3p = trim or {
            "trim-5p": (7, 0),
            "trim-3p": (0, 9),
            "trim-both": (4, 6),
        }.get(processing, (0, 0))
        if length is None:
            length = READ_LENGTH - trim_5p - trim_3p

        position = None
        if alignment == "unmapped":
            reverse = False
            processed = self.random_bases(length)
        else:
            if cigar is None:
                cigar = _alignment_cigar(alignment, length)
            span = sum(n for op, n in cigar if op in (M, D, N, EQ, X))
            position = self._rng.randrange(100, REFERENCE_LENGTH - span - 100)
            forward = self._derive_from_reference(position, cigar)
            processed = reverse_complement(forward) if reverse else forward

        processed_qual = self.random_qualities(len(processed))
        flank_5p = self.random_bases(trim_5p, flank_alphabet)
        flank_3p = self.random_bases(trim_3p, flank_alphabet)
        read_seq = flank_5p + processed + flank_3p
        read_qual = (
            self.random_qualities(trim_5p)
            + processed_qual
            + self.random_qualities(trim_3p)
        )

        # sequence/qualities of the record, before hard-clipping
        record_seq = list(reverse_complement(processed) if reverse else processed)
        record_qual = list(processed_qual[::-1] if reverse else processed_qual)

        # the middle base of the processed read; never clipped
        middle = len(processed) // 2
        record_middle = len(processed) - 1 - middle if reverse else middle
        match processing:
            case "masked":
                record_seq[record_middle] = "N"
            case "requal":
                record_qual = [
                    chr(33 + 10 * ((ord(it) - 33) // 10)) for it in record_qual
                ]
                record_qual[record_middle] = (
                    "!" if record_qual[record_middle] != "!" else "#"
                )
            case "lowercase":
                read_seq = read_seq.lower()
            case "non-iupac":
                read_seq = (
                    f"{read_seq[: trim_5p + middle]}.{read_seq[trim_5p + middle + 1 :]}"
                )
                record_seq[record_middle] = "N"
            case _:
                pass

        if cigar is not None:
            clip_5p = cigar[0][1] if cigar[0][0] == H else 0
            clip_3p = cigar[-1][1] if cigar[-1][0] == H else 0
            record_seq = record_seq[clip_5p : len(record_seq) - clip_3p]
            record_qual = record_qual[clip_5p : len(record_qual) - clip_3p]

        record = self._record(
            flag=(0x4 if position is None else 0) | (0x10 if reverse else 0),
            position=position,
            cigar=cigar,
            seq="".join(record_seq),
            qual="".join(record_qual),
        )

        extra_records: tuple[pysam.AlignedSegment, ...] = ()
        if extra and position is not None:
            extra_records = self._non_primary_records(record)

        return _Mate(seq=read_seq, qual=read_qual, record=record, extra=extra_records)

    def _derive_from_reference(
        self, position: int, cigar: list[tuple[int, int]]
    ) -> str:
        """Returns the query sequence (in the orientation of the reference), including
        soft and hard-clipped bases, for an alignment at `position`"""
        query: list[str] = []
        for op, count in cigar:
            match op:
                case _ if op in (M, EQ, X):
                    for ref_base in self.reference[position : position + count]:
                        if op == X or (op == M and self._rng.random() < 0.05):
                            query.append(self._rng.choice(BASES.replace(ref_base, "")))
                        else:
                            query.append(ref_base)
                    position += count
                case _ if op in (D, N):
                    position += count
                case _ if op in (I, S, H):
                    query.extend(self.random_bases(count))
                case _:
                    raise ValueError(op)

        return "".join(query)

    def _record(
        self,
        *,
        flag: int,
        position: int | None = None,
        cigar: list[tuple[int, int]] | None,
        seq: str | None,
        qual: str | None,
    ) -> pysam.AlignedSegment:
        record = pysam.AlignedSegment(self.header)
        record.query_name = "*"
        record.flag = flag
        if position is not None:
            record.reference_id = 0
            record.reference_start = position
            record.mapping_quality = 60

        record.cigartuples = cigar
        record.query_sequence = seq
        if qual is not None:
            record.query_qualities = array.array("B", (ord(it) - 33 for it in qual))

        if position is not None and cigar is not None and seq is not None:
            md, nm = _md_and_nm(self.reference, position, cigar, seq)
            record.set_tag("NM", nm, "i")
            record.set_tag("MD", md, "Z")

        return record

    def _non_primary_records(
        self,
        record: pysam.AlignedSegment,
    ) -> tuple[pysam.AlignedSegment, ...]:
        """Returns a (hard-clipped) supplementary and a secondary record"""
        seq = record.query_sequence
        qual = record.query_qualities
        if seq is None or qual is None:
            raise ValueError("non-primary records require primary SEQ/QUAL")

        supplementary = self._record(
            flag=0x800 | (record.flag & 0x10),
            position=self._rng.randrange(100, REFERENCE_LENGTH - 100),
            cigar=None,
            seq=None,
            qual=None,
        )
        supplementary.cigartuples = [(M, 20), (H, len(seq) - 20)]
        supplementary.query_sequence = seq[:20]
        supplementary.query_qualities = qual[:20]

        secondary = self._record(
            flag=0x100 | (record.flag & 0x10),
            position=self._rng.randrange(100, REFERENCE_LENGTH - 100),
            cigar=[(M, len(seq))],
            seq=None,
            qual=None,
        )

        return supplementary, secondary


def _alignment_cigar(alignment: Alignment, length: int) -> list[tuple[int, int]]:
    match alignment:
        case "unmapped":
            raise ValueError(alignment)
        case "match":
            return [(M, length)]
        case "soft-clipped":
            return [(S, 3), (M, length - 6), (S, 3)]
        case "hard-clipped-5p":
            return [(H, 4), (M, length - 4)]
        case "hard-clipped-3p":
            return [(M, length - 5), (H, 5)]
        case "complex":
            size = (length - 3) // 5
            return [
                (EQ, size),
                (X, 1),
                (M, size),
                (I, 2),
                (M, size),
                (D, 3),
                (M, size),
                (N, 40),
                (M, length - 3 - 4 * size),
            ]


def _md_and_nm(
    reference: str,
    position: int,
    cigar: list[tuple[int, int]],
    seq: str,
) -> tuple[str, int]:
    """Calculates the MD and NM tags of an alignment (SAMtags, section 1.5)"""
    md: list[str] = []
    matches = nm = query = 0
    for op, count in cigar:
        if op in (M, EQ, X):
            for offset in range(count):
                ref_base = reference[position + offset]
                if seq[query + offset] == ref_base:
                    matches += 1
                else:
                    md.append(f"{matches}{ref_base}")
                    matches = 0
                    nm += 1
            position += count
            query += count
        elif op in (I, S):
            nm += count if op == I else 0
            query += count
        elif op == D:
            md.append(f"{matches}^{reference[position : position + count]}")
            matches = 0
            nm += count
            position += count
        elif op == N:
            position += count

    return "".join(md) + str(matches), nm


def _pair(mate_1: _Mate, mate_2: _Mate) -> None:
    """Sets the flags and mate information of a pair of reads"""
    records = (mate_1.record, mate_2.record)
    for record, other, segment in ((*records, 0x40), (*records[::-1], 0x80)):
        record.flag |= 0x1 | segment
        if other.is_unmapped:
            record.flag |= 0x8
        elif other.is_reverse:
            record.flag |= 0x20

    record_1, record_2 = records
    if record_1.is_mapped and record_2.is_mapped:
        start = min(record_1.reference_start, record_2.reference_start)
        end = max(record_1.reference_end or 0, record_2.reference_end or 0)
        for record, other in ((record_1, record_2), (record_2, record_1)):
            record.flag |= 0x2
            record.next_reference_id = other.reference_id
            record.next_reference_start = other.reference_start
            sign = 1 if record.reference_start <= other.reference_start else -1
            record.template_length = sign * (end - start)
    elif record_1.is_mapped or record_2.is_mapped:
        # unmapped mates are placed at the position of the mapped mate
        mapped, unmapped = records if record_1.is_mapped else records[::-1]
        unmapped.reference_id = mapped.reference_id
        unmapped.reference_start = mapped.reference_start
        for record in records:
            record.next_reference_id = mapped.reference_id
            record.next_reference_start = mapped.reference_start

    for mate, record in ((mate_1, record_1), (mate_2, record_2)):
        for it in mate.extra:
            it.flag |= record.flag & 0xC1  # paired, first/last segment
            it.next_reference_id = record.next_reference_id
            it.next_reference_start = record.next_reference_start


########################################################################################


@dataclasses.dataclass(frozen=True)
class Environment:
    layout: Layout = "SE"
    names: NameStyle = "plain"
    compression: Compression = "none"
    fmt: AlignmentFormat = "bam"
    missing: Missing = "none"
    read_group: bool = False

    @property
    def paired(self) -> bool:
        return self.layout.startswith("PE")

    @property
    def aligned(self) -> bool:
        return not self.layout.endswith("-unaligned")


def _read_name(
    style: NameStyle,
    index: int,
    mate: int,
    *,
    length: int,
    paired: bool,
) -> tuple[str, str, str]:
    """Returns the name, the mate suffix removed by `archive` (and mappers), and the
    comment of a read. Like `samtools import`, only `/1` and `/2` are removed from SE
    reads, while other suffixes are only removed from (differing) names of mates"""
    comment = _COMMENTS[index % len(_COMMENTS)]
    match style:
        case "plain":
            return f"read{index}", "", comment
        case "slash" | "dot" | "colon":
            separator = {"slash": "/", "dot": ".", "colon": ":"}[style]
            suffix = f"{separator}{mate if paired else 1 + index % 2}"
            if paired or style == "slash":
                return f"read{index}", suffix, comment

            return f"read{index}{suffix}", "", comment
        case "illumina":
            name = f"A00123:8:H5KJ7DSXX:1:1101:{1000 + index}:{2000 + 7 * index}"
            return name, "", f" {mate}:N:0:ACGTACGT+TGCATGCA"
        case "sra":
            return f"SRR390728.{index + 1}", "", f" {index + 1} length={length}"
        case "ont":
            name = f"{index:08x}-1b2c-4d5e-8f90-{index * 7919:012x}"
            meta = f"runid=8e1f7c read={index} ch={index % 512} start_time=2026-01-01"
            return name, "", f" {meta}"


@dataclasses.dataclass(frozen=True)
class Dataset:
    """FASTQ and alignment files written for a set of templates and an environment"""

    environment: Environment
    fastqs: tuple[Path, ...]
    alignment: Path | None
    # (renamed) records written to the alignment file
    records: tuple[pysam.AlignedSegment, ...]
    # names of reads not found in the alignment file
    missing: frozenset[str]
    # reads expected to be written by `dump` to `_1.fq`, `_2.fq`, and `.fq`
    expected: dict[str, list[Read]]

    @property
    def read_group(self) -> str | None:
        return READ_GROUP if self.environment.read_group else None

    @property
    def archive_args(self) -> list[str | Path]:
        args: list[str | Path] = []
        if self.alignment is not None:
            args += ["--alignment", self.alignment]
        for idx, filename in enumerate(self.fastqs, start=1):
            args += [f"--fastq{idx}", filename]
        if self.missing:
            args += ["--missing", "add"]

        return args

    @classmethod
    def build(
        cls,
        root: Path,
        simulator: Simulator,
        templates: Sequence[Template],
        environment: Environment,
    ) -> Dataset:
        env = environment
        nmates = 2 if env.paired else 1
        missing = (
            _missing_indices(env.missing, len(templates)) if env.aligned else set()
        )

        reads: list[list[Read]] = [[] for _ in range(nmates)]
        records: list[pysam.AlignedSegment] = []
        missing_names: set[str] = set()
        for index, template in enumerate(templates):
            if len(template.reads) != nmates:
                raise ValueError(
                    f"template has {len(template.reads)} reads: {template}"
                )

            for mate, (seq, qual) in enumerate(template.reads, start=1):
                name, suffix, comment = _read_name(
                    env.names, index, mate, length=len(seq), paired=env.paired
                )
                reads[mate - 1].append(Read(name, suffix, comment, seq, qual))

            if index in missing:
                missing_names.add(name)
            else:
                for record in template.records:
                    record = copy.deepcopy(record)
                    record.query_name = name
                    if env.read_group:
                        record.set_tag("RG", READ_GROUP, "Z")
                    records.append(record)

        extension = {
            "none": "fq",
            "gzip": "fq.gz",
            "multi-member": "fq.gz",
            "bgzip": "fq.bgz",
        }
        fastqs = tuple(
            write_fastq(
                root / f"input_{mate}.{extension[env.compression]}",
                [(read.header, read.seq, read.qual) for read in mate_reads],
                compression=env.compression,
            )
            for mate, mate_reads in enumerate(reads, start=1)
        )

        alignment = None
        if env.aligned:
            alignment = write_alignments(
                root / f"input.{env.fmt}",
                _input_header(simulator.header, read_group=env.read_group),
                records,
                fmt=env.fmt,
            )

        return cls(
            environment=env,
            fastqs=fastqs,
            alignment=alignment,
            records=tuple(records),
            missing=frozenset(missing_names),
            expected={
                "_1.fq.gz": reads[0] if env.paired else [],
                "_2.fq.gz": reads[1] if env.paired else [],
                ".fq.gz": [] if env.paired else reads[0],
            },
        )


def _missing_indices(missing: Missing, count: int) -> set[int]:
    match missing:
        case "none":
            return set()
        case "start":
            return {0, 1}
        case "middle":
            return {count // 2, count // 2 + 1}
        case "end":
            return {count - 2, count - 1}


def _input_header(
    header: pysam.AlignmentHeader,
    *,
    read_group: bool,
) -> pysam.AlignmentHeader:
    values = header.to_dict()
    values["PG"] = [{"ID": "bwa", "PN": "bwa", "VN": "0.7.17-r1188", "CL": "bwa mem"}]
    if read_group:
        values["RG"] = [{"ID": READ_GROUP, "SM": "sample", "PL": "ILLUMINA"}]

    return pysam.AlignmentHeader.from_dict(values)
