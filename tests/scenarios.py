# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
"""Small end-to-end scenarios: FASTQ reads and the BAM produced from them by a
(simulated) trimming + mapping pipeline. Each scenario includes reads that are
updated in place by `archive` and reads that require archived (unmapped) copies.
All modified reads are mapped, to mirror masked/merged reads in real data."""

import dataclasses
from pathlib import Path

from archive_bam.common import reverse_complement

from .testutils import (
    AlignmentFormat,
    Compression,
    create_header,
    create_record,
    write_alignments,
    write_fastq,
)

__all__ = [
    "QUAL",
    "QUAL_2",
    "SEQ",
    "SEQ_2",
    "Scenario",
    "pe_scenario",
    "se_scenario",
]

SEQ = "CTGCGCGATACTAAGAGCCGCTTCGCCCGCAGCACAGCAGGGAGGTACAT"
QUAL = '>7.+?HD*/E9(0&9%</%@.@(-"FAI(A5>DE#HHA!E+24@.6>H+,'
SEQ_2 = "TTAGGCATCGGACTTAGCCAGTACGATCCAGGTTACAGCTAGCATGCAAC"
QUAL_2 = QUAL[::-1]


@dataclasses.dataclass(frozen=True)
class Scenario:
    alignment: Path
    fastq1: Path
    fastq2: Path | None = None

    @property
    def fastqs(self) -> tuple[Path, ...]:
        return (self.fastq1,) if self.fastq2 is None else (self.fastq1, self.fastq2)

    @property
    def archive_args(self) -> list[str | Path]:
        args: list[str | Path] = [
            "--alignment",
            self.alignment,
            "--fastq1",
            self.fastq1,
        ]
        if self.fastq2 is not None:
            args += ["--fastq2", self.fastq2]

        return args


def se_scenario(
    root: Path,
    *,
    compression: Compression = "none",
    fmt: AlignmentFormat = "bam",
) -> Scenario:
    header = create_header({"chr": 1000})
    fastq = write_fastq(
        root / "reads.fq.gz",
        [
            ("r1 meta data", SEQ, QUAL),  # 5' trimmed and mapped: updated in place
            ("r2", SEQ, QUAL),  # masked and mapped: archived copy
            ("r3", SEQ, QUAL),  # unmodified and unmapped: unchanged
        ],
        compression=compression,
    )

    records = [
        create_record(
            header,
            name="r1",
            ref_name="chr",
            ref_pos=100,
            map_quality=30,
            cigar="35M",
            seq=SEQ[15:],
            qual=QUAL[15:],
        ),
        create_record(
            header,
            name="r2",
            ref_name="chr",
            ref_pos=200,
            map_quality=30,
            cigar="50M",
            seq="N" + SEQ[1:],
            qual=QUAL,
        ),
        create_record(header, name="r3", flag=0x4, seq=SEQ, qual=QUAL),
    ]

    return Scenario(
        alignment=write_alignments(root / f"reads.{fmt}", header, records, fmt=fmt),
        fastq1=fastq,
    )


def pe_scenario(
    root: Path,
    *,
    compression: Compression = "none",
    fmt: AlignmentFormat = "bam",
) -> Scenario:
    header = create_header({"chr": 1000})
    fastq1 = write_fastq(
        root / "reads_1.fq.gz",
        [("p1/1 meta", SEQ, QUAL), ("p2/1", SEQ, QUAL), ("p3/1", SEQ, QUAL)],
        compression=compression,
    )
    fastq2 = write_fastq(
        root / "reads_2.fq.gz",
        [
            ("p1/2 meta", SEQ_2, QUAL_2),
            ("p2/2", SEQ_2, QUAL_2),
            ("p3/2", SEQ_2, QUAL_2),
        ],
        compression=compression,
    )

    records = [
        # p1: both mates 3' trimmed by 5 bp, mate 2 mapped to the reverse strand;
        # both mates are updated in place
        create_record(
            header,
            name="p1",
            flag=0x63,
            ref_name="chr",
            ref_pos=100,
            map_quality=30,
            cigar="45M",
            next_ref_name="chr",
            next_ref_pos=300,
            seq=SEQ[:45],
            qual=QUAL[:45],
        ),
        create_record(
            header,
            name="p1",
            flag=0x93,
            ref_name="chr",
            ref_pos=300,
            map_quality=30,
            cigar="45M",
            next_ref_name="chr",
            next_ref_pos=100,
            seq=reverse_complement(SEQ_2[:45]),
            qual=QUAL_2[:45][::-1],
        ),
        # p2: mate 1 masked; both mates are replaced by archived copies
        create_record(
            header,
            name="p2",
            flag=0x63,
            ref_name="chr",
            ref_pos=100,
            map_quality=30,
            cigar="50M",
            next_ref_name="chr",
            next_ref_pos=300,
            seq="N" + SEQ[1:],
            qual=QUAL,
        ),
        create_record(
            header,
            name="p2",
            flag=0x93,
            ref_name="chr",
            ref_pos=300,
            map_quality=30,
            cigar="50M",
            next_ref_name="chr",
            next_ref_pos=100,
            seq=reverse_complement(SEQ_2),
            qual=QUAL_2[::-1],
        ),
        # p3: merged into a single (mapped) read; both mates are archived copies
        create_record(
            header,
            name="p3",
            ref_name="chr",
            ref_pos=500,
            map_quality=30,
            cigar="60M",
            seq=SEQ + SEQ_2[:10],
            qual=QUAL + QUAL_2[:10],
        ),
    ]

    return Scenario(
        alignment=write_alignments(root / f"reads.{fmt}", header, records, fmt=fmt),
        fastq1=fastq1,
        fastq2=fastq2,
    )
