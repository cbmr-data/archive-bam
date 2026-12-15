# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import copy
import hashlib
import itertools
import random
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import get_args

import pysam
import pytest

from archive_bam.archive import ArchivalError
from archive_bam.bam import array_to_phred33
from archive_bam.fastq import FASTQError
from archive_bam.fileutils import open_ro

from .pipeline import (
    LAYOUTS,
    LOSSY_PROCESSING,
    MISSING,
    MODIFIED_SUFFIX,
    NAME_STYLES,
    Dataset,
    Environment,
    Layout,
    Processing,
    Simulator,
    Template,
    normalize,
    pairwise,
)
from .testutils import (
    AlignmentFormat,
    Compression,
    get_aligned_bases,
    read_alignments,
    run_main,
    to_dict,
    write_fastq,
)

# CIGAR operations
S, H = 4, 5

COMPRESSIONS: tuple[Compression, ...] = get_args(Compression.__value__)
FORMATS: tuple[AlignmentFormat, ...] = ("bam", "sam")  # excluding cram
READ_GROUPS = (False, True)
DIMENSIONS = (LAYOUTS, NAME_STYLES, COMPRESSIONS, FORMATS, MISSING, READ_GROUPS)


def _environment(indices: Iterable[int]) -> Environment:
    layout, names, compression, fmt, missing, read_group = indices
    return Environment(
        layout=LAYOUTS[layout],
        names=NAME_STYLES[names],
        compression=COMPRESSIONS[compression],
        fmt=FORMATS[fmt],
        missing=MISSING[missing],
        read_group=READ_GROUPS[read_group],
    )


def _param(env: Environment) -> object:
    return pytest.param(
        env,
        id=f"{env.layout}-{env.names}-{env.compression}-{env.fmt}-missing:{env.missing}"
        f"{'-RG' if env.read_group else ''}",
    )


PAIRWISE = [_param(_environment(it)) for it in pairwise([len(it) for it in DIMENSIONS])]
FULL_PRODUCT = [
    _param(_environment(it))
    for it in itertools.product(*(range(len(dim)) for dim in DIMENSIONS))
]


@pytest.fixture(scope="module")
def simulator() -> Simulator:
    return Simulator(seed=20261129)


@pytest.fixture(scope="module")
def se_templates(simulator: Simulator) -> list[Template]:
    return simulator.se_templates()


@pytest.fixture(scope="module")
def pe_templates(simulator: Simulator) -> list[Template]:
    return simulator.pe_templates()


def _read_text(path: Path) -> str:
    with open_ro(path) as handle:
        return handle.read()


def _archive(root: Path, dataset: Dataset, *args: str) -> Path:
    archive = root / "archive.bam"
    run_main(
        "archive",
        *dataset.archive_args,
        "--output",
        archive,
        "--log-level",
        "WARNING",
        *args,
    )

    return archive


def _dump(root: Path, archive: Path) -> Path:
    prefix = root / "dump"
    run_main(
        "dump",
        "--alignment",
        archive,
        "--output-prefix",
        prefix,
        "--log-level",
        "WARNING",
    )

    return prefix


def check_round_trip(root: Path, dataset: Dataset) -> None:
    archive = _archive(root, dataset)
    prefix = _dump(root, archive)

    for suffix, reads in dataset.expected.items():
        expected = "".join(read.to_fastq() for read in reads)
        assert _read_text(prefix.with_name(f"{prefix.name}{suffix}")) == expected, (
            suffix
        )

    _, records = read_alignments(archive)
    check_summary(dataset, records)
    check_forward_reads(dataset, records)
    if dataset.alignment is not None:
        check_alignments(dataset, records)


def _flags(record: pysam.AlignedSegment) -> int:
    value = record.get_tag("Af") if record.has_tag("Af") else 0
    assert isinstance(value, int)
    return value


def _is_summary(record: pysam.AlignedSegment) -> bool:
    return bool(_flags(record) & 0b10000)


def _hash(text: str) -> int:
    digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def check_summary(dataset: Dataset, archived: list[pysam.AlignedSegment]) -> None:
    """Checks that the last record is the only summary record, and that it records the
    number of reads and the sum of their hashes for each output file of `dump`"""
    summaries = [it for it in archived if _is_summary(it)]
    assert summaries == archived[-1:]
    (summary,) = summaries

    assert summary.flag == 0x4
    assert summary.query_sequence is None
    assert summary.query_qualities is None
    assert _flags(summary) == 0b10001  # Summary and Skip

    suffixes = ("_1.fq.gz", "_2.fq.gz", ".fq.gz")
    counts = [len(dataset.expected[suffix]) for suffix in suffixes]
    hashes = [
        sum(_hash(read.to_fastq()) for read in dataset.expected[suffix]) % 2**64
        for suffix in suffixes
    ]
    assert summary.get_tag("Ac") == ",".join(map(str, counts))
    assert summary.get_tag("Ah") == ",".join(f"{it:016x}" for it in hashes)


def check_forward_reads(
    dataset: Dataset,
    archived: Iterable[pysam.AlignedSegment],
) -> None:
    """Checks that the primary records that are not skipped by `dump` contain the
    reads in their original orientation, as used by e.g. `samtools fastq`,
    which (unlike `dump`) relies on htslib to reverse complement records"""
    expected: dict[tuple[str, str], tuple[str, str]] = {}
    for suffix, reads in dataset.expected.items():
        for read in reads:
            expected[(suffix, read.name)] = (read.seq, read.qual)

    observed: dict[tuple[str, str], tuple[str, str]] = {}
    for record in archived:
        if record.flag & 0x900 == 0 and not _flags(record) & 0b1:  # not skipped
            suffix = ".fq.gz"
            if record.is_read1:
                suffix = "_1.fq.gz"
            elif record.is_read2:
                suffix = "_2.fq.gz"

            key = (suffix, str(record.query_name))
            qualities = record.get_forward_qualities()
            assert key not in observed, key
            observed[key] = (
                record.get_forward_sequence() or "",
                "" if qualities is None else array_to_phred33(qualities) or "",
            )

    assert observed == expected


def _strip_clipping(cigar: list[tuple[int, int]] | None) -> list[tuple[int, int]]:
    cigar = list(cigar or ())
    while cigar and cigar[0][0] in (S, H):
        cigar.pop(0)
    while cigar and cigar[-1][0] in (S, H):
        cigar.pop()

    return cigar


def _compare_updated_record(
    before: pysam.AlignedSegment,
    after: pysam.AlignedSegment,
) -> None:
    """Checks that a record updated in place has the same alignment"""
    assert after.query_name == before.query_name
    assert after.flag == before.flag
    assert after.reference_id == before.reference_id
    assert after.reference_start == before.reference_start
    assert after.mapping_quality == before.mapping_quality
    assert after.next_reference_id == before.next_reference_id
    assert after.next_reference_start == before.next_reference_start
    assert after.template_length == before.template_length
    assert _strip_clipping(after.cigartuples) == _strip_clipping(before.cigartuples)
    assert get_aligned_bases(after) == get_aligned_bases(before)

    tags = dict(after.get_tags())
    assert {k: v for k, v in tags.items() if k not in ("An", "Am")} == dict(
        before.get_tags()
    )

    if after.flag & 0x900 == 0 and after.cigartuples is not None:
        # primary records contain the complete read
        assert all(op != H for op, _ in after.cigartuples)
        assert after.infer_query_length() == after.query_length


def check_alignments(
    dataset: Dataset,
    archived: Iterable[pysam.AlignedSegment],
) -> None:
    """Checks that every input record has a corresponding output record with the same
    alignment, that archived copies are assigned to the read group, and that the only
    other records are those of reads missing from the alignment file"""
    inputs: defaultdict[str, list[pysam.AlignedSegment]] = defaultdict(list)
    for record in dataset.records:
        inputs[str(record.query_name)].append(record)

    outputs: defaultdict[str, list[pysam.AlignedSegment]] = defaultdict(list)
    for record in archived:
        if _is_summary(record):
            continue
        elif _flags(record) & 0b10:  # archived copy
            assert not str(record.query_name).endswith(MODIFIED_SUFFIX)
            assert record.is_unmapped
            if dataset.read_group is not None:
                assert record.has_tag("RG")
                assert record.get_tag("RG") == dataset.read_group
        else:
            outputs[str(record.query_name).removesuffix(MODIFIED_SUFFIX)].append(record)

    assert set(outputs) - set(inputs) == dataset.missing

    def _key(record: pysam.AlignedSegment) -> tuple[int, int, int]:
        return (record.flag, record.reference_id, record.reference_start)

    for name, records in inputs.items():
        before = sorted(records, key=_key)
        after = sorted(outputs[name], key=_key)
        assert len(before) == len(after), name

        renamed = [str(it.query_name).endswith(MODIFIED_SUFFIX) for it in after]
        assert all(renamed) or not any(renamed), name

        for record_before, record_after in zip(before, after, strict=True):
            if str(record_after.query_name).endswith(MODIFIED_SUFFIX):
                expected = copy.deepcopy(record_before)
                expected.query_name = f"{name}{MODIFIED_SUFFIX}"
                if expected.flag & 0x900 == 0:
                    expected.set_tag("Af", 1, "i")  # Skip
                assert to_dict(record_after) == to_dict(expected)
            else:
                _compare_updated_record(record_before, record_after)


########################################################################################
## Scenario matrix


def _templates(
    env: Environment,
    se_templates: list[Template],
    pe_templates: list[Template],
) -> list[Template]:
    return pe_templates if env.paired else se_templates


@pytest.mark.parametrize("env", PAIRWISE)
def test_round_trip__pairwise(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset = Dataset.build(tmp_path, simulator, templates, env)

    check_round_trip(tmp_path, dataset)


@pytest.mark.slow
@pytest.mark.parametrize("env", FULL_PRODUCT)
def test_round_trip__full_product(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset = Dataset.build(tmp_path, simulator, templates, env)

    check_round_trip(tmp_path, dataset)


LAYOUT_ENVIRONMENTS = [pytest.param(Environment(layout=it), id=it) for it in LAYOUTS]
ALIGNED_ENVIRONMENTS = [
    pytest.param(Environment(layout=layout, missing=missing), id=f"{layout}-{missing}")
    for layout in LAYOUTS[:2]
    for missing in MISSING[1:]
]


@pytest.mark.parametrize("env", LAYOUT_ENVIRONMENTS)
def test_round_trip__lossless_reads_are_restored_byte_for_byte(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset = Dataset.build(tmp_path, simulator, templates, env)
    prefix = _dump(tmp_path, _archive(tmp_path, dataset))

    if env.paired:
        for mate, fastq in enumerate(dataset.fastqs, start=1):
            assert _read_text(tmp_path / f"dump_{mate}.fq.gz") == fastq.read_text()
    else:
        assert _read_text(prefix.with_suffix(".fq.gz")) == dataset.fastqs[0].read_text()


@pytest.mark.parametrize("processing", LOSSY_PROCESSING)
@pytest.mark.parametrize("env", LAYOUT_ENVIRONMENTS)
def test_round_trip__reads_not_restored_by_dump_are_an_error(
    tmp_path: Path,
    simulator: Simulator,
    env: Environment,
    processing: Processing,
) -> None:
    # lowercase and non-IUPAC bases cannot be stored in SAM/BAM/CRAM files
    if env.paired:
        templates = simulator.pe_templates(processing=(processing,))
    else:
        templates = simulator.se_templates(processing=(processing,))
    dataset = Dataset.build(tmp_path, simulator, templates, env)

    with pytest.raises(
        ArchivalError,
        match=r"archive cannot reproduce the reads in|sequence not restored",
    ):
        _archive(tmp_path, dataset)


@pytest.mark.parametrize("processing", LOSSY_PROCESSING)
@pytest.mark.parametrize("layout", ["SE", "SE-unaligned", "PE-unaligned"])
def test_round_trip__reads_not_restored_by_dump_are_detected_by_archive(
    tmp_path: Path,
    simulator: Simulator,
    processing: Processing,
    layout: Layout,
) -> None:
    # an untrimmed read stored as is (unaligned), or as an archived copy (mapped)
    lossy = simulator.mate(processing=processing, alignment="match")
    reads = [(lossy.seq, lossy.qual)]
    if layout == "PE-unaligned":
        lossless = simulator.mate(processing="untouched", alignment="unmapped")
        reads.insert(0, (lossless.seq, lossless.qual))

    assert normalize(lossy.seq) != lossy.seq
    template = Template(processing, reads=tuple(reads), records=(lossy.record,))
    env = Environment(layout=layout)
    dataset = Dataset.build(tmp_path, simulator, [template], env)

    with pytest.raises(
        ArchivalError,
        match=f"archive cannot reproduce the reads in [^ ]*input_{len(reads)}.fq: "
        "found 1 reads with hash [0-9a-f]{16}, but `dump` would write 1 reads with "
        "hash [0-9a-f]{16};",
    ):
        _archive(tmp_path, dataset)


@pytest.mark.parametrize("env", ALIGNED_ENVIRONMENTS)
def test_round_trip__missing_reads_are_an_error_by_default(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset = Dataset.build(tmp_path, simulator, templates, env)
    args = [it for it in dataset.archive_args if it not in ("--missing", "add")]

    with pytest.raises(ArchivalError, match=r"alignment for '[^']+' not found"):
        run_main("archive", *args, "--output", tmp_path / "archive.bam")


########################################################################################
## Randomized round trips


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("iupac", [False, True])
def test_round_trip__random_reads(
    tmp_path: Path,
    seed: int,
    *,
    iupac: bool,
) -> None:
    simulator = Simulator(seed=seed)
    templates = [simulator.random_template(iupac=iupac) for _ in range(100)]
    dataset = Dataset.build(tmp_path, simulator, templates, Environment())

    check_round_trip(tmp_path, dataset)


# Read names end at the first whitespace character
_END_OF_NAME = re.compile("[ \t\v\f\r]")


def _is_graphic(value: str) -> bool:
    """Returns true if the value consists of printable, non-space ASCII characters"""
    return value.isascii() and value.isprintable() and " " not in value


def _normalize_fastq(text: str, *, bases: bool) -> str | None:
    """Returns the expected output of `dump` for a FASTQ file, or None if the file is
    not a valid FASTQ file: lines are terminated by LF or CRLF, and read names (which
    end at the first whitespace character), sequences, and qualities must consist of
    printable, non-space ASCII characters, while the rest of the header is arbitrary.
    Bases are normalized as in SAM/BAM/CRAM files if `bases` is set"""
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()

    lines = [line.removesuffix("\r") for line in lines]
    if len(lines) % 4:
        return None

    result: list[str] = []
    for header, seq, sep, qual in itertools.batched(lines, 4):
        name = _END_OF_NAME.split(header[1:], maxsplit=1)[0]
        if (
            header[:1] != "@"
            or not name
            or not _is_graphic(name)
            or sep[:1] != "+"
            or len(seq) != len(qual)
            or not _is_graphic(seq)
            or not _is_graphic(qual)
        ):
            return None

        seq = normalize(seq) if bases else seq
        result.append(f"{header}\n{seq}\n+\n{qual}\n")

    return "".join(result)


# Printable characters, whitespace, and control and non-ASCII characters
CORRUPTED_BYTES = [*range(33, 127), *b"\n \t\r\v\f", 0x00, 0x7F, 0x80, 0xE9, 0xFF]


@pytest.mark.parametrize("seed", range(100))
def test_round_trip__corrupted_fastq_is_rejected_or_restored(
    tmp_path: Path,
    se_templates: list[Template],
    seed: int,
) -> None:
    rng = random.Random(seed)
    reads = [
        (f"read{idx} meta", *it.reads[0]) for idx, it in enumerate(se_templates[:20])
    ]
    data = bytearray(write_fastq(tmp_path / "reads.fq", reads).read_bytes())

    for _ in range(rng.randint(1, 3)):
        data[rng.randrange(len(data))] = rng.choice(CORRUPTED_BYTES)
    fastq = tmp_path / "corrupted.fq"
    fastq.write_bytes(data)
    text = data.decode("ascii", "surrogateescape")
    expected = _normalize_fastq(text, bases=False)
    # reads that cannot be stored in BAM files must be rejected
    lossy = expected is not None and _normalize_fastq(text, bases=True) != expected

    archive = tmp_path / "archive.bam"
    try:
        run_main("archive", "--fastq1", fastq, "--output", archive)
    except FASTQError:
        return  # failing loudly is always acceptable
    except ArchivalError:
        if lossy:
            return
        raise

    assert expected is not None, "invalid FASTQ file was accepted"
    assert not lossy, "reads that cannot be restored by `dump` were accepted"
    prefix = _dump(tmp_path, archive)
    assert _read_text(prefix.with_suffix(".fq.gz")) == expected
