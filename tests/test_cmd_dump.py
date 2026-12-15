# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import gzip
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pysam
import pytest
from _pytest.mark.structures import ParameterSet

from archive_bam.archive import ArchivalError, UnarchivalError
from archive_bam.common import reverse_complement
from archive_bam.fileutils import open_ro

from .scenarios import QUAL, QUAL_2, SEQ, SEQ_2, Scenario, pe_scenario, se_scenario
from .testutils import (
    create_header,
    create_record,
    read_alignments,
    run_main,
    run_subprocess,
    write_alignments,
    write_bam,
    write_fastq,
)

ScenarioFunc = Callable[[Path], Scenario]

SCENARIOS = [
    pytest.param(se_scenario, id="SE"),
    pytest.param(pe_scenario, id="PE"),
]


def _read_gzip(filename: Path) -> str:
    with open_ro(filename) as handle:
        return handle.read()


def _read_fastq(path: Path) -> list[tuple[str, str, str, str]]:
    lines = _read_gzip(path).splitlines()

    return list(zip(*[iter(lines)] * 4, strict=True))


def _archive(root: Path, scenario: ScenarioFunc) -> tuple[Scenario, Path]:
    setup = scenario(root)
    output = root / "archive.bam"
    run_main("archive", *setup.archive_args, "--output", output)

    return setup, output


def _dump(alignment: Path, prefix: Path, *args: str) -> None:
    run_main("dump", "--alignment", alignment, "--output-prefix", prefix, *args)


def _outputs(prefix: Path) -> list[str]:
    """Returns the names of all files created using `prefix`, including temp files"""
    return sorted(it.name for it in prefix.parent.glob(f"{prefix.name}*"))


def _process_bam(
    source: Path,
    destination: Path,
    predicate: Callable[[pysam.AlignedSegment], bool],
) -> Path:
    with (
        pysam.AlignmentFile(str(source), check_sq=False) as src,
        pysam.AlignmentFile(str(destination), "wb", template=src) as dst,
    ):
        for record in src:
            if predicate(record):
                dst.write(record)

    return destination


def _is_summary(record: pysam.AlignedSegment) -> bool:
    return str(record.query_name).startswith("archive-bam:summary:")


def _base_name(record: pysam.AlignedSegment) -> str:
    return str(record.query_name).removesuffix(":::modified")


########################################################################################
## Round trip


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__round_trip(tmp_path: Path, scenario: ScenarioFunc) -> None:
    setup, archive = _archive(tmp_path, scenario)
    prefix = tmp_path / "dump"
    _dump(archive, prefix)

    assert _outputs(prefix) == ["dump.fq.gz", "dump_1.fq.gz", "dump_2.fq.gz"]
    if setup.fastq2 is None:
        assert _read_gzip(tmp_path / "dump.fq.gz") == setup.fastq1.read_text()
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == ""
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == ""
    else:
        assert _read_gzip(tmp_path / "dump.fq.gz") == ""
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == setup.fastq1.read_text()
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == setup.fastq2.read_text()


@pytest.mark.skipif(shutil.which("samtools") is None, reason="requires samtools")
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__round_trip_after_samtools_sort(
    tmp_path: Path,
    scenario: ScenarioFunc,
) -> None:
    setup, archive = _archive(tmp_path, scenario)
    coordinate_sorted = tmp_path / "coordinate.bam"
    name_sorted = tmp_path / "name.bam"
    for args in (
        ["samtools", "sort", "-o", coordinate_sorted, archive],
        ["samtools", "sort", "-n", "-o", name_sorted, coordinate_sorted],
    ):
        subprocess.run(args, check=True, capture_output=True)

    prefix = tmp_path / "dump"
    _dump(name_sorted, prefix)

    def _read_sorted(filename: Path) -> list[tuple[str, str, str, str]]:
        return sorted(_read_fastq(filename))

    if setup.fastq2 is None:
        assert _read_sorted(tmp_path / "dump.fq.gz") == _read_sorted(setup.fastq1)
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == ""
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == ""
    else:
        assert _read_gzip(tmp_path / "dump.fq.gz") == ""
        assert _read_sorted(tmp_path / "dump_1.fq.gz") == _read_sorted(setup.fastq1)
        assert _read_sorted(tmp_path / "dump_2.fq.gz") == _read_sorted(setup.fastq2)


@pytest.mark.slow
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__from_stdin(tmp_path: Path, scenario: ScenarioFunc) -> None:
    setup, archive = _archive(tmp_path, scenario)
    prefix = tmp_path / "dump"
    proc = run_subprocess("dump", "--output-prefix", prefix, stdin=archive.read_bytes())
    assert proc.returncode == 0, proc.stderr.decode()

    if setup.fastq2 is None:
        assert _read_gzip(tmp_path / "dump.fq.gz") == setup.fastq1.read_text()
    else:
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == setup.fastq1.read_text()
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == setup.fastq2.read_text()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__sam_input(tmp_path: Path, scenario: ScenarioFunc) -> None:
    setup, archive = _archive(tmp_path, scenario)
    header, records = read_alignments(archive)
    sam = write_alignments(tmp_path / "archive.sam", header, records, fmt="sam")
    assert sam.read_text().startswith("@")

    prefix = tmp_path / "dump"
    _dump(sam, prefix)

    if setup.fastq2 is None:
        assert _read_gzip(tmp_path / "dump.fq.gz") == setup.fastq1.read_text()
    else:
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == setup.fastq1.read_text()
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == setup.fastq2.read_text()


def test_dump__merged_reads_only(tmp_path: Path) -> None:
    header = create_header({"chr": 1000})
    fastq1 = write_fastq(
        tmp_path / "reads_1.fq", [("m1/1", SEQ, QUAL), ("m2/1 meta", SEQ_2, QUAL_2)]
    )
    fastq2 = write_fastq(
        tmp_path / "reads_2.fq", [("m1/2", SEQ_2, QUAL_2), ("m2/2", SEQ, QUAL)]
    )
    alignment = write_bam(
        tmp_path / "reads.bam",
        header,
        [
            create_record(
                header,
                name="m1",
                ref_name="chr",
                ref_pos=100,
                cigar="60M",
                seq=SEQ + reverse_complement(SEQ_2)[40:],
                qual=QUAL + QUAL_2[::-1][40:],
            ),
            create_record(
                header,
                name="m2",
                flag=0x4,
                seq=SEQ_2 + reverse_complement(SEQ)[45:],
                qual=QUAL_2 + QUAL[::-1][45:],
            ),
        ],
    )

    archive = tmp_path / "archive.bam"
    run_main(
        "archive",
        *("--alignment", alignment),
        *("--fastq1", fastq1, "--fastq2", fastq2),
        *("--output", archive),
    )

    prefix = tmp_path / "dump"
    _dump(archive, prefix)

    assert _read_gzip(tmp_path / "dump.fq.gz") == ""
    assert _read_gzip(tmp_path / "dump_1.fq.gz") == fastq1.read_text()
    assert _read_gzip(tmp_path / "dump_2.fq.gz") == fastq2.read_text()


def test_dump__mixed_single_end_and_paired_end_reads(tmp_path: Path) -> None:
    (tmp_path / "se").mkdir()
    (tmp_path / "pe").mkdir()
    se_setup, se_archive = _archive(tmp_path / "se", se_scenario)
    pe_setup, pe_archive = _archive(tmp_path / "pe", pe_scenario)

    header, pe_records = read_alignments(pe_archive)
    _, se_records = read_alignments(se_archive)
    combined = write_bam(tmp_path / "combined.bam", header, [*pe_records, *se_records])

    prefix = tmp_path / "dump"
    _dump(combined, prefix)

    assert pe_setup.fastq2 is not None
    assert _read_gzip(tmp_path / "dump.fq.gz") == se_setup.fastq1.read_text()
    assert _read_gzip(tmp_path / "dump_1.fq.gz") == pe_setup.fastq1.read_text()
    assert _read_gzip(tmp_path / "dump_2.fq.gz") == pe_setup.fastq2.read_text()


########################################################################################
## Archival marker


# Read names and comments (separators and meta-data) of FASTQ headers
HEADERS = [
    (b"r1", b""),
    (b"r2", b" meta data"),
    (b"r3", b"  two spaces"),
    (b"r4", b"\tBC:Z:ACGT\tRX:Z:TTGA"),
    (b"r5", b" "),
    (b"r6", b"\t"),
    (b"r7", b"\vmeta"),
    (b"r8", b"\rmeta"),
    (b"r9", b" caf\xe9 \xff"),
    (b"r10", b" a\x00\x7fb"),
]


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("paired", [False, True])
def test_dump__restores_fastq_headers(
    tmp_path: Path,
    *,
    aligned: bool,
    paired: bool,
) -> None:
    mates = (1, 2) if paired else (0,)
    fastqs: list[Path] = []
    for mate in mates:
        suffix = f"/{mate}".encode() if paired else b""
        fastq = tmp_path / f"reads_{mate}.fq"
        fastq.write_bytes(
            b"".join(
                b"@%s%s%s\n%s\n+\n%s\n"
                % (name, suffix, comment, SEQ.encode(), QUAL.encode())
                for name, comment in HEADERS
            )
        )
        fastqs.append(fastq)

    args: list[str | Path] = ["--fastq1", fastqs[0]]
    if paired:
        args += ["--fastq2", fastqs[1]]
    if aligned:
        header = create_header({"chr": 1000})
        flags = (0x4D, 0x8D) if paired else (0x4,)
        records = [
            create_record(header, name=name.decode(), flag=flag, seq=SEQ, qual=QUAL)
            for name, _ in HEADERS
            for flag in flags
        ]
        args += ["--alignment", write_bam(tmp_path / "reads.bam", header, records)]

    archive = tmp_path / "archive.bam"
    run_main("archive", *args, "--output", archive)
    _dump(archive, tmp_path / "dump")

    for mate, fastq in zip(mates, fastqs, strict=True):
        output = tmp_path / ("dump.fq.gz" if mate == 0 else f"dump_{mate}.fq.gz")
        assert gzip.decompress(output.read_bytes()) == fastq.read_bytes()


def test_dump__crlf_line_endings_are_written_as_lf(tmp_path: Path) -> None:
    fastq = tmp_path / "reads.fq"
    fastq.write_bytes(b"@r1 meta\r\nACGT\r\n+\r\nIIII\r\n@r2\tmeta\r\nA\r\n+\r\nI\r\n")

    archive = tmp_path / "archive.bam"
    run_main("archive", "--fastq1", fastq, "--output", archive)
    _dump(archive, tmp_path / "dump")

    assert gzip.decompress((tmp_path / "dump.fq.gz").read_bytes()) == (
        b"@r1 meta\nACGT\n+\nIIII\n@r2\tmeta\nA\n+\nI\n"
    )


def test_dump__requires_archival_marker(tmp_path: Path) -> None:
    setup = se_scenario(tmp_path)  # not an archive
    prefix = tmp_path / "dump"

    with pytest.raises(UnarchivalError, match=" @PG tag not found in header"):
        _dump(setup.alignment, prefix)

    assert _outputs(prefix) == []


def _set_format_version(source: Path, destination: Path, version: str | None) -> Path:
    """Copies an archive, replacing (or removing) the format version of its marker"""
    with pysam.AlignmentFile(str(source), check_sq=False) as src:
        values = src.header.to_dict()
        for program in values["PG"]:
            if program["PN"] == "archive-bam":
                program.pop("DS")
                if version is not None:
                    program["DS"] = f"format={version}"

        header = pysam.AlignmentHeader.from_dict(values)
        with pysam.AlignmentFile(str(destination), "wb", header=header) as dst:
            for record in src:
                dst.write(record)

    return destination


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__archive_without_format_version_is_version_1(
    tmp_path: Path,
    scenario: ScenarioFunc,
) -> None:
    setup, archive = _archive(tmp_path, scenario)
    archive = _set_format_version(archive, tmp_path / "unversioned.bam", None)
    _dump(archive, tmp_path / "dump")

    if setup.fastq2 is None:
        assert _read_gzip(tmp_path / "dump.fq.gz") == setup.fastq1.read_text()
    else:
        assert _read_gzip(tmp_path / "dump_1.fq.gz") == setup.fastq1.read_text()
        assert _read_gzip(tmp_path / "dump_2.fq.gz") == setup.fastq2.read_text()


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ("2", "unsupported archival format version 2;"),
        ("x", "invalid archival format version"),
    ],
)
def test_dump__rejects_unsupported_format_version(
    tmp_path: Path,
    version: str,
    message: str,
) -> None:
    _, archive = _archive(tmp_path, se_scenario)
    archive = _set_format_version(archive, tmp_path / "v2.bam", version)
    prefix = tmp_path / "dump"

    with pytest.raises(UnarchivalError, match=message):
        _dump(archive, prefix)

    assert _outputs(prefix) == []


########################################################################################
## Existing files


@pytest.mark.parametrize("filename", ["dump.fq.gz", "dump_1.fq.gz", "dump_2.fq.gz"])
def test_dump__refuses_to_overwrite_files(tmp_path: Path, filename: str) -> None:
    _, archive = _archive(tmp_path, pe_scenario)
    prefix = tmp_path / "dump"
    existing = tmp_path / filename
    existing.write_text("precious")

    with pytest.raises(FileExistsError, match="--force"):
        _dump(archive, prefix)

    assert existing.read_text() == "precious"
    assert _outputs(prefix) == [filename]


def test_dump__force_overwrites_files(tmp_path: Path) -> None:
    setup, archive = _archive(tmp_path, pe_scenario)
    prefix = tmp_path / "dump"
    (tmp_path / "dump_1.fq.gz").write_text("precious")

    _dump(archive, prefix, "--force")

    assert _outputs(prefix) == ["dump.fq.gz", "dump_1.fq.gz", "dump_2.fq.gz"]
    assert _read_gzip(tmp_path / "dump_1.fq.gz") == setup.fastq1.read_text()


########################################################################################
## Failures


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__missing_archived_copies_is_an_error(
    tmp_path: Path,
    scenario: ScenarioFunc,
) -> None:
    _, archive = _archive(tmp_path, scenario)
    # equivalent to `samtools view -F 4`, which removes all archived copies
    filtered = _process_bam(
        archive, tmp_path / "filtered.bam", lambda it: not it.is_unmapped
    )

    prefix = tmp_path / "dump"
    with pytest.raises(UnarchivalError, match="archived copies"):
        _dump(filtered, prefix)


# Names of unmodified reads, and of reads replaced by archived copies
UNMODIFIED_READS: list[ParameterSet] = [
    pytest.param(se_scenario, "r1", "dump.fq.gz", id="SE-trimmed"),
    pytest.param(se_scenario, "r3", "dump.fq.gz", id="SE-unmapped"),
    pytest.param(pe_scenario, "p1", "dump_1.fq.gz", id="PE-trimmed"),
]
MODIFIED_READS = [
    pytest.param(se_scenario, "r2", "dump.fq.gz", id="SE-masked"),
    pytest.param(pe_scenario, "p2", "dump_1.fq.gz", id="PE-masked"),
    pytest.param(pe_scenario, "p3", "dump_1.fq.gz", id="PE-merged"),
]


@pytest.mark.parametrize(
    ("scenario", "name", "filename"), [*UNMODIFIED_READS, *MODIFIED_READS]
)
def test_dump__removing_reads_is_an_error(
    tmp_path: Path,
    scenario: ScenarioFunc,
    name: str,
    filename: str,
) -> None:
    _, archive = _archive(tmp_path, scenario)
    # all records of the read, including modified records and archived copies
    filtered = _process_bam(
        archive, tmp_path / "filtered.bam", lambda it: _base_name(it) != name
    )

    prefix = tmp_path / "dump"
    with pytest.raises(
        UnarchivalError,
        match=f"reads written to {re.escape(str(tmp_path / filename))} do not match "
        "the archived FASTQ reads: expected [0-9]+ reads with hash [0-9a-f]{16}, but "
        "wrote [0-9]+ reads with hash [0-9a-f]{16}; the archive appears to have been "
        "filtered",
    ):
        _dump(filtered, prefix)


def test_dump__removing_unmapped_reads_is_an_error(tmp_path: Path) -> None:
    # equivalent to `samtools view -F 4`, where the modified read is itself unmapped
    header = create_header({"chr": 1000})
    fastq = write_fastq(tmp_path / "reads.fq", [("r1", SEQ, QUAL), ("r2", SEQ, QUAL)])
    alignment = write_bam(
        tmp_path / "reads.bam",
        header,
        [
            create_record(
                header,
                name="r1",
                ref_name="chr",
                ref_pos=100,
                cigar="50M",
                seq=SEQ,
                qual=QUAL,
            ),
            create_record(header, name="r2", flag=0x4, seq="N" + SEQ[1:], qual=QUAL),
        ],
    )
    archive = tmp_path / "archive.bam"
    run_main(
        "archive", "--alignment", alignment, "--fastq1", fastq, "--output", archive
    )
    filtered = _process_bam(
        archive, tmp_path / "filtered.bam", lambda it: not it.is_unmapped
    )

    _, records = read_alignments(filtered)
    assert [it.query_name for it in records] == ["r1"]
    with pytest.raises(UnarchivalError, match="no summary record found;"):
        _dump(filtered, tmp_path / "dump")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__missing_summary_record_is_an_error(
    tmp_path: Path,
    scenario: ScenarioFunc,
) -> None:
    _, archive = _archive(tmp_path, scenario)
    filtered = _process_bam(
        archive, tmp_path / "filtered.bam", lambda it: not _is_summary(it)
    )

    with pytest.raises(
        UnarchivalError,
        match="no summary record found; the archive appears to have been filtered",
    ):
        _dump(filtered, tmp_path / "dump")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__incomplete_archive_is_an_error(
    tmp_path: Path,
    scenario: ScenarioFunc,
) -> None:
    setup = scenario(tmp_path)
    # a read missing from the BAM file, found after all records have been written
    for mate, filename in enumerate(setup.fastqs, start=1):
        suffix = "" if setup.fastq2 is None else f"/{mate}"
        with filename.open("a") as handle:
            handle.write(f"@unaligned{suffix}\n{SEQ}\n+\n{QUAL}\n")

    archive = tmp_path / "archive.bam"
    with pytest.raises(ArchivalError, match="alignment for 'unaligned' not found"):
        run_main("archive", *setup.archive_args, "--output", archive)

    with pytest.raises(UnarchivalError, match="no summary record found;"):
        _dump(archive, tmp_path / "dump")


def test_dump__archive_merged_with_itself_is_an_error(tmp_path: Path) -> None:
    _, archive = _archive(tmp_path, pe_scenario)
    header, records = read_alignments(archive)
    merged = write_bam(tmp_path / "merged.bam", header, [*records, *records])

    with pytest.raises(
        UnarchivalError,
        match=r"found multiple summary records for archive '[^']+'; the archive "
        r"may have been merged with itself",
    ):
        _dump(merged, tmp_path / "dump")


def test_dump__summary_record_is_required_for_every_archive_in_header(
    tmp_path: Path,
) -> None:
    (tmp_path / "se").mkdir()
    (tmp_path / "pe").mkdir()
    _, se_archive = _archive(tmp_path / "se", se_scenario)
    _, pe_archive = _archive(tmp_path / "pe", pe_scenario)
    se_header, _ = read_alignments(se_archive)
    pe_header, pe_records = read_alignments(pe_archive)

    # the header of the merged archives, without the records of the SE archive
    values = pe_header.to_dict()
    (marker,) = se_header.to_dict()["PG"]
    archive_id = marker["DS"].removeprefix("format=1 id=")
    values["PG"].append({**marker, "ID": "archive-bam.1"})
    header = pysam.AlignmentHeader.from_dict(values)
    merged = write_bam(tmp_path / "merged.bam", header, pe_records)

    with pytest.raises(
        UnarchivalError,
        match=f"no summary record found for archive '{archive_id}' \\(@PG line "
        "'archive-bam.1'\\); the archive appears to have been filtered",
    ):
        _dump(merged, tmp_path / "dump")


@pytest.mark.parametrize(("scenario", "name", "filename"), UNMODIFIED_READS)
def test_dump__modified_qualities_are_an_error(
    tmp_path: Path,
    scenario: ScenarioFunc,
    name: str,
    filename: str,
) -> None:
    _, archive = _archive(tmp_path, scenario)

    def _bin_qualities(record: pysam.AlignedSegment) -> bool:
        if record.query_name == name and (quals := record.query_qualities):
            # e.g. quality score binning
            record.query_qualities = array.array("B", (q // 10 * 10 for q in quals))

        return True

    modified = _process_bam(archive, tmp_path / "modified.bam", _bin_qualities)
    with pytest.raises(
        UnarchivalError,
        match=f"reads written to {re.escape(str(tmp_path / filename))} do not match",
    ):
        _dump(modified, tmp_path / "dump")


def test_dump__swapped_mates_are_an_error(tmp_path: Path) -> None:
    _, archive = _archive(tmp_path, pe_scenario)

    def _swap_mates(record: pysam.AlignedSegment) -> bool:
        if record.is_paired:
            record.flag ^= 0xC0

        return True

    swapped = _process_bam(archive, tmp_path / "swapped.bam", _swap_mates)
    with pytest.raises(
        UnarchivalError,
        match=f"reads written to {re.escape(str(tmp_path / 'dump_1.fq.gz'))} do not",
    ):
        _dump(swapped, tmp_path / "dump")


@pytest.mark.slow
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_dump__exit_codes(tmp_path: Path, scenario: ScenarioFunc) -> None:
    setup, archive = _archive(tmp_path, scenario)
    prefix = tmp_path / "dump"

    proc = run_subprocess("dump", "--alignment", archive, "--output-prefix", prefix)
    assert proc.returncode == 0, proc.stderr.decode()

    # existing output files
    proc = run_subprocess("dump", "--alignment", archive, "--output-prefix", prefix)
    assert proc.returncode == 1

    # not an archive
    proc = run_subprocess(
        "dump", "--alignment", setup.alignment, "--output-prefix", tmp_path / "other"
    )
    assert proc.returncode == 1

    # invalid arguments
    proc = run_subprocess("dump", "--alignment", archive, "--log-level", "VERBOSE")
    assert proc.returncode == 2
