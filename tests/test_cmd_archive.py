# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import importlib.metadata
import os
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import pysam
import pytest

from archive_bam.archive import ArchivalError
from archive_bam.fastq import MATE_SEPARATORS, FASTQError

from .scenarios import QUAL, SEQ, Scenario, pe_scenario, se_scenario
from .testutils import (
    AlignmentFormat,
    Compression,
    create_header,
    create_record,
    parse_command_line,
    read_alignments,
    read_archive,
    read_archived_bam,
    requires_bash,
    run_cli,
    run_main,
    run_subprocess,
    write_bam,
    write_fastq,
)

ScenarioFactory = Callable[..., Scenario]

requires_samtools = pytest.mark.skipif(
    shutil.which("samtools") is None, reason="requires samtools"
)

SCENARIOS = [
    pytest.param(
        se_scenario,
        ["r1", "r2:::modified", "r2", "r3"],
        id="SE",
    ),
    pytest.param(
        pe_scenario,
        [
            *("p1", "p1"),
            *("p2:::modified", "p2:::modified", "p2", "p2"),
            *("p3:::modified", "p3", "p3"),
        ],
        id="PE",
    ),
]


FACTORIES = [
    pytest.param(se_scenario, id="SE"),
    pytest.param(pe_scenario, id="PE"),
]


def _names(records: list[dict[str, object]]) -> list[object]:
    return [record["name"] for record in records]


def _pg_lines(header: str) -> list[dict[str, str]]:
    return [
        dict(field.split(":", 1) for field in line.split("\t")[1:])
        for line in header.splitlines()
        if line.startswith("@PG\t")
    ]


def _add_unaligned_read(scenario: Scenario) -> None:
    """Appends a read (pair) to the FASTQ file(s) that is not found in the BAM, so
    that `--missing abort` fails after all alignments have been written"""
    for mate, filename in enumerate(scenario.fastqs, start=1):
        suffix = "" if scenario.fastq2 is None else f"/{mate}"
        with filename.open("a") as handle:
            handle.write(f"@unaligned{suffix}\n{SEQ}\n+\n{QUAL}\n")


########################################################################################
## Archiving with alignments


@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__writes_to_stdout(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
) -> None:
    setup = scenario(tmp_path)
    proc = run_subprocess("archive", *setup.archive_args)
    assert proc.returncode == 0, proc.stderr.decode()

    output = tmp_path / "output.bam"
    output.write_bytes(proc.stdout)
    _, records = read_archived_bam(output)

    assert _names(records) == expected


@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__writes_to_output_file(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
) -> None:
    setup = scenario(tmp_path)
    output = tmp_path / "output.bam"
    run_main("archive", *setup.archive_args, "--output", output)

    _, records = read_archived_bam(output)
    assert _names(records) == expected
    # no temporary files are left behind
    assert [it.name for it in tmp_path.glob("output.bam*")] == ["output.bam"]


def test_archive__refuses_to_overwrite_output_file(tmp_path: Path) -> None:
    setup = se_scenario(tmp_path)
    output = tmp_path / "output.bam"
    output.write_text("precious")

    with pytest.raises(FileExistsError, match="--force"):
        run_main("archive", *setup.archive_args, "--output", output)

    assert output.read_text() == "precious"
    assert [it.name for it in tmp_path.glob("output.bam*")] == ["output.bam"]


def test_archive__force_overwrites_output_file(tmp_path: Path) -> None:
    setup = se_scenario(tmp_path)
    output = tmp_path / "output.bam"
    output.write_text("precious")

    run_main("archive", *setup.archive_args, "--output", output, "--force")

    _, records = read_archived_bam(output)
    assert _names(records) == ["r1", "r2:::modified", "r2", "r3"]


@pytest.mark.parametrize("compression", ["none", "gzip", "multi-member", "bgzip"])
@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__compressed_fastq(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
    compression: Compression,
) -> None:
    setup = scenario(tmp_path, compression=compression)
    output = tmp_path / "output.bam"
    run_main("archive", *setup.archive_args, "--output", output)

    _, records = read_archived_bam(output)
    assert _names(records) == expected


@pytest.mark.parametrize("fmt", ["bam", "sam"])
@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__alignment_formats(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
    fmt: AlignmentFormat,
) -> None:
    setup = scenario(tmp_path, fmt=fmt)
    output = tmp_path / "output.bam"
    run_main("archive", *setup.archive_args, "--output", output)

    _, records = read_archived_bam(output)
    assert _names(records) == expected


@pytest.mark.parametrize("scenario", FACTORIES)
def test_archive__missing_abort_is_the_default(
    tmp_path: Path, scenario: ScenarioFactory
) -> None:
    setup = scenario(tmp_path)
    _add_unaligned_read(setup)
    output = tmp_path / "output.bam"

    with pytest.raises(ArchivalError, match="alignment for 'unaligned' not found"):
        run_main("archive", *setup.archive_args, "--output", output)


@pytest.mark.parametrize("scenario", FACTORIES)
def test_archive__missing_abort(tmp_path: Path, scenario: ScenarioFactory) -> None:
    setup = scenario(tmp_path)
    _add_unaligned_read(setup)
    output = tmp_path / "output.bam"

    with pytest.raises(ArchivalError, match="alignment for 'unaligned' not found"):
        run_main(
            "archive", *setup.archive_args, "--output", output, "--missing", "abort"
        )


@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__missing_add(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
) -> None:
    setup = scenario(tmp_path)
    _add_unaligned_read(setup)
    output = tmp_path / "output.bam"
    run_main("archive", *setup.archive_args, "--output", output, "--missing", "add")

    _, records = read_archived_bam(output)
    mates = 1 if setup.fastq2 is None else 2
    assert _names(records) == [*expected, *(["unaligned"] * mates)]


@pytest.mark.slow
@pytest.mark.parametrize("scenario", FACTORIES)
def test_archive__exit_codes(tmp_path: Path, scenario: ScenarioFactory) -> None:
    setup = scenario(tmp_path)
    output = tmp_path / "output.bam"

    proc = run_subprocess("archive", *setup.archive_args, "--output", output)
    assert proc.returncode == 0, proc.stderr.decode()

    # existing output file
    proc = run_subprocess("archive", *setup.archive_args, "--output", output)
    assert proc.returncode == 1

    # missing alignment
    _add_unaligned_read(setup)
    proc = run_subprocess("archive", *setup.archive_args, "--output", "-")
    assert proc.returncode == 1

    # invalid arguments
    proc = run_subprocess("archive", *setup.archive_args, "--missing", "ignore")
    assert proc.returncode == 2


@requires_samtools
@pytest.mark.parametrize(("scenario", "expected"), SCENARIOS)
def test_archive__output_passes_samtools_quickcheck(
    tmp_path: Path,
    scenario: ScenarioFactory,
    expected: list[str],
) -> None:
    setup = scenario(tmp_path)
    output = tmp_path / "output.bam"
    run_main("archive", *setup.archive_args, "--output", output)

    subprocess.run(["samtools", "quickcheck", "-vvv", output], check=True)
    proc = subprocess.run(
        ["samtools", "view", output], check=True, capture_output=True, text=True
    )
    *names, summary = [line.split("\t")[0] for line in proc.stdout.splitlines()]
    assert names == expected
    assert summary.startswith("archive-bam:summary:")


########################################################################################
## Archiving without alignments


@pytest.mark.parametrize("paired", [False, True])
def test_archive__unaligned_reads_to_stdout(tmp_path: Path, *, paired: bool) -> None:
    setup = pe_scenario(tmp_path)
    args = ["--fastq1", setup.fastq1]
    if paired:
        args += ["--fastq2", str(setup.fastq2)]

    proc = run_subprocess("archive", *args)
    assert proc.returncode == 0, proc.stderr.decode()

    output = tmp_path / "output.bam"
    output.write_bytes(proc.stdout)
    _, records = read_archived_bam(output)

    if paired:
        assert _names(records) == ["p1", "p1", "p2", "p2", "p3", "p3"]
        assert [record["flag"] for record in records] == ["77", "141"] * 3
    else:
        assert _names(records) == ["p1", "p2", "p3"]


@pytest.mark.parametrize("paired", [False, True])
def test_archive__unaligned_reads_to_output_file(
    tmp_path: Path,
    *,
    paired: bool,
) -> None:
    setup = pe_scenario(tmp_path)
    args = ["--fastq1", setup.fastq1]
    if paired:
        args += ["--fastq2", str(setup.fastq2)]

    output = tmp_path / "output.bam"
    run_main("archive", *args, "--output", output)

    _, records = read_archived_bam(output)
    if paired:
        assert _names(records) == ["p1", "p1", "p2", "p2", "p3", "p3"]
        assert [record["flag"] for record in records] == ["77", "141"] * 3
        assert [record["tags"] for record in records] == [
            ["Am:Z:meta", "An:Z:/1"],
            ["Am:Z:meta", "An:Z:/2"],
            *([["An:Z:/1"], ["An:Z:/2"]] * 2),
        ]
    else:
        assert _names(records) == ["p1", "p2", "p3"]
        assert [record["tags"] for record in records] == [
            ["Am:Z:meta", "An:Z:/1"],
            ["An:Z:/1"],
            ["An:Z:/1"],
        ]


def test_archive__unaligned_reads_refuses_to_overwrite_output_file(
    tmp_path: Path,
) -> None:
    setup = se_scenario(tmp_path)
    output = tmp_path / "output.bam"
    output.write_text("precious")

    with pytest.raises(FileExistsError, match="--force"):
        run_main("archive", "--fastq1", setup.fastq1, "--output", output)

    assert output.read_text() == "precious"


########################################################################################
## Threads


@pytest.mark.parametrize("threads", ["2", "4"])
@pytest.mark.parametrize("aligned", [False, True])
def test_archive__threads_do_not_change_output(
    tmp_path: Path,
    threads: str,
    *,
    aligned: bool,
) -> None:
    # enough records to span multiple BGZF blocks, which are compressed in parallel
    names = [f"read{idx}" for idx in range(5000)]
    args: list[str | Path] = [
        "--fastq1",
        write_fastq(tmp_path / "reads.fq", [(name, SEQ, QUAL) for name in names]),
    ]
    if aligned:
        args += ["--alignment", _write_unmapped_bam(tmp_path, names)]

    expected = tmp_path / "expected.bam"
    run_main("archive", *args, "--threads", "1", "--output", expected)
    observed = tmp_path / "observed.bam"
    run_main("archive", *args, "--threads", threads, "--output", observed)

    _, expected_records = read_archived_bam(expected)
    _, observed_records = read_archived_bam(observed)
    assert len(observed_records) == len(names)
    assert observed_records == expected_records


@pytest.mark.parametrize("value", ["0", "-1", "two", ""])
def test_archive__rejects_invalid_number_of_threads(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    value: str,
) -> None:
    setup = se_scenario(tmp_path)
    output = tmp_path / "output.bam"
    exit_code = run_cli(
        "archive", *setup.archive_args, "--threads", value, "--output", output
    )

    assert exit_code == 2
    assert f"invalid number of threads: {value!r}" in capsys.readouterr().err
    assert not output.exists()


########################################################################################
## Read names, mate suffixes, and meta-data


def _write_unmapped_bam(root: Path, names: list[str]) -> Path:
    header = create_header({"chr": 1000})
    records = [
        create_record(header, name=name, flag=0x4, seq=SEQ, qual=QUAL) for name in names
    ]

    return write_bam(root / "reads.bam", header, records)


def test_archive__read_names_end_at_any_whitespace(tmp_path: Path) -> None:
    # mappers such as bwa and `samtools import` end read names at any whitespace
    bam = _write_unmapped_bam(tmp_path, ["r1", "r2", "r3", "r4", "r5"])
    fastq = tmp_path / "reads.fq"
    fastq.write_bytes(
        b"".join(
            b"@%s\n%s\n+\n%s\n" % (header, SEQ.encode(), QUAL.encode())
            for header in (
                b"r1 meta data",
                b"r2\tBC:Z:ACGT\tRX:Z:TTGA",
                b"r3 ",
                b"r4\t",
                b"r5 baf\xe9",
            )
        )
    )

    output = tmp_path / "archive.bam"
    run_main("archive", "--alignment", bam, "--fastq1", fastq, "--output", output)

    _, records = read_archive(output)
    assert [(it.query_name, it.get_tag("Am")) for it in records] == [
        ("r1", "meta data"),
        ("r2", array.array("B", b"\tBC:Z:ACGT\tRX:Z:TTGA")),
        ("r3", ""),
        ("r4", array.array("B", b"\t")),
        ("r5", array.array("B", b" baf\xe9")),
    ]


@pytest.mark.parametrize("separator", [".", ":"])
def test_archive__mate_suffix__se(tmp_path: Path, separator: str) -> None:
    bam = _write_unmapped_bam(tmp_path, ["r1", "r2"])
    fastq = write_fastq(
        tmp_path / "reads.fq",
        [(f"r1{separator}1", SEQ, QUAL), (f"r2{separator}2", SEQ, QUAL)],
    )
    args = ("archive", "--alignment", bam, "--fastq1", fastq, "--output")

    # like `samtools import`, only `/1` and `/2` are removed from SE reads by default
    message = f"alignment for {re.escape(repr(f'r1{separator}1'))} not found"
    with pytest.raises(ArchivalError, match=message):
        run_main(*args, tmp_path / "auto.bam")

    run_main(*args, tmp_path / "explicit.bam", "--mate-suffix", separator)

    _, records = read_archive(tmp_path / "explicit.bam")
    assert [(it.query_name, it.get_tag("An")) for it in records] == [
        ("r1", f"{separator}1"),
        ("r2", f"{separator}2"),
    ]


@pytest.mark.parametrize("separator", MATE_SEPARATORS)
@pytest.mark.parametrize("aligned", [False, True])
def test_archive__mate_suffix__pe(
    tmp_path: Path,
    separator: str,
    *,
    aligned: bool,
) -> None:
    fastqs = [
        write_fastq(
            tmp_path / f"reads_{mate}.fq", [(f"p1{separator}{mate}", SEQ, QUAL)]
        )
        for mate in (1, 2)
    ]
    args: list[str | Path] = ["--fastq1", fastqs[0], "--fastq2", fastqs[1]]
    if aligned:
        header = create_header({"chr": 1000})
        records = [
            create_record(header, name="p1", flag=flag, seq=SEQ, qual=QUAL)
            for flag in (0x4D, 0x8D)
        ]
        args += ["--alignment", write_bam(tmp_path / "reads.bam", header, records)]

    for idx, mate_suffix in enumerate(("auto", separator)):
        output = tmp_path / f"archive_{idx}.bam"
        run_main("archive", *args, "--mate-suffix", mate_suffix, "--output", output)

        _, records = read_archive(output)
        assert [(it.query_name, it.get_tag("An")) for it in records] == [
            ("p1", f"{separator}1"),
            ("p1", f"{separator}2"),
        ]

    message = f"read names 'p1{re.escape(separator)}1' and 'p1{re.escape(separator)}2'"
    with pytest.raises(FASTQError, match=f"{message} do not match"):
        run_main(
            "archive", *args, "--mate-suffix", "none", "--output", tmp_path / "none.bam"
        )


########################################################################################
## Archival marker


def _write_minimal_bam(root: Path, header_text: str) -> tuple[Path, Path]:
    header = pysam.AlignmentHeader.from_text(header_text)
    record = create_record(header, name="r1", flag=0x4, seq=SEQ, qual=QUAL)
    bam = write_bam(root / "input.bam", header, [record])
    fastq = write_fastq(root / "input.fq.gz", [("r1", SEQ, QUAL)])

    return bam, fastq


def test_archive__adds_archival_marker(tmp_path: Path) -> None:
    bam, fastq = _write_minimal_bam(
        tmp_path,
        "@HD\tVN:1.6\n@SQ\tSN:chr\tLN:1000\n@PG\tID:bwa\tPN:bwa\tVN:0.7.17\n",
    )
    output = tmp_path / "output.bam"
    args = ["archive", "--alignment", bam, "--fastq1", fastq, "--output", output]
    run_main(*args)

    header, records = read_archived_bam(output)
    assert header.startswith("@HD\tVN:1.6\n")
    programs = _pg_lines(header)
    assert programs[0] == {"ID": "bwa", "PN": "bwa", "VN": "0.7.17"}
    archive_id = programs[1]["DS"].removeprefix("format=1 id=")
    assert programs[1] == {
        "ID": "archive-bam",
        "PN": "archive-bam",
        "PP": "bwa",
        "VN": importlib.metadata.version("archive-bam"),
        "DS": f"format=1 id={archive_id}",
        "CL": shlex.join(["archive-bam", *map(str, args)]),
    }
    assert str(uuid.UUID(archive_id)) == archive_id
    assert len(programs) == 2
    assert _names(records) == ["r1"]


@requires_bash
@pytest.mark.parametrize(
    "filename",
    ["output.bam", "my output.bam", "it's.bam", "tab\tand\nnewline.bam"],
)
@pytest.mark.parametrize(
    "argv",
    [["archive-bam"], ["python", "-c"]],
    ids=["argv=archive-bam", "argv=python -c"],
)
def test_archive__archival_marker_records_command_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    filename: str,
    argv: list[str],
) -> None:
    # the recorded command line is the one passed to `entrypoint`, not `sys.argv`
    monkeypatch.setattr(sys, "argv", argv)
    setup = se_scenario(tmp_path)
    output = tmp_path / filename
    args = ["archive", *setup.archive_args, "--output", output]
    run_main(*args)

    header, records = read_archived_bam(output)
    (program,) = _pg_lines(header)
    assert parse_command_line(program["CL"]) == [
        os.fsencode(value) for value in ["archive-bam", *args]
    ]
    assert _names(records) == ["r1", "r2:::modified", "r2", "r3"]


def test_archive__archival_marker_has_unique_id(tmp_path: Path) -> None:
    bam, fastq = _write_minimal_bam(
        tmp_path,
        "@HD\tVN:1.6\n"
        "@SQ\tSN:chr\tLN:1000\n"
        # an ID matching the marker, but from another program
        "@PG\tID:archive-bam\tPN:other\n"
        "@PG\tID:samtools\tPN:samtools\tPP:archive-bam\n",
    )
    output = tmp_path / "output.bam"
    run_main("archive", "--alignment", bam, "--fastq1", fastq, "--output", output)

    header, _ = read_archived_bam(output)
    programs = _pg_lines(header)
    assert [(it["ID"], it.get("PP")) for it in programs] == [
        ("archive-bam", None),
        ("samtools", "archive-bam"),
        ("archive-bam.1", "samtools"),
    ]


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("scenario", FACTORIES)
def test_archive__summary_record_has_unique_archive_id(
    tmp_path: Path,
    scenario: ScenarioFactory,
    *,
    aligned: bool,
) -> None:
    setup = scenario(tmp_path)
    args = setup.archive_args if aligned else setup.archive_args[2:]

    archive_ids: list[str] = []
    for filename in ("archive_1.bam", "archive_2.bam"):
        run_main("archive", *args, "--output", tmp_path / filename)
        header, records = read_alignments(tmp_path / filename)

        (program,) = (it for it in header.to_dict()["PG"] if it["ID"] == "archive-bam")
        archive_id = program["DS"].removeprefix("format=1 id=")
        summary = records[-1]
        assert summary.query_name == f"archive-bam:summary:{archive_id}"
        assert summary.get_tag("Au") == archive_id
        archive_ids.append(archive_id)

    assert archive_ids[0] != archive_ids[1]


@pytest.mark.parametrize("scenario", FACTORIES)
def test_archive__rejects_archives(tmp_path: Path, scenario: ScenarioFactory) -> None:
    setup = scenario(tmp_path)
    archive = tmp_path / "archive.bam"
    run_main("archive", *setup.archive_args, "--output", archive)

    fastqs = ["--fastq1", setup.fastq1]
    if setup.fastq2 is not None:
        fastqs += ["--fastq2", setup.fastq2]

    output = tmp_path / "output.bam"
    with pytest.raises(ArchivalError, match="archives cannot be re-archived"):
        run_main("archive", "--alignment", archive, *fastqs, "--output", output)

    assert not output.exists()


@pytest.mark.parametrize(
    "programs",
    [
        pytest.param(["ID:archive-bam\tPN:archive-bam"], id="marker"),
        pytest.param(
            ["ID:archive-bam.1\tPN:archive-bam\tDS:format=2"], id="other-version"
        ),
        pytest.param(
            [
                "ID:archive-bam\tPN:archive-bam\tDS:format=1",
                "ID:archive-bam-6A1B2C3D\tPN:archive-bam\tDS:format=1",
                "ID:samtools\tPN:samtools\tPP:archive-bam",
            ],
            id="merged-archives",
        ),
    ],
)
def test_archive__rejects_archival_markers(
    tmp_path: Path,
    programs: list[str],
) -> None:
    bam, fastq = _write_minimal_bam(
        tmp_path,
        "@HD\tVN:1.6\n@SQ\tSN:chr\tLN:1000\n"
        + "".join(f"@PG\t{program}\n" for program in programs),
    )
    output = tmp_path / "output.bam"

    with pytest.raises(ArchivalError, match="found @PG line with PN:archive-bam"):
        run_main("archive", "--alignment", bam, "--fastq1", fastq, "--output", output)

    assert not output.exists()


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("tag", ["An", "Am", "Af", "Au", "Ac", "Ah"])
def test_archive__rejects_records_with_archival_tags(
    tmp_path: Path,
    tag: str,
    *,
    paired: bool,
) -> None:
    # e.g. reads mapped from FASTQ files created with `samtools fastq -T '*'`
    header = create_header({"chr": 1000})
    flags = (0x4D, 0x8D) if paired else (0x4,)
    records = [
        create_record(header, name=name, flag=flag, seq=SEQ, qual=QUAL)
        for name in ("r1", "r2", "r3")
        for flag in flags
    ]
    records[-1].set_tag(tag, 1 if tag == "Af" else "value")
    bam = write_bam(tmp_path / "input.bam", header, records)

    args: list[str | Path] = ["--alignment", bam]
    for mate in (1, 2) if paired else (1,):
        reads = [(f"{name}/{mate}", SEQ, QUAL) for name in ("r1", "r2", "r3")]
        args += [f"--fastq{mate}", write_fastq(tmp_path / f"reads_{mate}.fq", reads)]

    with pytest.raises(
        ArchivalError,
        match=f"input record 'r3' has tag\\(s\\) reserved for archival: {tag}",
    ):
        run_main("archive", *args, "--output", tmp_path / "output.bam")


def test_archive__unaligned_reads_have_archival_marker(tmp_path: Path) -> None:
    setup = se_scenario(tmp_path)
    proc = run_subprocess("archive", "--fastq1", setup.fastq1)
    assert proc.returncode == 0, proc.stderr.decode()

    output = tmp_path / "output.bam"
    output.write_bytes(proc.stdout)
    header, _ = read_archived_bam(output)

    (program,) = _pg_lines(header)
    assert program["PN"] == "archive-bam"
    assert program["CL"] == shlex.join(
        ["archive-bam", "archive", "--fastq1", str(setup.fastq1)]
    )
    assert "PP" not in program
