# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
"""Test the effect of basic samtools operations on archived alignment files"""

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from archive_bam.archive import UnarchivalError
from archive_bam.bam import BAMError
from archive_bam.fileutils import open_ro

from .pipeline import Dataset, Environment, Simulator, Template
from .testutils import read_alignments, run_main

pytestmark = pytest.mark.skipif(
    shutil.which("samtools") is None,
    reason="requires samtools",
)

type Operation = Callable[[Path, Path, Path], Path]

ENVIRONMENTS = [
    pytest.param(Environment(layout="SE", read_group=True), id="SE"),
    pytest.param(Environment(layout="PE", read_group=True), id="PE"),
]


@pytest.fixture(scope="module")
def simulator() -> Simulator:
    return Simulator(seed=7913)


@pytest.fixture(scope="module")
def se_templates(simulator: Simulator) -> list[Template]:
    return simulator.se_templates()


@pytest.fixture(scope="module")
def pe_templates(simulator: Simulator) -> list[Template]:
    return simulator.pe_templates()


@pytest.fixture
def reference(tmp_path: Path, simulator: Simulator) -> Path:
    return simulator.write_reference(tmp_path / "reference.fa")


def _run_samtools(*args: str | Path, root: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["samtools", *(str(it) for it in args)],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            # prevent pysam from looking up reference sequences online
            "REF_PATH": f"{root}/nonexistent/%s",
            "REF_CACHE": f"{root}/nonexistent/%s",
        },
    )


def _build_archive(
    root: Path,
    simulator: Simulator,
    templates: list[Template],
    env: Environment,
) -> tuple[Dataset, Path]:
    dataset = Dataset.build(root, simulator, templates, env)
    archive = root / "archive.bam"
    run_main("archive", *dataset.archive_args, "--output", archive)

    return dataset, archive


def _templates(
    env: Environment,
    se_templates: list[Template],
    pe_templates: list[Template],
) -> list[Template]:
    return pe_templates if env.paired else se_templates


def _read_fastq(filename: Path) -> list[tuple[str, ...]]:
    with open_ro(filename) as handle:
        return sorted(zip(*[iter(handle)] * 4, strict=True))


def _expected(dataset: Dataset, suffix: str) -> list[tuple[str, ...]]:
    lines = "".join(it.to_fastq() for it in dataset.expected[suffix]).splitlines(
        keepends=True
    )

    return sorted(zip(*[iter(lines)] * 4, strict=True))


def _check_dump(root: Path, dataset: Dataset, alignment: Path) -> None:
    prefix = root / "dump"
    run_main("dump", "--alignment", alignment, "--output-prefix", prefix)

    for suffix in dataset.expected:
        filename = prefix.with_name(f"{prefix.name}{suffix}")
        assert _read_fastq(filename) == _expected(dataset, suffix), suffix


########################################################################################
## Operations that must round-trip


def _sort_by_name(root: Path, archive: Path, _: Path) -> Path:
    filename = root / "sorted.bam"
    _run_samtools("sort", "-n", "-o", filename, archive, root=root)
    return filename


def _sort_and_sort_by_name(root: Path, archive: Path, _: Path) -> Path:
    filename_1 = root / "coordinate.bam"
    filename_2 = root / "sorted.bam"
    _run_samtools("sort", "-o", filename_1, archive, root=root)
    _run_samtools("sort", "-n", "-o", filename_2, filename_1, root=root)
    return filename_2


def _collate(root: Path, archive: Path, _: Path) -> Path:
    filename = root / "collated.bam"
    _run_samtools("collate", "-o", filename, archive, root=root)
    return filename


def _fixmate(root: Path, archive: Path, _: Path) -> Path:
    filename = root / "fixmate.bam"
    _run_samtools("fixmate", archive, filename, root=root)
    return filename


def _markdup(root: Path, archive: Path, _: Path) -> Path:
    filename_1 = root / "fixmate.bam"
    filename_2 = root / "sorted.bam"
    filename_3 = root / "markdup.bam"
    filename_4 = root / "output.bam"

    _run_samtools("fixmate", "-m", archive, filename_1, root=root)
    _run_samtools("sort", "-o", filename_2, filename_1, root=root)
    _run_samtools("markdup", filename_2, filename_3, root=root)
    _run_samtools("sort", "-n", "-o", filename_4, filename_3, root=root)

    return filename_4


def _calmd(root: Path, archive: Path, reference: Path) -> Path:
    # `samtools calmd` lacks a `-o` option, so just capture STDOUT
    output = _run_samtools("calmd", "-b", archive, reference, root=root).stdout

    filename = root / "calmd.bam"
    filename.write_bytes(output)
    return filename


def _filter(root: Path, archive: Path, _: Path) -> Path:
    filename = root / "primary.bam"
    _run_samtools("view", "-b", "-F", "0x900", "-o", filename, archive, root=root)
    return root / "primary.bam"


def _cram(root: Path, archive: Path, reference: Path) -> Path:
    filename_1 = root / "archive.cram"
    filename_2 = root / "output.bam"

    _run_samtools("view", "-C", "-T", reference, "-o", filename_1, archive, root=root)
    _run_samtools(
        "view", "-b", "-T", reference, "-o", filename_2, filename_1, root=root
    )

    return filename_2


BASIC_OPERATIONS = [
    pytest.param(_sort_by_name, id="sort-n"),
    pytest.param(_sort_and_sort_by_name, id="sort+sort-n"),
    pytest.param(_collate, id="collate"),
    pytest.param(_fixmate, id="fixmate"),
    pytest.param(_markdup, id="markdup"),
    pytest.param(_calmd, id="calmd"),
    pytest.param(_filter, id="filter"),
    pytest.param(_cram, id="cram"),
]


@pytest.mark.parametrize("operation", BASIC_OPERATIONS)
@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__operations_preserve_reads(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    reference: Path,
    env: Environment,
    operation: Operation,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset, archive = _build_archive(tmp_path, simulator, templates, env)

    result = operation(tmp_path, archive, reference)

    _check_dump(tmp_path, dataset, result)


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__merged_archives(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    dataset_a, archive_a = _build_archive(tmp_path / "a", simulator, templates, env)
    env_b = Environment(layout=env.layout, names="illumina", read_group=True)
    dataset_b, archive_b = _build_archive(tmp_path / "b", simulator, templates, env_b)

    for archive in (archive_a, archive_b):
        _run_samtools(
            "sort",
            "-n",
            "-o",
            archive.with_suffix(".sorted.bam"),
            archive,
            root=tmp_path,
        )

    merged = tmp_path / "merged.bam"
    _run_samtools(
        "merge",
        "-n",
        "-o",
        merged,
        archive_a.with_suffix(".sorted.bam"),
        archive_b.with_suffix(".sorted.bam"),
        root=tmp_path,
    )

    prefix = tmp_path / "dump"
    run_main("dump", "--alignment", merged, "--output-prefix", prefix)
    for suffix in dataset_a.expected:
        filename = prefix.with_name(f"{prefix.name}{suffix}")
        expected = sorted(_expected(dataset_a, suffix) + _expected(dataset_b, suffix))
        assert _read_fastq(filename) == expected, suffix


########################################################################################
## Operations that must be detected by `dump`


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__dropping_unmapped_reads_is_detected(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    _, archive = _build_archive(tmp_path, simulator, templates, env)
    filtered = tmp_path / "filtered.bam"
    _run_samtools("view", "-b", "-F", "4", "-o", filtered, archive, root=tmp_path)

    # depending on the reads that are dropped, any of these checks may fail first
    with pytest.raises((UnarchivalError, BAMError)):
        run_main("dump", "--alignment", filtered, "--output-prefix", tmp_path / "dump")


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__merging_archive_with_itself_is_detected(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    _, archive = _build_archive(tmp_path, simulator, templates, env)
    sorted_archive = tmp_path / "sorted.bam"
    _run_samtools("sort", "-n", "-o", sorted_archive, archive, root=tmp_path)
    merged = tmp_path / "merged.bam"
    _run_samtools(
        "merge", "-n", "-o", merged, sorted_archive, sorted_archive, root=tmp_path
    )

    with pytest.raises(UnarchivalError, match="merged with itself"):
        run_main("dump", "--alignment", merged, "--output-prefix", tmp_path / "dump")


########################################################################################
## Summary records


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__readme_filter_excludes_summary_record(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    _, archive = _build_archive(tmp_path, simulator, templates, env)
    _, records = read_alignments(archive)
    filtered = tmp_path / "filtered.bam"
    _run_samtools(
        "view", "-b", "-e", "!([Af] & 1)", "-o", filtered, archive, root=tmp_path
    )

    _, filtered_records = read_alignments(filtered)
    names = {str(it.query_name) for it in records}
    filtered_names = {str(it.query_name) for it in filtered_records}
    assert {it for it in names if it.startswith("archive-bam:summary:")}
    assert not {it for it in filtered_names if it.startswith("archive-bam:summary:")}


########################################################################################
## Validity of archives


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__archives_pass_quickcheck(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    _, archive = _build_archive(tmp_path, simulator, templates, env)
    _, records = read_alignments(archive)

    _run_samtools("quickcheck", "-vvv", archive, root=tmp_path)
    count = _run_samtools("view", "-c", archive, root=tmp_path).stdout
    assert int(count) == len(records)


@pytest.mark.parametrize("env", ENVIRONMENTS)
def test_samtools__md_and_nm_tags_are_valid(
    tmp_path: Path,
    simulator: Simulator,
    se_templates: list[Template],
    pe_templates: list[Template],
    reference: Path,
    env: Environment,
) -> None:
    templates = _templates(env, se_templates, pe_templates)
    dataset, archive = _build_archive(tmp_path, simulator, templates, env)
    assert dataset.alignment is not None

    # `calmd` warns about every record with an MD/NM tag that differs from its own
    for filename in (dataset.alignment, archive):
        proc = _run_samtools("calmd", filename, reference, root=tmp_path)
        warnings = [
            line
            for line in proc.stderr.decode().splitlines()
            if "different" in line or "inconsistent" in line
        ]
        assert warnings == [], filename
        assert b"\tMD:Z:" in proc.stdout
        assert proc.returncode == 0
