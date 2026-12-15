# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import array
import copy
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Literal

import pysam
import pytest

import archive_bam.archive
from archive_bam.archive import (
    ArchivalError,
    ArchivalFlag,
    UnarchivalError,
    _match_record,
    archive_pe_records,
    archive_read,
    archive_se_record,
    create_archival_header,
    create_summary_record,
    flag_read,
    get_archival_format_version,
    get_archive_ids,
    get_dumped_checksum,
    get_read_flags,
    is_summary_record,
    parse_summary_record,
    process_pe,
    process_se,
    try_get_tag,
    unarchive_record,
)
from archive_bam.bam import phred33_to_array
from archive_bam.checksum import Checksum, ReadChecksums
from archive_bam.common import reverse_complement
from archive_bam.fastq import Fastq

from .testutils import (
    create_header,
    create_record,
    get_aligned_bases,
    parse_command_line,
    read_bam,
    requires_bash,
    to_dict,
    write_bam,
)

DEFAULT_SEQ = "CTGCGCGATACTAAGAGCCGCTTCGCCCGCAGCACAGCAGGGAGGTACAT"
DEFAULT_QUAL = '>7.+?HD*/E9(0&9%</%@.@(-"FAI(A5>DE#HHA!E+24@.6>H+,'
DEFAULT_QUAL_ARRAY = array.array("B", [ord(c) - 33 for c in DEFAULT_QUAL])
DEFAULT_SEQ_2 = "TTAGGCATCGGACTTAGCCAGTACGATCCAGGTTACAGCTAGCATGCAAC"
DEFAULT_QUAL_2 = DEFAULT_QUAL[::-1]

# Archival flags of archived copies
MODIFIED_COPY = ArchivalFlag.Archived | ArchivalFlag.Modified
MERGED_COPY = ArchivalFlag.Archived | ArchivalFlag.Merged


def _create_fastq(
    name: str = "dummy",
    seq: str = DEFAULT_SEQ,
    qual: str = DEFAULT_QUAL,
    *,
    mate: str | None = None,
    meta: str | None = None,
    separator: str = " ",
) -> Fastq:
    return Fastq(
        name=name,
        mate=mate,
        meta=meta,
        seq=seq,
        qual=phred33_to_array(qual),
        separator=separator,
    )


def _normalize_orientation(seq: str, qual: str, *, reverse: bool) -> tuple[str, str]:
    """Returns the sequence/qualities in the orientation used in BAM records"""
    return (reverse_complement(seq), qual[::-1]) if reverse else (seq, qual)


def _summarize(
    records: Iterable[pysam.AlignedSegment],
) -> list[tuple[str | None, int, str | None, list[str]]]:
    """Returns the name, flag, CIGAR, and tags of each record"""
    summary: list[tuple[str | None, int, str | None, list[str]]] = []
    for record in records:
        tags = [f"{key}:{value}" for key, value in record.get_tags()]
        summary.append((record.query_name, record.flag, record.cigarstring, tags))

    return summary


########################################################################################
## create_archival_header

COMMAND_LINE_ARGUMENTS = [
    pytest.param([], id="no-arguments"),
    pytest.param(["archive", "--fastq1", "reads.fq.gz"], id="plain"),
    pytest.param([""], id="empty"),
    pytest.param(["my reads.fq.gz"], id="space"),
    pytest.param(["it's"], id="quote"),
    pytest.param(['"$HOME" `id` \\ * ; #'], id="shell-characters"),
    pytest.param(["a\tb"], id="tab"),
    pytest.param(["a\nb", "c\r\nd"], id="newlines"),
    pytest.param(["it's \\\n"], id="quote-backslash-newline"),
    pytest.param(["\x1b[31m\x7f"], id="control-characters"),
    pytest.param(["caf\u00e9"], id="non-ASCII"),
    pytest.param(["caf\u00e9\n\u0085\u2028"], id="non-ASCII-non-printable"),
    # bytes that are not valid UTF-8 are decoded as lone surrogates in `sys.argv`
    pytest.param([b"\xff\xfe.fq".decode("utf-8", "surrogateescape")], id="undecodable"),
]


@requires_bash
@pytest.mark.parametrize("arguments", COMMAND_LINE_ARGUMENTS)
def test_create_archival_header__command_line(
    tmp_path: Path,
    arguments: list[str],
) -> None:
    template = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6"}})
    header = create_archival_header(template, arguments=arguments, archive_id="id")
    text, _ = read_bam(write_bam(tmp_path / "archive.bam", header, []))

    (line,) = (line for line in text.splitlines() if line.startswith("@PG\t"))
    fields = dict(field.split(":", 1) for field in line.split("\t")[1:])
    assert fields["PN"] == "archive-bam"
    assert fields["CL"].isprintable()

    expected = ["archive-bam", *arguments]
    assert parse_command_line(fields["CL"]) == [
        value.encode("utf-8", "surrogateescape") for value in expected
    ]


def test_create_archival_header__records_format_version_and_archive_id(
    tmp_path: Path,
) -> None:
    template = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6"}})
    header = create_archival_header(template, arguments=[], archive_id="a-b:c")
    text, _ = read_bam(write_bam(tmp_path / "archive.bam", header, []))

    (line,) = (line for line in text.splitlines() if line.startswith("@PG\t"))
    assert "\tDS:format=1 id=a-b:c\t" in f"{line}\t"
    header = pysam.AlignmentHeader.from_text(text)
    assert get_archival_format_version(header) == 1
    assert get_archive_ids(header) == {"a-b:c": "archive-bam"}


@pytest.mark.parametrize("archive_id", ["", "a b", "a\tb", "caf\u00e9"])
def test_create_archival_header__rejects_invalid_archive_ids(archive_id: str) -> None:
    template = pysam.AlignmentHeader.from_dict({"HD": {"VN": "1.6"}})
    with pytest.raises(ValueError, match="invalid archive ID"):
        create_archival_header(template, arguments=[], archive_id=archive_id)


########################################################################################
## get_archival_format_version


def _header_with_programs(*programs: str) -> pysam.AlignmentHeader:
    return pysam.AlignmentHeader.from_text(
        "@HD\tVN:1.6\n" + "".join(f"@PG\t{program}\n" for program in programs)
    )


@pytest.mark.parametrize(
    "programs",
    [
        pytest.param([], id="no-programs"),
        pytest.param(["ID:bwa\tPN:bwa\tDS:format=1"], id="other-program"),
        pytest.param(["ID:archive-bam"], id="ID-without-PN"),
    ],
)
def test_get_archival_format_version__not_an_archive(programs: list[str]) -> None:
    assert get_archival_format_version(_header_with_programs(*programs)) is None


@pytest.mark.parametrize(
    "programs",
    [
        pytest.param(["ID:archive-bam\tPN:archive-bam"], id="implicit"),
        pytest.param(["ID:archive-bam\tPN:archive-bam\tDS:format=1"], id="explicit"),
        pytest.param(
            [
                "ID:bwa\tPN:bwa\tDS:format=2",
                "ID:archive-bam\tPN:archive-bam\tPP:bwa\tDS:format=1",
                "ID:samtools\tPN:samtools\tPP:archive-bam",
            ],
            id="other-programs",
        ),
        pytest.param(
            [
                "ID:archive-bam\tPN:archive-bam",
                "ID:archive-bam.1\tPN:archive-bam\tDS:format=1",
            ],
            id="implicit-and-explicit",
        ),
    ],
)
def test_get_archival_format_version__version_1(programs: list[str]) -> None:
    assert get_archival_format_version(_header_with_programs(*programs)) == 1


@pytest.mark.parametrize(
    "description",
    [
        "",
        "format=",
        "format=0",
        "format=01",
        "format=-1",
        "format=1.0",
        " format=1",
        "format=one",
        "format 1",
        "version=1",
        "archived reads",
        "format=1 id=",
        "format=1 id=a b",
        "format=1  id=a",
        "format=1 uuid=a",
        "id=a format=1",
    ],
)
def test_get_archival_format_version__invalid_version(description: str) -> None:
    header = _header_with_programs(f"ID:archive-bam\tPN:archive-bam\tDS:{description}")
    with pytest.raises(UnarchivalError, match="invalid archival format version"):
        get_archival_format_version(header)


@pytest.mark.parametrize("version", [2, 10, 12345678901234567890])
def test_get_archival_format_version__unsupported_version(version: int) -> None:
    header = _header_with_programs(
        f"ID:archive-bam\tPN:archive-bam\tDS:format={version}"
    )
    with pytest.raises(
        UnarchivalError, match=f"unsupported archival format version {version};"
    ):
        get_archival_format_version(header)


@pytest.mark.parametrize("description", ["", "\tDS:format=1"])
def test_get_archival_format_version__different_versions(description: str) -> None:
    header = _header_with_programs(
        f"ID:archive-bam\tPN:archive-bam{description}",
        "ID:archive-bam.1\tPN:archive-bam\tDS:format=2",
    )
    with pytest.raises(
        UnarchivalError, match="different archival format versions: 1, 2"
    ):
        get_archival_format_version(header)


########################################################################################
## get_archive_ids


@pytest.mark.parametrize(
    ("programs", "expected"),
    [
        pytest.param([], {}, id="no-programs"),
        pytest.param(["ID:bwa\tPN:bwa\tDS:format=1 id=a"], {}, id="other-program"),
        pytest.param(["ID:archive-bam\tPN:archive-bam"], {}, id="no-description"),
        pytest.param(["ID:archive-bam\tPN:archive-bam\tDS:format=1"], {}, id="no-id"),
        pytest.param(
            ["ID:archive-bam\tPN:archive-bam\tDS:format=1 id=a"],
            {"a": "archive-bam"},
            id="id",
        ),
        pytest.param(
            [
                "ID:archive-bam\tPN:archive-bam\tDS:format=1 id=a",
                "ID:archive-bam-1\tPN:archive-bam\tDS:format=1 id=b",
                "ID:archive-bam-2\tPN:archive-bam\tDS:format=1 id=a",
                "ID:archive-bam-3\tPN:archive-bam\tDS:format=1",
            ],
            {"a": "archive-bam", "b": "archive-bam-1"},
            id="merged",
        ),
    ],
)
def test_get_archive_ids(programs: list[str], expected: dict[str, str]) -> None:
    assert get_archive_ids(_header_with_programs(*programs)) == expected


def test_get_archive_ids__invalid_description() -> None:
    header = _header_with_programs("ID:archive-bam\tPN:archive-bam\tDS:format=1 id=")
    with pytest.raises(UnarchivalError, match="invalid archival format version"):
        get_archive_ids(header)


########################################################################################
## Summary records

CHECKSUMS = ReadChecksums(
    mate1=Checksum(count=1, value=2),
    mate2=Checksum(count=3, value=0xFEDCBA9876543210),
    unpaired=Checksum(count=12345678901234567890, value=0),
)


def test_create_summary_record() -> None:
    header = create_header({"chr": 1000})
    record = create_summary_record(header, archive_id="abc", checksums=CHECKSUMS)

    assert record.query_name == "archive-bam:summary:abc"
    assert record.flag == 0x4
    assert record.query_sequence is None
    assert record.query_qualities is None
    assert record.get_tags(with_value_type=True) == [
        ("Af", ArchivalFlag.Skip | ArchivalFlag.Summary, "i"),
        ("Au", "abc", "Z"),
        ("Ac", "1,3,12345678901234567890", "Z"),
        ("Ah", "0000000000000002,fedcba9876543210,0000000000000000", "Z"),
    ]
    assert is_summary_record(record)
    assert parse_summary_record(record) == ("abc", CHECKSUMS)


def test_create_summary_record__invalid_archive_id() -> None:
    header = create_header({"chr": 1000})
    with pytest.raises(ValueError, match="invalid archive ID"):
        create_summary_record(header, archive_id="a b", checksums=CHECKSUMS)


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        pytest.param({"Af": (0b10000, "i")}, "Af:i:16", id="not-skipped"),
        pytest.param({"Af": (0b10011, "i")}, "Af:i:19", id="archived"),
        pytest.param({"Au": None}, "missing tag", id="no-id"),
        pytest.param({"Ac": None}, "missing tag", id="no-counts"),
        pytest.param({"Ah": None}, "missing tag", id="no-hashes"),
        pytest.param({"Au": ("a b", "Z")}, "archive ID 'a b'", id="invalid-id"),
        pytest.param({"Au": (1, "i")}, "is invalid: 1/'i'", id="integer-id"),
        pytest.param({"Ac": ("1,2", "Z")}, "expected 3 counts", id="two-counts"),
        pytest.param({"Ac": ("1,2,3,4", "Z")}, "expected 3 counts", id="four-counts"),
        pytest.param({"Ac": ("1,-2,3", "Z")}, "invalid read count '-2'", id="negative"),
        pytest.param({"Ac": ("1,,3", "Z")}, "invalid read count ''", id="empty-count"),
        pytest.param({"Ac": ("1,\u0662,3", "Z")}, "invalid read count", id="non-ascii"),
        pytest.param({"Ah": ("0,0,0", "Z")}, "invalid hash '0'", id="short-hash"),
        pytest.param(
            {"Ah": ("0000000000000002,FEDCBA9876543210,0000000000000000", "Z")},
            "invalid hash 'FEDCBA9876543210'",
            id="uppercase-hash",
        ),
        pytest.param(
            {"Ah": ("0000000000000002,fedcba987654321g,0000000000000000", "Z")},
            "invalid hash",
            id="non-hex-hash",
        ),
    ],
)
def test_parse_summary_record__invalid(
    tags: dict[str, tuple[str | int, Literal["i", "Z"]] | None],
    message: str,
) -> None:
    header = create_header({"chr": 1000})
    record = create_summary_record(header, archive_id="abc", checksums=CHECKSUMS)
    for tag, value in tags.items():
        if value is None:
            record.set_tag(tag, None)
        else:
            record.set_tag(tag, value[0], value[1])

    with pytest.raises(UnarchivalError, match=re.escape(message)):
        parse_summary_record(record)


@pytest.mark.parametrize(
    ("flag", "tags", "expected"),
    [
        pytest.param(0x0, [], "unpaired", id="unpaired"),
        pytest.param(0x10, [], "unpaired", id="unpaired-reverse"),
        pytest.param(0x4, [("Af", 0b110)], "unpaired", id="archived-copy"),
        pytest.param(0x41, [], "mate1", id="mate1"),
        pytest.param(0x4D, [("Af", 0b1010)], "mate1", id="mate1-archived-copy"),
        pytest.param(0x81, [], "mate2", id="mate2"),
        pytest.param(0x100, [], None, id="secondary"),
        pytest.param(0x800, [], None, id="supplementary"),
        pytest.param(0x41, [("Af", 0b1)], None, id="skipped"),
        pytest.param(0x4, [("Af", 0b10001)], None, id="summary"),
    ],
)
def test_get_dumped_checksum(
    flag: int,
    tags: list[tuple[str, int]],
    expected: str | None,
) -> None:
    checksums = ReadChecksums()
    record = create_record(create_header({}), name="r1", flag=flag, tags=tags)

    result = get_dumped_checksum(checksums, record)
    if expected is None:
        assert result is None
    else:
        assert result is getattr(checksums, expected)


def test_get_dumped_checksum__unsupported_segment() -> None:
    record = create_record(create_header({}), name="r1", flag=0x1)
    with pytest.raises(UnarchivalError, match="unsupported BAM segment for 'r1'"):
        get_dumped_checksum(ReadChecksums(), record)


########################################################################################
## archive_read


def test_archive_read__minimal() -> None:
    read = Fastq("dummy", mate=None, meta=None, seq="", qual=array.array("B", []))
    header = create_header({})
    record = archive_read(read, header=header)
    expected = create_record(
        name="dummy",
        header=header,
    )

    assert to_dict(record) == to_dict(expected)


def test_archive_read__complete() -> None:
    read = Fastq(
        "dummy",
        mate="/2",
        meta="some extra info",
        seq="ACGTTA",
        qual=array.array("B", [0, 7, 23, 5, 30, 5]),
    )
    header = create_header({})
    record = archive_read(read, header=header)
    expected = create_record(
        name="dummy",
        seq="ACGTTA",
        qual=array.array("B", [0, 7, 23, 5, 30, 5]),
        tags=[("Am", "some extra info", "Z"), ("An", "/2", "Z")],
        header=header,
    )

    assert to_dict(record) == to_dict(expected)


def test_archive_read__read_group() -> None:
    read = Fastq("dummy", mate=None, meta=None, seq="", qual=array.array("B", []))
    header = create_header({})
    record = archive_read(read, header=header, readgroup="foo")
    expected = create_record(
        name="dummy",
        header=header,
        tags=[("RG", "foo", "Z")],
    )

    assert to_dict(record) == to_dict(expected)


########################################################################################
## archive_se_record


def test_archive_se_record__unmapped_unchanged() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({})
    record = create_record(header, name="dummy", flag=4, seq=seq, qual=qual)
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)

    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(header, name="dummy", flag=4, seq=seq, qual=qual)

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__se_completely_mapped_is_unchanged() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="50M",
        seq=seq,
        qual=qual,
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    expected = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="50M",
        seq=seq,
        qual=qual,
    )

    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__se_completely_mapped_on_neg_strand_is_unchanged() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="50M",
        seq=reverse_complement(seq),
        qual=qual[::-1],
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    expected = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="50M",
        seq=reverse_complement(seq),
        qual=qual[::-1],
    )

    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__5p_truncatred_read_is_restored() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M",
        seq=seq[15:],
        qual=qual[15:],
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="15S35M",
        seq=seq,
        qual=qual,
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__5p_truncatred_read_is_restored__on_negative_strand() -> (
    None
):
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M",
        seq=reverse_complement(seq)[15:],
        qual=qual[::-1][15:],
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="15S35M",
        seq=reverse_complement(seq),
        qual=qual[::-1],
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__3p_truncatred_read_is_restored() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M",
        seq=seq[:-15],
        qual=qual[:-15],
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M15S",
        seq=seq,
        qual=qual,
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__3p_truncatred_read_is_restored__on_negative_strand() -> (
    None
):
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M",
        seq=reverse_complement(seq)[:-15],
        qual=qual[::-1][:-15],
    )
    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0x10,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar="35M15S",
        seq=reverse_complement(seq),
        qual=qual[::-1],
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


def test_archive_se_record__dimer_is_restored() -> None:
    seq = DEFAULT_SEQ
    qual = DEFAULT_QUAL
    qual_array = DEFAULT_QUAL_ARRAY

    header = create_header({})
    record = create_record(
        header,
        name="dummy",
        flag=0x4,
        cigar=None,
        seq=None,
        qual=None,
    )

    read = Fastq(name="dummy", meta=None, mate=None, seq=seq, qual=qual_array)
    snapshot = copy.deepcopy(record)
    (merged,) = archive_se_record(record, read, header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0x4,
        seq=seq,
        qual=qual,
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)


########################################################################################
## process_se / process_pe


@pytest.mark.parametrize(
    "present",
    [
        pytest.param(("b", "c"), id="missing-first"),
        pytest.param(("a", "c"), id="missing-middle"),
        pytest.param(("a", "b"), id="missing-last"),
    ],
)
def test_process_se__missing_add(present: tuple[str, ...]) -> None:
    header = create_header({})
    alignments = [
        create_record(header, name=name, flag=0x4, seq=DEFAULT_SEQ, qual=DEFAULT_QUAL)
        for name in present
    ]
    fastqs = [
        Fastq(name, None, None, DEFAULT_SEQ, DEFAULT_QUAL_ARRAY) for name in "abc"
    ]

    records = list(
        process_se(alignments=alignments, fastqs=fastqs, missing="add", header=header)
    )

    assert [record.query_name for record in records] == ["a", "b", "c"]
    assert [record.query_sequence for record in records] == [DEFAULT_SEQ] * 3


@pytest.mark.parametrize(
    "present",
    [
        pytest.param(("b", "c"), id="missing-first"),
        pytest.param(("a", "c"), id="missing-middle"),
        pytest.param(("a", "b"), id="missing-last"),
    ],
)
def test_process_pe__missing_add(present: tuple[str, ...]) -> None:
    header = create_header({})
    alignments = [
        create_record(header, name=name, flag=flag, seq=DEFAULT_SEQ, qual=DEFAULT_QUAL)
        for name in present
        for flag in (0x4D, 0x8D)
    ]
    fastqs = [
        (
            Fastq(name, "/1", None, DEFAULT_SEQ, DEFAULT_QUAL_ARRAY),
            Fastq(name, "/2", None, DEFAULT_SEQ, DEFAULT_QUAL_ARRAY),
        )
        for name in "abc"
    ]

    records = list(
        process_pe(alignments=alignments, fastqs=fastqs, missing="add", header=header)
    )

    assert [record.query_name for record in records] == ["a", "a", "b", "b", "c", "c"]
    assert [(record.is_read1, record.is_read2) for record in records] == [
        (True, False),
        (False, True),
    ] * 3
    assert all(record.is_unmapped for record in records)
    assert [record.get_tag("An") for record in records] == ["/1", "/2"] * 3
    assert [record.query_sequence for record in records] == [DEFAULT_SEQ] * 6


########################################################################################
## _match_record


def _create_record(
    seq: str | None,
    qual: str | None,
    *,
    cigar: str | None = None,
) -> pysam.AlignedSegment:
    header = create_header({"chr": 1000})
    if cigar is None:
        return create_record(header, name="dummy", flag=0x4, seq=seq, qual=qual)

    return create_record(
        header,
        name="dummy",
        ref_name="chr",
        ref_pos=100,
        cigar=cigar,
        seq=seq,
        qual=qual,
    )


def test_match_record__identical() -> None:
    record = _create_record(DEFAULT_SEQ, DEFAULT_QUAL, cigar="50M")

    assert _match_record(record, _create_fastq()) == "identical"


def test_match_record__empty() -> None:
    assert _match_record(_create_record(None, None), _create_fastq()) == "empty"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(0, 30, id="start"),
        pytest.param(10, 40, id="middle"),
        pytest.param(20, 50, id="end"),
        pytest.param(25, 26, id="single-base"),
    ],
)
def test_match_record__match(start: int, end: int) -> None:
    record = _create_record(DEFAULT_SEQ[start:end], DEFAULT_QUAL[start:end])

    assert _match_record(record, _create_fastq()) == ("match", start)


def test_match_record__repeat_resolved_by_qualities() -> None:
    read = _create_fastq(seq="A" * 10, qual="0123456789")
    record = _create_record("AAAA", "4567")

    assert _match_record(record, read) == ("match", 4)


def test_match_record__repeat_with_identical_qualities() -> None:
    # every position is equally valid; the first match is used
    read = _create_fastq(seq="A" * 10, qual="I" * 10)
    record = _create_record("AAAA", "IIII")

    assert _match_record(record, read) == ("match", 0)


@pytest.mark.parametrize(
    ("seq", "qual"),
    [
        pytest.param("N" + DEFAULT_SEQ[1:], DEFAULT_QUAL, id="masked"),
        pytest.param(DEFAULT_SEQ, "I" * 50, id="qualities"),
        pytest.param(DEFAULT_SEQ[10:30], "I" * 20, id="trimmed-qualities"),
        pytest.param(DEFAULT_SEQ + "A", DEFAULT_QUAL + "I", id="longer-than-read"),
        pytest.param(DEFAULT_SEQ_2, DEFAULT_QUAL_2, id="different-read"),
    ],
)
def test_match_record__mismatch(seq: str, qual: str) -> None:
    assert _match_record(_create_record(seq, qual), _create_fastq()) == "mismatch"


def test_match_record__sequence_without_qualities() -> None:
    with pytest.raises(ArchivalError, match="both or neither sequence and qualities"):
        _match_record(_create_record(DEFAULT_SEQ, None), _create_fastq())


def test_match_record__cigar_without_sequence() -> None:
    with pytest.raises(ArchivalError, match="'dummy' has cigar but no sequence"):
        _match_record(_create_record(None, None, cigar="50M"), _create_fastq())


########################################################################################
## archive_se_record -- updated in place


# (start, end, input CIGAR, output CIGAR), where start/end are offsets in the read
SE_UPDATES = [
    pytest.param(0, 50, "50M", "50M", id="untouched"),
    pytest.param(15, 50, "35M", "15S35M", id="5p-trimmed"),
    pytest.param(0, 35, "35M", "35M15S", id="3p-trimmed"),
    pytest.param(5, 43, "38M", "5S38M7S", id="both-trimmed"),
    pytest.param(5, 45, "3S34M3S", "8S34M8S", id="soft-clipped"),
    pytest.param(10, 50, "5H40M", "10S40M", id="5p-hard-clipped"),
    pytest.param(0, 40, "40M5H", "40M10S", id="3p-hard-clipped"),
    pytest.param(8, 42, "3H34M3H", "8S34M8S", id="hard-clipped"),
    pytest.param(5, 50, "5H45M", "5S45M", id="hard-clipped-only"),
    pytest.param(
        5,
        45,
        "10=1X5M2I5M3D10M50N4M1I2M",
        "5S10=1X5M2I5M3D10M50N4M1I2M5S",
        id="complex-cigar",
    ),
]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("start", "end", "cigar", "expected_cigar"), SE_UPDATES)
def test_archive_se_record__updated_in_place(
    start: int,
    end: int,
    cigar: str,
    expected_cigar: str,
    *,
    reverse: bool,
) -> None:
    header = create_header({"chr": 1000})
    seq, qual = _normalize_orientation(DEFAULT_SEQ, DEFAULT_QUAL, reverse=reverse)
    record = create_record(
        header,
        name="dummy",
        flag=0x10 if reverse else 0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar=cigar,
        seq=seq[start:end],
        qual=qual[start:end],
        tags=[("NM", 1, "i"), ("MD", "10A39", "Z")],
    )
    snapshot = copy.deepcopy(record)

    (merged,) = archive_se_record(record, _create_fastq(meta="meta"), header=header)
    expected = create_record(
        header,
        name="dummy",
        flag=0x10 if reverse else 0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar=expected_cigar,
        seq=seq,
        qual=qual,
        tags=[("NM", 1, "i"), ("MD", "10A39", "Z"), ("Am", "meta", "Z")],
    )

    assert to_dict(merged) == to_dict(expected)
    assert get_aligned_bases(merged) == get_aligned_bases(snapshot)
    assert merged.get_forward_sequence() == DEFAULT_SEQ


@pytest.mark.parametrize("reverse", [False, True])
def test_archive_se_record__unmapped_trimmed_read(*, reverse: bool) -> None:
    header = create_header({})
    seq, qual = _normalize_orientation(DEFAULT_SEQ, DEFAULT_QUAL, reverse=reverse)
    flag = 0x4 | (0x10 if reverse else 0)
    record = create_record(header, name="dummy", flag=flag, seq=seq[5:], qual=qual[5:])

    (merged,) = archive_se_record(record, _create_fastq(), header=header)
    expected = create_record(header, name="dummy", flag=flag, seq=seq, qual=qual)

    assert to_dict(merged) == to_dict(expected)


########################################################################################
## archive_se_record -- archived copies


SE_MISMATCHES = [
    pytest.param(lambda seq: "N" + seq[1:], lambda qual: qual, id="masked"),
    pytest.param(lambda seq: seq, lambda qual: "I" * len(qual), id="qualities"),
    pytest.param(lambda seq: seq[5:] + "ACGT", lambda qual: qual[1:], id="extended"),
]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("modify_seq", "modify_qual"), SE_MISMATCHES)
def test_archive_se_record__modified_read_is_archived(
    modify_seq: Callable[[str], str],
    modify_qual: Callable[[str], str],
    *,
    reverse: bool,
) -> None:
    header = create_header({"chr": 1000})
    seq, qual = _normalize_orientation(DEFAULT_SEQ, DEFAULT_QUAL, reverse=reverse)
    seq = modify_seq(seq)
    qual = modify_qual(qual)

    record = create_record(
        header,
        name="dummy",
        flag=0x10 if reverse else 0,
        ref_name="chr",
        ref_pos=123,
        map_quality=31,
        cigar=f"{len(seq)}M",
        seq=seq,
        qual=qual,
        tags=[("NM", 1, "i")],
    )
    snapshot = copy.deepcopy(record)

    modified, archived = archive_se_record(
        record,
        _create_fastq(mate="/1", meta="meta"),
        header=header,
        readgroup="lib1",
    )

    # the original record is unchanged, except for the name and flags
    expected = copy.deepcopy(snapshot)
    expected.query_name = "dummy:::modified"
    expected.set_tag("Af", ArchivalFlag.Skip, "i")
    assert to_dict(modified) == to_dict(expected)

    # the archived copy contains the original read
    expected = create_record(
        header,
        name="dummy",
        flag=0x4,
        seq=DEFAULT_SEQ,
        qual=DEFAULT_QUAL,
        tags=[
            ("Am", "meta", "Z"),
            ("An", "/1", "Z"),
            ("RG", "lib1", "Z"),
            ("Af", MODIFIED_COPY, "i"),
        ],
    )
    assert to_dict(archived) == to_dict(expected)


########################################################################################
## archive_se_record -- non-primary records


def _se_records(
    header: pysam.AlignmentHeader,
    *,
    modified: bool,
) -> tuple[pysam.AlignedSegment, list[pysam.AlignedSegment]]:
    record = create_record(
        header,
        name="dummy",
        ref_name="chr",
        ref_pos=123,
        cigar="40M",
        seq=("N" if modified else "C") + DEFAULT_SEQ[1:40],
        qual=DEFAULT_QUAL[:40],
    )
    extra = [
        create_record(
            header, name="dummy", flag=0x100, ref_name="chr", ref_pos=500, cigar="40M"
        ),
        create_record(
            header,
            name="dummy",
            flag=0x800,
            ref_name="chr",
            ref_pos=700,
            cigar="20M30H",
            seq=DEFAULT_SEQ[:20],
            qual=DEFAULT_QUAL[:20],
        ),
    ]

    return record, extra


def test_archive_se_record__non_primary_records_of_updated_read() -> None:
    header = create_header({"chr": 1000})
    record, extra = _se_records(header, modified=False)
    snapshots = [to_dict(it) for it in extra]

    records = list(
        archive_se_record(record, _create_fastq(), header=header, extra=extra)
    )

    assert _summarize(records) == [
        ("dummy", 0x0, "40M10S", []),
        ("dummy", 0x100, "40M", []),
        ("dummy", 0x800, "20M30H", []),
    ]
    assert [to_dict(it) for it in records[1:]] == snapshots


def test_archive_se_record__non_primary_records_of_archived_read() -> None:
    header = create_header({"chr": 1000})
    record, extra = _se_records(header, modified=True)

    records = list(
        archive_se_record(record, _create_fastq(), header=header, extra=extra)
    )

    # only the primary record is skipped when dumping
    assert _summarize(records) == [
        ("dummy:::modified", 0x0, "40M", ["Af:1"]),
        ("dummy:::modified", 0x100, "40M", []),
        ("dummy:::modified", 0x800, "20M30H", []),
        ("dummy", 0x4, None, ["Af:6"]),
    ]


def test_archive_se_record__paired_record_is_rejected() -> None:
    header = create_header({})
    record = create_record(header, name="dummy", flag=0x4D)

    with pytest.raises(ValueError, match="unexpected paired reads found: dummy"):
        list(archive_se_record(record, _create_fastq(), header=header))


@pytest.mark.parametrize("modified", [False, True])
def test_archive_se_record__paired_non_primary_record_is_rejected(
    *,
    modified: bool,
) -> None:
    header = create_header({"chr": 1000})
    record, extra = _se_records(header, modified=modified)
    extra[0].flag |= 0x41

    with pytest.raises(ValueError, match="unexpected paired extra read found: dummy"):
        list(archive_se_record(record, _create_fastq(), header=header, extra=extra))


########################################################################################
## archive_pe_records

type MateProcessing = Literal["identical", "trimmed", "modified"]
type Mapping = Literal["both", "mate1", "mate2", "neither"]

# reverse strand flags of mate 1 and mate 2, if mapped
ORIENTATIONS = {
    "FR": (False, True),
    "RF": (True, False),
    "FF": (False, False),
    "RR": (True, True),
}


def _pe_record(
    header: pysam.AlignmentHeader,
    *,
    read: tuple[str, str],
    processing: MateProcessing,
    mate: Literal[1, 2],
    mapped: bool,
    mate_mapped: bool,
    reverse: bool,
    mate_reverse: bool,
) -> pysam.AlignedSegment:
    reverse = reverse and mapped
    seq, qual = _normalize_orientation(*read, reverse=reverse)
    match processing:
        case "identical":
            pass
        case "trimmed":
            seq, qual = seq[5:45], qual[5:45]
        case "modified":
            seq = "N" + seq[1:]

    flag = 0x1 | (0x40 if mate == 1 else 0x80)
    flag |= (0x4 if not mapped else 0) | (0x8 if not mate_mapped else 0)
    flag |= (0x10 if reverse else 0) | (0x20 if mate_reverse and mate_mapped else 0)
    if mapped and mate_mapped:
        flag |= 0x2

    position = 100 if mate == 1 else 300
    mate_position = 300 if mate == 1 else 100
    return create_record(
        header,
        name="dummy",
        flag=flag,
        ref_name="chr" if mapped or mate_mapped else None,
        ref_pos=(position if mapped else mate_position)
        if mapped or mate_mapped
        else None,
        map_quality=30 if mapped else 0,
        cigar=f"{len(seq)}M" if mapped else None,
        next_ref_name="chr" if mapped or mate_mapped else None,
        next_ref_pos=(mate_position if mate_mapped else position)
        if mapped or mate_mapped
        else None,
        length=250 if mapped and mate_mapped else 0,
        seq=seq,
        qual=qual,
        tags=[("RG", "lib1", "Z")],
    )


@pytest.mark.parametrize("mapping", ["both", "mate1", "mate2", "neither"])
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("processing_2", ["identical", "trimmed", "modified"])
@pytest.mark.parametrize("processing_1", ["identical", "trimmed", "modified"])
def test_archive_pe_records(
    processing_1: MateProcessing,
    processing_2: MateProcessing,
    orientation: str,
    mapping: Mapping,
) -> None:
    header = create_header({"chr": 1000})
    reverse_1, reverse_2 = ORIENTATIONS[orientation]
    mapped_1 = mapping in ("both", "mate1")
    mapped_2 = mapping in ("both", "mate2")

    read_1 = (DEFAULT_SEQ, DEFAULT_QUAL)
    read_2 = (DEFAULT_SEQ_2, DEFAULT_QUAL_2)
    record_1 = _pe_record(
        header,
        read=read_1,
        processing=processing_1,
        mate=1,
        mapped=mapped_1,
        mate_mapped=mapped_2,
        reverse=reverse_1,
        mate_reverse=reverse_2,
    )
    record_2 = _pe_record(
        header,
        read=read_2,
        processing=processing_2,
        mate=2,
        mapped=mapped_2,
        mate_mapped=mapped_1,
        reverse=reverse_2,
        mate_reverse=reverse_1,
    )
    snapshots = [copy.deepcopy(record_1), copy.deepcopy(record_2)]

    records = list(
        archive_pe_records(
            record_1,
            record_2,
            _create_fastq(seq=read_1[0], qual=read_1[1], mate="/1", meta="meta 1"),
            _create_fastq(seq=read_2[0], qual=read_2[1], mate="/2"),
            header=header,
            readgroup="lib1",
        )
    )

    if "modified" in (processing_1, processing_2):
        # both mates are archived, if either has been modified
        assert len(records) == 4
        for record, snapshot in zip(records, snapshots, strict=False):
            expected = copy.deepcopy(snapshot)
            expected.query_name = "dummy:::modified"
            expected.set_tag("Af", ArchivalFlag.Skip, "i")
            assert to_dict(record) == to_dict(expected)

        assert _summarize(records[2:]) == [
            ("dummy", 0x4D, None, ["Am:meta 1", "An:/1", "RG:lib1", "Af:6"]),
            ("dummy", 0x8D, None, ["An:/2", "RG:lib1", "Af:6"]),
        ]
        assert [it.query_sequence for it in records[2:]] == [read_1[0], read_2[0]]
        assert [it.query_qualities for it in records[2:]] == [
            phred33_to_array(read_1[1]),
            phred33_to_array(read_2[1]),
        ]
    else:
        assert len(records) == 2
        for record, snapshot, read in zip(
            records, snapshots, (read_1, read_2), strict=True
        ):
            assert record.query_name == "dummy"
            assert record.flag == snapshot.flag
            assert record.reference_id == snapshot.reference_id
            assert record.reference_start == snapshot.reference_start
            assert record.next_reference_id == snapshot.next_reference_id
            assert record.next_reference_start == snapshot.next_reference_start
            assert record.template_length == snapshot.template_length
            assert record.mapping_quality == snapshot.mapping_quality
            assert get_aligned_bases(record) == get_aligned_bases(snapshot)
            assert record.get_forward_sequence() == read[0]
            assert record.get_forward_qualities() == phred33_to_array(read[1])

        assert [it.get_tag("An") for it in records] == ["/1", "/2"]
        assert records[0].get_tag("Am") == "meta 1"
        assert not records[1].has_tag("Am")
        assert not any(it.has_tag("Af") for it in records)


def test_archive_pe_records__merged_read() -> None:
    header = create_header({"chr": 1000})
    merged = create_record(
        header,
        name="dummy",
        ref_name="chr",
        ref_pos=100,
        cigar="60M",
        seq=DEFAULT_SEQ + reverse_complement(DEFAULT_SEQ_2)[40:],
        qual=DEFAULT_QUAL + DEFAULT_QUAL_2[::-1][40:],
    )
    extra = [
        create_record(
            header, name="dummy", flag=0x100, ref_name="chr", ref_pos=500, cigar="60M"
        )
    ]

    records = archive_pe_records(
        merged,
        None,
        _create_fastq(mate="/1"),
        _create_fastq(seq=DEFAULT_SEQ_2, qual=DEFAULT_QUAL_2, mate="/2", meta="meta"),
        header=header,
        readgroup="lib1",
        extra=extra,
    )

    assert _summarize(records) == [
        ("dummy:::modified", 0x0, "60M", ["Af:1"]),
        ("dummy:::modified", 0x100, "60M", []),
        ("dummy", 0x4D, None, ["An:/1", "RG:lib1", "Af:10"]),
        ("dummy", 0x8D, None, ["Am:meta", "An:/2", "RG:lib1", "Af:10"]),
    ]


def test_archive_pe_records__missing_record2() -> None:
    header = create_header({})
    record = create_record(header, name="dummy", flag=0x4D)

    with pytest.raises(ValueError, match="missing record2"):
        list(
            archive_pe_records(
                record, None, _create_fastq(), _create_fastq(), header=header
            )
        )


def test_archive_pe_records__non_primary_records_of_updated_reads() -> None:
    header = create_header({"chr": 1000})
    records = [
        create_record(
            header,
            name="dummy",
            flag=flag,
            ref_name="chr",
            ref_pos=100,
            cigar="50M",
            seq=seq,
            qual=qual,
        )
        for flag, seq, qual in (
            (0x41, DEFAULT_SEQ, DEFAULT_QUAL),
            (0x81, DEFAULT_SEQ_2, DEFAULT_QUAL_2),
        )
    ]
    extra = [
        create_record(
            header, name="dummy", flag=0x141, ref_name="chr", ref_pos=500, cigar="50M"
        )
    ]

    result = archive_pe_records(
        records[0],
        records[1],
        _create_fastq(),
        _create_fastq(seq=DEFAULT_SEQ_2, qual=DEFAULT_QUAL_2),
        header=header,
        extra=extra,
    )

    assert _summarize(result) == [
        ("dummy", 0x41, "50M", []),
        ("dummy", 0x81, "50M", []),
        ("dummy", 0x141, "50M", []),
    ]


########################################################################################
## archive_se_record / archive_pe_records -- existing archival tags

# Archival tags on input records, which change how `dump` restores or skips reads
ARCHIVAL_TAGS = [
    pytest.param(("An", "/1", "Z"), id="An"),
    pytest.param(("Am", "meta", "Z"), id="Am-Z"),
    pytest.param(("Am", b"\tmeta"), id="Am-B"),
    pytest.param(("Af", 0, "i"), id="Af-0"),
    pytest.param(("Af", int(ArchivalFlag.Skip), "C"), id="Af-skip"),
    pytest.param(("Af", "6", "Z"), id="Af-Z"),
]


def _set_tag(
    record: pysam.AlignedSegment,
    tag: tuple[str, str | int | bytes] | tuple[str, str | int | bytes, str],
) -> None:
    record.set_tags([*record.get_tags(with_value_type=True), tag])


@pytest.mark.parametrize("tag", ARCHIVAL_TAGS)
@pytest.mark.parametrize("target", [0, 1, 2], ids=["primary", "secondary", "supp"])
@pytest.mark.parametrize("modified", [False, True])
def test_archive_se_record__rejects_archival_tags(
    tag: tuple[str, str | int | bytes, str],
    target: int,
    *,
    modified: bool,
) -> None:
    header = create_header({"chr": 1000})
    record, extra = _se_records(header, modified=modified)
    _set_tag([record, *extra][target], tag)
    snapshots = [to_dict(it) for it in (record, *extra)]

    with pytest.raises(
        ArchivalError,
        match=f"^input record 'dummy' has tag\\(s\\) reserved for archival: {tag[0]}$",
    ):
        list(archive_se_record(record, _create_fastq(), header=header, extra=extra))

    # records are rejected before they are modified
    assert [to_dict(it) for it in (record, *extra)] == snapshots


def test_archive_se_record__lists_every_archival_tag() -> None:
    header = create_header({"chr": 1000})
    record, _ = _se_records(header, modified=False)
    record.set_tags([("Af", 0, "i"), ("XA", "x", "Z"), ("An", "/1", "Z")])

    with pytest.raises(ArchivalError, match=r"reserved for archival: An, Af$"):
        list(archive_se_record(record, _create_fastq(), header=header))


@pytest.mark.parametrize("tag", ["Ax", "an", "AN", "XA", "Ma"])
def test_archive_se_record__other_tags_are_kept(tag: str) -> None:
    header = create_header({"chr": 1000})
    record, _ = _se_records(header, modified=False)
    record.set_tag(tag, "value", value_type="Z")

    (result,) = archive_se_record(record, _create_fastq(), header=header)
    assert result.get_tag(tag) == "value"


@pytest.mark.parametrize("tag", ARCHIVAL_TAGS)
@pytest.mark.parametrize("target", [0, 1, 2], ids=["mate1", "mate2", "secondary"])
@pytest.mark.parametrize("processing", ["identical", "trimmed", "modified"])
def test_archive_pe_records__rejects_archival_tags(
    tag: tuple[str, str | int | bytes, str],
    target: int,
    processing: MateProcessing,
) -> None:
    header = create_header({"chr": 1000})
    mates: list[tuple[Literal[1, 2], tuple[str, str]]] = [
        (1, (DEFAULT_SEQ, DEFAULT_QUAL)),
        (2, (DEFAULT_SEQ_2, DEFAULT_QUAL_2)),
    ]
    records = [
        _pe_record(
            header,
            read=read,
            processing=processing,
            mate=mate,
            mapped=True,
            mate_mapped=True,
            reverse=mate == 2,
            mate_reverse=mate == 1,
        )
        for mate, read in mates
    ]
    extra = create_record(
        header, name="dummy", flag=0x141, ref_name="chr", ref_pos=500, cigar="40M"
    )
    _set_tag([*records, extra][target], tag)
    snapshots = [to_dict(it) for it in (*records, extra)]

    with pytest.raises(ArchivalError, match=f"reserved for archival: {tag[0]}$"):
        list(
            archive_pe_records(
                records[0],
                records[1],
                _create_fastq(seq=DEFAULT_SEQ, qual=DEFAULT_QUAL),
                _create_fastq(seq=DEFAULT_SEQ_2, qual=DEFAULT_QUAL_2),
                header=header,
                extra=[extra],
            )
        )

    assert [to_dict(it) for it in (*records, extra)] == snapshots


@pytest.mark.parametrize("tag", ARCHIVAL_TAGS)
def test_archive_pe_records__rejects_archival_tags_of_merged_reads(
    tag: tuple[str, str | int | bytes, str],
) -> None:
    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        ref_name="chr",
        ref_pos=123,
        cigar="40M",
        seq=DEFAULT_SEQ[:40],
        qual=DEFAULT_QUAL[:40],
        tags=[tag],
    )

    with pytest.raises(ArchivalError, match=f"reserved for archival: {tag[0]}$"):
        list(
            archive_pe_records(
                record,
                None,
                _create_fastq(seq=DEFAULT_SEQ, qual=DEFAULT_QUAL),
                _create_fastq(seq=DEFAULT_SEQ_2, qual=DEFAULT_QUAL_2),
                header=header,
            )
        )

    assert record.query_name == "dummy"


########################################################################################
## process_se / process_pe


def _se_alignments(
    header: pysam.AlignmentHeader,
    names: Iterable[str],
) -> list[pysam.AlignedSegment]:
    return [
        create_record(header, name=name, flag=0x4, seq=DEFAULT_SEQ, qual=DEFAULT_QUAL)
        for name in names
    ]


def _pe_alignments(
    header: pysam.AlignmentHeader,
    names: Iterable[str],
) -> list[pysam.AlignedSegment]:
    return [
        create_record(header, name=name, flag=flag, seq=DEFAULT_SEQ, qual=DEFAULT_QUAL)
        for name in names
        for flag in (0x4D, 0x8D)
    ]


def _se_fastqs(names: Iterable[str]) -> list[Fastq]:
    return [_create_fastq(name) for name in names]


def _pe_fastqs(names: Iterable[str]) -> list[tuple[Fastq, Fastq]]:
    return [
        (_create_fastq(name, mate="/1"), _create_fastq(name, mate="/2"))
        for name in names
    ]


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        pytest.param(("b", "c"), "a", id="missing-first"),
        pytest.param(("a", "c"), "b", id="missing-middle"),
        pytest.param(("a", "b"), "c", id="missing-last"),
        pytest.param((), "a", id="no-alignments"),
    ],
)
def test_process_se__missing_abort(present: tuple[str, ...], missing: str) -> None:
    header = create_header({})
    records = process_se(
        alignments=_se_alignments(header, present),
        fastqs=_se_fastqs("abc"),
        missing="abort",
        header=header,
    )

    with pytest.raises(ArchivalError, match=f"alignment for '{missing}' not found"):
        list(records)


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        pytest.param(("b", "c"), "a", id="missing-first"),
        pytest.param(("a", "c"), "b", id="missing-middle"),
        pytest.param(("a", "b"), "c", id="missing-last"),
        pytest.param((), "a", id="no-alignments"),
    ],
)
def test_process_pe__missing_abort(present: tuple[str, ...], missing: str) -> None:
    header = create_header({})
    records = process_pe(
        alignments=_pe_alignments(header, present),
        fastqs=_pe_fastqs("abc"),
        missing="abort",
        header=header,
    )

    with pytest.raises(ArchivalError, match=f"alignment for '{missing}' not found"):
        list(records)


@pytest.mark.parametrize("missing", ["add", "abort"])
@pytest.mark.parametrize(
    ("alignments", "fastqs"),
    [
        pytest.param("abcd", "abc", id="extra-last"),
        pytest.param("abxc", "abc", id="extra-middle"),
        pytest.param("xabc", "abc", id="extra-first"),
        pytest.param("bac", "abc", id="different-order"),
        pytest.param("abc", "", id="no-fastq-reads"),
    ],
)
def test_process_se__alignments_not_in_fastq(
    alignments: str,
    fastqs: str,
    missing: Literal["add", "abort"],
) -> None:
    header = create_header({})
    records = process_se(
        alignments=_se_alignments(header, alignments),
        fastqs=_se_fastqs(fastqs),
        missing=missing,
        header=header,
    )

    with pytest.raises(ArchivalError, match=r"not found|more records than"):
        list(records)


@pytest.mark.parametrize("missing", ["add", "abort"])
@pytest.mark.parametrize(
    ("alignments", "fastqs"),
    [
        pytest.param("abcd", "abc", id="extra-last"),
        pytest.param("abxc", "abc", id="extra-middle"),
        pytest.param("xabc", "abc", id="extra-first"),
        pytest.param("bac", "abc", id="different-order"),
        pytest.param("abc", "", id="no-fastq-reads"),
    ],
)
def test_process_pe__alignments_not_in_fastq(
    alignments: str,
    fastqs: str,
    missing: Literal["add", "abort"],
) -> None:
    header = create_header({})
    records = process_pe(
        alignments=_pe_alignments(header, alignments),
        fastqs=_pe_fastqs(fastqs),
        missing=missing,
        header=header,
    )

    with pytest.raises(ArchivalError, match=r"not found|more records than"):
        list(records)


@pytest.mark.parametrize("missing", ["add", "abort"])
def test_process_se__no_input(missing: Literal["add", "abort"]) -> None:
    header = create_header({})
    records = process_se(alignments=[], fastqs=[], missing=missing, header=header)

    assert list(records) == []


@pytest.mark.parametrize("missing", ["add", "abort"])
def test_process_pe__no_input(missing: Literal["add", "abort"]) -> None:
    header = create_header({})
    records = process_pe(alignments=[], fastqs=[], missing=missing, header=header)

    assert list(records) == []


def test_process_se__missing_add_without_alignments() -> None:
    header = create_header({})
    records = process_se(
        alignments=[], fastqs=_se_fastqs("abc"), missing="add", header=header
    )

    assert [it.query_name for it in records] == ["a", "b", "c"]


def test_process_pe__missing_add_without_alignments() -> None:
    header = create_header({})
    records = process_pe(
        alignments=[], fastqs=_pe_fastqs("abc"), missing="add", header=header
    )

    assert _summarize(records) == [
        (name, flag, None, [f"An:/{mate}"])
        for name in "abc"
        for mate, flag in ((1, 0x4D), (2, 0x8D))
    ]


def _header_with_read_group() -> pysam.AlignmentHeader:
    return pysam.AlignmentHeader.from_dict(
        {"SQ": [{"SN": "chr", "LN": 1000}], "RG": [{"ID": "lib1", "SM": "sample"}]}
    )


def test_process_se__read_group() -> None:
    header = _header_with_read_group()
    alignments = [
        create_record(
            header,
            name="b",
            ref_name="chr",
            ref_pos=100,
            cigar="50M",
            seq="N" + DEFAULT_SEQ[1:],
            qual=DEFAULT_QUAL,
            tags=[("RG", "lib1", "Z")],
        ),
    ]

    records = process_se(
        alignments=alignments, fastqs=_se_fastqs("ab"), missing="add", header=header
    )

    # added reads and archived copies are assigned to the read group
    assert [(it.query_name, it.get_tag("RG")) for it in records] == [
        ("a", "lib1"),
        ("b:::modified", "lib1"),
        ("b", "lib1"),
    ]


def test_process_pe__read_group() -> None:
    header = _header_with_read_group()
    alignments = [
        create_record(
            header,
            name="b",
            ref_name="chr",
            ref_pos=100,
            cigar="50M",
            seq="N" + DEFAULT_SEQ[1:],
            qual=DEFAULT_QUAL,
            tags=[("RG", "lib1", "Z")],
        ),
    ]

    records = process_pe(
        alignments=alignments, fastqs=_pe_fastqs("ab"), missing="add", header=header
    )

    # added reads and archived copies are assigned to the read group
    assert [(it.query_name, it.get_tag("RG")) for it in records] == [
        ("a", "lib1"),
        ("a", "lib1"),
        ("b:::modified", "lib1"),
        ("b", "lib1"),
        ("b", "lib1"),
    ]


########################################################################################
## unarchive_record


def test_unarchive_record__minimal() -> None:
    record = create_record(create_header({}), name="dummy", flag=0x4)

    read = unarchive_record(record)

    assert (read.name, read.mate, read.meta, read.seq, read.qual) == (
        "dummy",
        None,
        None,
        "",
        array.array("B"),
    )


def test_unarchive_record__unnamed_record() -> None:
    record = pysam.AlignedSegment(create_header({}))

    with pytest.raises(ArchivalError, match="Unnamed alignments are not supported"):
        unarchive_record(record)


@pytest.mark.parametrize("reverse", [False, True])
def test_unarchive_record__complete(*, reverse: bool) -> None:
    seq, qual = _normalize_orientation(DEFAULT_SEQ, DEFAULT_QUAL, reverse=reverse)
    record = create_record(
        create_header({"chr": 1000}),
        name="dummy",
        flag=0x10 if reverse else 0,
        ref_name="chr",
        ref_pos=100,
        cigar="5S45M",
        seq=seq,
        qual=qual,
        tags=[("An", "/1", "Z"), ("Am", "meta data", "Z")],
    )

    read = unarchive_record(record)

    assert (read.name, read.mate, read.meta, read.seq, read.qual) == (
        "dummy",
        "/1",
        "meta data",
        DEFAULT_SEQ,
        DEFAULT_QUAL_ARRAY,
    )
    assert read.separator == " "


########################################################################################
## try_get_tag / get_read_flags / flag_read


type TagType = Literal["A", "i", "f", "Z", "H", "B", "c", "C", "s", "S", "I"]
type Tag = tuple[str, int | float | str | array.array[int], TagType | None]


def _tagged_record(*tags: Tag) -> pysam.AlignedSegment:
    record = create_record(create_header({}), name="dummy", flag=0x4)
    for key, value, value_type in tags:
        record.set_tag(key, value, value_type)

    return record


def test_try_get_tag__missing_tag() -> None:
    assert try_get_tag(_tagged_record(), "An") is None


def test_try_get_tag__string_tag() -> None:
    assert try_get_tag(_tagged_record(("An", "/1", "Z")), "An") == "/1"


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param(("An", "1", "A"), id="A"),
        pytest.param(("An", 1, "i"), id="i"),
        pytest.param(("An", 1.0, "f"), id="f"),
        pytest.param(("An", "1AE301", "H"), id="H"),
        pytest.param(("An", array.array("B", [1, 2]), None), id="B"),
    ],
)
def test_try_get_tag__invalid_tag_types(tag: Tag) -> None:
    with pytest.raises(UnarchivalError, match="tag 'An' is invalid"):
        try_get_tag(_tagged_record(tag), "An")


def test_get_read_flags__missing_tag() -> None:
    assert get_read_flags(_tagged_record()) == 0


INTEGER_TYPES: tuple[TagType, ...] = ("c", "C", "s", "S", "i", "I")


@pytest.mark.parametrize("value_type", INTEGER_TYPES)
def test_get_read_flags__integer_types(value_type: TagType) -> None:
    assert get_read_flags(_tagged_record(("Af", 6, value_type))) == 6


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param(("Af", "6", "Z"), id="Z"),
        pytest.param(("Af", "6", "A"), id="A"),
        pytest.param(("Af", 6.0, "f"), id="f"),
        pytest.param(("Af", array.array("B", [6]), None), id="B"),
    ],
)
def test_get_read_flags__invalid_tag_types(
    tag: Tag,
) -> None:
    with pytest.raises(ArchivalError, match="'dummy' already has invalid Af tag"):
        get_read_flags(_tagged_record(tag))


def test_flag_read() -> None:
    record = flag_read(_tagged_record(), ArchivalFlag.Archived | ArchivalFlag.Merged)

    assert record.get_tag("Af", with_value_type=True) == (10, "i")
    assert get_read_flags(record) == ArchivalFlag.Archived | ArchivalFlag.Merged


def test_flag_read__existing_flags() -> None:
    with pytest.raises(ArchivalError, match="dummy already has Af tag"):
        flag_read(_tagged_record(("Af", 0, "i")), ArchivalFlag.Skip)


########################################################################################
## archive_read / unarchive_record -- meta-data


def _bytes(value: bytes) -> array.array[int]:
    return array.array("B", value)


# The separator and meta-data of a FASTQ header, and the expected `Am` tag
META_DATA = [
    pytest.param(" ", "meta data", ("meta data", "Z"), id="meta-data"),
    pytest.param(" ", "", ("", "Z"), id="empty"),
    pytest.param(" ", " leading space", (" leading space", "Z"), id="leading-space"),
    pytest.param(" ", "~!", ("~!", "Z"), id="printable"),
    pytest.param("\t", "meta", (_bytes(b"\tmeta"), "BC"), id="tab-separator"),
    pytest.param("\t", "", (_bytes(b"\t"), "BC"), id="empty-after-tab"),
    pytest.param(
        "\t",
        "BC:Z:ACGT\tRX:Z:TTGA",
        (_bytes(b"\tBC:Z:ACGT\tRX:Z:TTGA"), "BC"),
        id="samtools-tags",
    ),
    pytest.param(" ", "a\tb", (_bytes(b" a\tb"), "BC"), id="tab-in-meta-data"),
    pytest.param("\v", "meta", (_bytes(b"\vmeta"), "BC"), id="vertical-tab"),
    pytest.param("\f", "meta", (_bytes(b"\fmeta"), "BC"), id="form-feed"),
    pytest.param("\r", "meta", (_bytes(b"\rmeta"), "BC"), id="carriage-return"),
    pytest.param(" ", "caf\udce9", (_bytes(b" caf\xe9"), "BC"), id="non-ascii"),
    pytest.param(
        " ",
        "a\x00\x1f\x7fb",
        (_bytes(b" a\x00\x1f\x7fb"), "BC"),
        id="control-chars",
    ),
]


@pytest.mark.parametrize(("separator", "meta", "tag"), META_DATA)
def test_archive_read__meta_data(
    separator: str,
    meta: str,
    tag: tuple[str | array.array[int], str],
) -> None:
    fastq = _create_fastq(meta=meta, separator=separator)
    record = archive_read(fastq, header=create_header({}))

    assert record.get_tag("Am", with_value_type=True) == tag


def test_archive_read__no_meta_data() -> None:
    record = archive_read(_create_fastq(), header=create_header({}))

    assert not record.has_tag("Am")


@pytest.mark.parametrize(("separator", "meta", "tag"), META_DATA)
def test_unarchive_record__meta_data(
    separator: str,
    meta: str,
    tag: tuple[str | array.array[int], str],
) -> None:
    value, value_type = tag
    record = _tagged_record(("Am", value, "Z" if value_type == "Z" else None))

    read = unarchive_record(record)

    assert (read.separator, read.meta) == (separator, meta)


@pytest.mark.parametrize(("separator", "meta", "tag"), META_DATA)
@pytest.mark.parametrize("mate", [None, "/1"])
def test_archive_read__headers_are_restored(
    separator: str,
    meta: str,
    tag: tuple[str | array.array[int], str],  # noqa: ARG001
    mate: str | None,
) -> None:
    fastq = _create_fastq(mate=mate, meta=meta, separator=separator)
    record = archive_read(fastq, header=create_header({}))

    assert unarchive_record(record).header == fastq.header


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param(("Am", "1", "A"), id="A"),
        pytest.param(("Am", 1, "i"), id="i"),
        pytest.param(("Am", 1.0, "f"), id="f"),
        pytest.param(("Am", "1AE301", "H"), id="H"),
        pytest.param(("Am", _bytes(b"meta"), None), id="B-without-separator"),
        pytest.param(("Am", array.array("b", b"\tmeta"), None), id="B-signed"),
        pytest.param(("Am", array.array("H", [9, 65]), None), id="B-uint16"),
    ],
)
def test_unarchive_record__invalid_meta_data(tag: Tag) -> None:
    with pytest.raises(UnarchivalError, match="tag 'Am' is invalid"):
        unarchive_record(_tagged_record(tag))


########################################################################################
## Safety nets


def _trimmed_record() -> tuple[pysam.AlignmentHeader, pysam.AlignedSegment]:
    header = create_header({"chr": 1000})
    record = create_record(
        header,
        name="dummy",
        ref_name="chr",
        ref_pos=123,
        cigar="20M2I18M",
        seq=DEFAULT_SEQ[5:45],
        qual=DEFAULT_QUAL[5:45],
    )

    return header, record


def _set_alignment(
    record: pysam.AlignedSegment,
    *,
    seq: str,
    qual: str,
    cigar: str,
) -> None:
    record.query_sequence = seq
    record.query_qualities = phred33_to_array(qual)
    record.cigarstring = cigar


@pytest.mark.parametrize(
    ("seq", "qual", "cigar", "message"),
    [
        pytest.param(
            DEFAULT_SEQ[::-1],
            DEFAULT_QUAL,
            "5S20M2I18M5S",
            "sequence not restored",
            id="sequence",
        ),
        pytest.param(
            DEFAULT_SEQ,
            DEFAULT_QUAL[::-1],
            "5S20M2I18M5S",
            "qualities not restored",
            id="qualities",
        ),
        pytest.param(
            DEFAULT_SEQ,
            DEFAULT_QUAL,
            "5S20M2I18M",
            re.escape("cigar length (45) does not match query length (50)"),
            id="cigar-length",
        ),
        pytest.param(
            DEFAULT_SEQ,
            DEFAULT_QUAL,
            "20M2I18M10S",
            "alignment mismatch",
            id="shifted-alignment",
        ),
        pytest.param(
            DEFAULT_SEQ,
            DEFAULT_QUAL,
            "5S20M1I19M5S",
            "alignment mismatch",
            id="changed-alignment",
        ),
    ],
)
def test_archive_se_record__invalid_updates_are_detected(
    monkeypatch: pytest.MonkeyPatch,
    seq: str,
    qual: str,
    cigar: str,
    message: str,
) -> None:
    def _update_alignment(
        record: pysam.AlignedSegment,
        read: Fastq,  # noqa: ARG001
        index: int,  # noqa: ARG001
    ) -> None:
        _set_alignment(record, seq=seq, qual=qual, cigar=cigar)

    monkeypatch.setattr(archive_bam.archive, "_update_alignment", _update_alignment)
    header, record = _trimmed_record()

    with pytest.raises(ArchivalError, match=message):
        list(archive_se_record(record, _create_fastq(), header=header))
