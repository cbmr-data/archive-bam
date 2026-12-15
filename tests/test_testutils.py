# SPDX-FileCopyrightText: 2026 Mikkel Schubert
# SPDX-License-Identifier: MIT
import pytest

from .testutils import create_header, create_record, to_dict


def test_create_header() -> None:
    assert to_dict(create_header({})) == {"SQ": []}
    assert to_dict(create_header({"chr1": 1234})) == {
        "SQ": [{"LN": 1234, "SN": "chr1"}]
    }
    assert to_dict(create_header({"chr1": 1234, "chr2": 5678})) == {
        "SQ": [{"LN": 1234, "SN": "chr1"}, {"LN": 5678, "SN": "chr2"}]
    }


def test_create_record__empty_record() -> None:
    record = create_record(create_header({}), name="test")
    assert to_dict(record) == {
        "name": "test",
        "flag": "0",
        "ref_name": "*",
        "ref_pos": "0",
        "map_quality": "0",
        "cigar": "*",
        "next_ref_name": "*",
        "next_ref_pos": "0",
        "length": "0",
        "seq": "*",
        "qual": "*",
        "tags": [],
    }


def test_create_record__unmapped_record() -> None:
    record = create_record(
        create_header({}),
        name="test",
        flag=0x4,
        seq="ACGTN",
        qual="12345",
    )
    assert to_dict(record) == {
        "name": "test",
        "flag": "4",
        "ref_name": "*",
        "ref_pos": "0",
        "map_quality": "0",
        "cigar": "*",
        "next_ref_name": "*",
        "next_ref_pos": "0",
        "length": "0",
        "seq": "ACGTN",
        "qual": "12345",
        "tags": [],
    }


def test_create_record__mapped_record() -> None:
    record = create_record(
        create_header({"chr1": 54321}),
        name="test",
        flag=0,
        ref_name="chr1",
        ref_pos=123,
        map_quality=17,
        cigar="1S4M",
        seq="ACGTN",
        qual="12345",
    )
    assert to_dict(record) == {
        "name": "test",
        "flag": "0",
        "ref_name": "chr1",
        "ref_pos": "124",  # 1-based
        "map_quality": "17",
        "cigar": "1S4M",
        "next_ref_name": "*",
        "next_ref_pos": "0",
        "length": "0",
        "seq": "ACGTN",
        "qual": "12345",
        "tags": [],
    }


def test_create_record__paired_read() -> None:
    record = create_record(
        create_header({"chr1": 54321, "chr2": 10001}),
        name="test",
        flag=0x41,
        ref_name="chr2",
        ref_pos=123,
        map_quality=17,
        next_ref_name="chr1",
        next_ref_pos=3002,
        cigar="1S4M",
        seq="ACGTN",
        qual="12345",
    )
    assert to_dict(record) == {
        "name": "test",
        "flag": "65",
        "ref_name": "chr2",
        "ref_pos": "124",  # 1-based
        "map_quality": "17",
        "cigar": "1S4M",
        "next_ref_name": "chr1",
        "next_ref_pos": "3003",  # 1-based
        "length": "0",
        "seq": "ACGTN",
        "qual": "12345",
        "tags": [],
    }


def test_create_record__invalid_reference_name() -> None:
    with pytest.raises(KeyError, match="unknown reference name 'chr3'"):
        create_record(
            create_header({"chr1": 54321, "chr2": 10001}),
            name="test",
            ref_name="chr3",
            ref_pos=123,
        )


def test_create_record__invalid_reference_position() -> None:
    with pytest.raises(ValueError, match="invalid reference start position -1"):
        create_record(
            create_header({"chr1": 54321, "chr2": 10001}),
            name="test",
            ref_name="chr1",
            ref_pos=-1,
        )
    with pytest.raises(ValueError, match="invalid reference start position 54321"):
        create_record(
            create_header({"chr1": 54321, "chr2": 10001}),
            name="test",
            ref_name="chr1",
            ref_pos=54321,
        )


def test_create_record__missing_reference_position() -> None:
    with pytest.raises(ValueError, match="no reference start position"):
        create_record(
            create_header({"chr1": 54321, "chr2": 10001}),
            name="test",
            ref_name="chr1",
        )


def test_create_record__missing_reference_name() -> None:
    with pytest.raises(ValueError, match="no reference name"):
        create_record(
            create_header({"chr1": 54321, "chr2": 10001}),
            name="test",
            ref_pos=1234,
        )


def test_create_record__tags() -> None:
    record = create_record(
        create_header({"chr1": 54321, "chr2": 10001}),
        name="test",
        flag=0x4,
        seq="ACGTN",
        qual="12345",
        tags=[("NM", 1, "i"), ("RG", "L1", "Z")],
    )
    assert to_dict(record) == {
        "name": "test",
        "flag": "4",
        "ref_name": "*",
        "ref_pos": "0",  # 1-based
        "map_quality": "0",
        "cigar": "*",
        "next_ref_name": "*",
        "next_ref_pos": "0",  # 1-based
        "length": "0",
        "seq": "ACGTN",
        "qual": "12345",
        "tags": ["NM:i:1", "RG:Z:L1"],
    }
