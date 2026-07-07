"""Tests for the output filename convention (naming module)."""

from datetime import date

import pytest

from src.naming import format_output_filename, parse_output_filename


def test_format_output_filename() -> None:
    """Test that format_output_filename produces the expected format."""
    result = format_output_filename("financial report.pdf", date(2026, 7, 7), "a3f2b1c9")
    assert result == "20260707_financial_report_a3f2.md"


def test_format_output_filename_no_extension() -> None:
    """Test format with a filename that has no extension."""
    result = format_output_filename("report", date(2026, 1, 1), "abcd1234")
    assert result == "20260101_report_abcd.md"


def test_format_output_filename_special_characters() -> None:
    """Test that special characters in filename are sanitized."""
    result = format_output_filename("Q1 Report (Final)!.docx", date(2026, 3, 15), "ff0012ab")
    assert result == "20260315_q1_report_final_ff00.md"


def test_parse_output_filename() -> None:
    """Test that parse_output_filename correctly extracts components."""
    d, stem, hash4 = parse_output_filename("20260707_financial_report_a3f2.md")
    assert d == date(2026, 7, 7)
    assert stem == "financial_report"
    assert hash4 == "a3f2"


def test_parse_output_filename_uppercase_hash() -> None:
    """Test parsing with uppercase hex hash."""
    d, stem, hash4 = parse_output_filename("20260101_report_ABCD.md")
    assert d == date(2026, 1, 1)
    assert stem == "report"
    assert hash4 == "ABCD"


def test_parse_invalid_filename_no_md() -> None:
    """Test that non-.md filenames raise ValueError."""
    with pytest.raises(ValueError, match=r"\.md"):
        parse_output_filename("invalid.txt")


def test_parse_invalid_filename_no_underscore() -> None:
    """Test that filenames without underscores raise ValueError."""
    with pytest.raises(ValueError):
        parse_output_filename("invalid.md")


def test_parse_invalid_filename_bad_date() -> None:
    """Test that filenames with invalid date raise ValueError."""
    with pytest.raises(ValueError):
        parse_output_filename("abcdef_report_a1b2.md")


def test_parse_invalid_filename_short_hash() -> None:
    """Test that filenames with short hash raise ValueError."""
    with pytest.raises(ValueError):
        parse_output_filename("20260707_report_a1b.md")


def test_roundtrip() -> None:
    """Test that format -> parse roundtrip preserves the data."""
    original = format_output_filename("test.docx", date(2026, 1, 15), "abcd1234")
    d, stem, hash4 = parse_output_filename(original)
    assert d == date(2026, 1, 15)
    assert stem == "test"
    assert hash4 == "abcd"


def test_roundtrip_with_complex_filename() -> None:
    """Test roundtrip with a complex original filename."""
    original_stem = "Q2 Financial Report - Final Version"
    formatted = format_output_filename(
        f"{original_stem}.pdf",
        date(2026, 6, 30),
        "deadbeef12345678",
    )
    d, stem, hash4 = parse_output_filename(formatted)
    assert d == date(2026, 6, 30)
    assert hash4 == "dead"
    assert stem  # stem should be non-empty
