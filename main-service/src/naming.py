"""Output filename conventions for parsed documents.

Filename format: {YYYYMMDD}_{stem}_{hash4}.md

This module is shared between preprocessing-service and main-service.
The preprocessing-service writes files with this convention;
the main-service reads and parses them during ingestion.
"""

import re
from datetime import date


def format_output_filename(
    original_filename: str,
    processed_at: date,
    content_hash: str,
) -> str:
    """Return '{YYYYMMDD}_{stem}_{hash4}.md'.

    Args:
        original_filename: The original document filename (with or without extension).
        processed_at: The date the document was processed.
        content_hash: Full SHA-256 hex digest of the file content.

    Returns:
        Formatted output filename, e.g. '20260707_my_report_a1b2.md'.
    """
    # Strip extension from original_filename
    stem = original_filename.rsplit(".", 1)[0] if "." in original_filename else original_filename

    # Sanitize stem: replace spaces and special characters with underscores
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", stem)
    stem = stem.strip("_").lower()

    # Collapse consecutive underscores
    stem = re.sub(r"_+", "_", stem)

    hash4 = content_hash[:4]
    date_str = processed_at.strftime("%Y%m%d")
    return f"{date_str}_{stem}_{hash4}.md"


def parse_output_filename(filename: str) -> tuple[date, str, str]:
    """Inverse operation of format_output_filename.

    Args:
        filename: The formatted output filename, e.g. '20260707_my_report_a1b2.md'.

    Returns:
        Tuple of (processed_date, stem, hash4).

    Raises:
        ValueError: If the filename does not match the expected format.
    """
    # Strip .md extension
    if not filename.endswith(".md"):
        raise ValueError(f"Filename must end with .md: {filename}")

    base = filename[:-3]

    # Split on first underscore to get date part
    parts = base.split("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Filename has no underscore separator: {filename}")

    date_str = parts[0]
    remainder = parts[1]

    # Parse YYYYMMDD date
    if len(date_str) != 8 or not date_str.isdigit():
        raise ValueError(f"Invalid date portion in filename: {date_str}")

    try:
        processed_date = date(
            year=int(date_str[:4]),
            month=int(date_str[4:6]),
            day=int(date_str[6:8]),
        )
    except ValueError as exc:
        raise ValueError(f"Invalid date value in filename: {date_str}") from exc

    # Split remainder on last underscore to get stem and hash4
    last_underscore = remainder.rfind("_")
    if last_underscore == -1:
        raise ValueError(f"Cannot extract hash4 from filename: {filename}")

    stem = remainder[:last_underscore]
    hash4 = remainder[last_underscore + 1 :]

    # Validate hash4: must be exactly 4 hex characters
    if len(hash4) != 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", hash4):
        raise ValueError(f"Invalid hash4 in filename: {hash4}")

    if not stem:
        raise ValueError(f"Empty stem in filename: {filename}")

    return (processed_date, stem, hash4)
