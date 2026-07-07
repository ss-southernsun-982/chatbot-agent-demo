"""Entry point for the preprocessing pipeline.

Scans RAW_DOCUMENTS_DIR for supported documents, parses them with Docling +
Unlimited-OCR, and writes Markdown output atomically to PARSED_OUTPUT_DIR.

Idempotency is enforced via .processed_manifest.json keyed by SHA-256(content).
"""

import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.config import Config
from src.docling_pipeline import DocumentPipeline
from src.naming import format_output_filename

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".pptx"})

console = Console(stderr=True)


def load_manifest(manifest_path: Path) -> dict[str, str]:
    """Load the processed files manifest from disk.

    Args:
        manifest_path: Path to .processed_manifest.json.

    Returns:
        Mapping of content SHA-256 hex digest to output filename.
        Returns an empty dict if the file does not exist or is invalid.
    """
    if not manifest_path.exists():
        return {}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            console.print("[yellow]Manifest is not a dict; starting fresh.[/yellow]")
            return {}
        return data
    except (json.JSONDecodeError, OSError) as exc:
        console.print(f"[yellow]Failed to read manifest: {exc}; starting fresh.[/yellow]")
        return {}


def save_manifest(manifest_path: Path, manifest: dict[str, str]) -> None:
    """Atomically write the manifest to disk.

    Args:
        manifest_path: Path to .processed_manifest.json.
        manifest: The manifest dict to persist.
    """
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    os.rename(str(tmp_path), str(manifest_path))


def compute_content_hash(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file's content.

    Args:
        file_path: Path to the file.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def discover_documents(raw_dir: Path) -> list[Path]:
    """Find all supported documents in the raw documents directory.

    Args:
        raw_dir: Directory to scan recursively.

    Returns:
        Sorted list of document paths with supported extensions.
    """
    if not raw_dir.exists():
        console.print(f"[red]Raw documents directory does not exist: {raw_dir}[/red]")
        return []

    documents: list[Path] = []
    for ext in SUPPORTED_EXTENSIONS:
        documents.extend(raw_dir.rglob(f"*{ext}"))
        documents.extend(raw_dir.rglob(f"*{ext.upper()}"))

    # Deduplicate (case-insensitive filesystems)
    seen: set[str] = set()
    unique: list[Path] = []
    for doc in sorted(documents):
        key = str(doc.resolve()).lower()
        if key not in seen:
            seen.add(key)
            unique.append(doc)

    return unique


def write_output_atomic(output_path: Path, content: str) -> None:
    """Write content to a file atomically using .tmp + os.rename.

    Args:
        output_path: Final destination path.
        content: Markdown content to write.
    """
    tmp_path = output_path.with_suffix(".md.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.rename(str(tmp_path), str(output_path))


def main() -> None:
    """Run the preprocessing pipeline."""
    config = Config()

    console.print("[bold cyan]Preprocessing Pipeline[/bold cyan]")
    console.print(f"  Raw documents : {config.RAW_DOCUMENTS_DIR.resolve()}")
    console.print(f"  Output dir    : {config.PARSED_OUTPUT_DIR.resolve()}")
    console.print(f"  OCR server    : {config.UNLIMITED_OCR_SERVER_URL}")
    console.print()

    # Ensure output directory exists
    config.PARSED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load manifest
    manifest = load_manifest(config.PROCESSED_MANIFEST_PATH)
    console.print(f"Manifest has {len(manifest)} entries.")

    # Discover documents
    documents = discover_documents(config.RAW_DOCUMENTS_DIR)
    if not documents:
        console.print("[yellow]No supported documents found.[/yellow]")
        sys.exit(0)

    console.print(f"Found {len(documents)} document(s) to evaluate.\n")

    # Build pipeline
    pipeline = DocumentPipeline(config)

    # Process documents
    skipped = 0
    processed = 0
    errors = 0
    today = date.today()

    results_table = Table(title="Pipeline Results")
    results_table.add_column("File", style="cyan")
    results_table.add_column("Status", style="bold")
    results_table.add_column("Output", style="dim")

    for doc_path in documents:
        content_hash = compute_content_hash(doc_path)

        # Check manifest for idempotency
        if content_hash in manifest:
            skipped += 1
            results_table.add_row(doc_path.name, "SKIPPED", manifest[content_hash])
            continue

        try:
            markdown = pipeline.process_document(doc_path)
        except Exception as exc:
            errors += 1
            console.print(f"[red]Error processing {doc_path.name}: {exc}[/red]")
            results_table.add_row(doc_path.name, "ERROR", str(exc)[:80])
            continue

        # Generate output filename
        output_filename = format_output_filename(
            original_filename=doc_path.name,
            processed_at=today,
            content_hash=content_hash,
        )
        output_path = config.PARSED_OUTPUT_DIR / output_filename

        # Write atomically
        write_output_atomic(output_path, markdown)

        # Update manifest
        manifest[content_hash] = output_filename
        processed += 1
        results_table.add_row(doc_path.name, "OK", output_filename)

    # Persist manifest
    save_manifest(config.PROCESSED_MANIFEST_PATH, manifest)

    # Print summary
    console.print()
    console.print(results_table)
    console.print()
    console.print(
        f"[bold]Summary:[/bold] {processed} processed, {skipped} skipped, {errors} errors"
    )


if __name__ == "__main__":
    main()
