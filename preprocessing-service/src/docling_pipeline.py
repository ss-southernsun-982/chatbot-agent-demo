"""Core document parsing pipeline using Docling with Unlimited-OCR backend."""

from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from rich.console import Console

from src.config import Config
from src.ocr_plugin.unlimited_ocr_options import UnlimitedOcrModel, UnlimitedOcrOptions

console = Console(stderr=True)


class DocumentPipeline:
    """Parses documents (PDF, DOCX, PPTX) into Markdown using Docling.

    When UNLIMITED_OCR_SERVER_URL is configured, the pipeline uses the
    Unlimited-OCR backend for OCR; otherwise it falls back to Docling's
    built-in OCR.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._converter = self._build_converter()

    def _build_converter(self) -> DocumentConverter:
        """Construct a DocumentConverter with the Unlimited-OCR plugin.

        Returns:
            Configured DocumentConverter instance.
        """
        ocr_options = UnlimitedOcrOptions(
            server_url=self._config.UNLIMITED_OCR_SERVER_URL,
        )

        ocr_model = UnlimitedOcrModel(
            enabled=True,
            options=ocr_options,
        )

        pdf_pipeline_options = PdfPipelineOptions()
        pdf_pipeline_options.do_ocr = True
        pdf_pipeline_options.ocr_options = ocr_options

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pdf_pipeline_options,
                ),
            },
            ocr_model=ocr_model,
        )

        return converter

    def process_document(self, file_path: Path) -> str:
        """Parse a document and return its content as Markdown.

        Args:
            file_path: Path to the document file (PDF, DOCX, or PPTX).

        Returns:
            Markdown string of the parsed document content.

        Raises:
            FileNotFoundError: If the file does not exist.
            RuntimeError: If Docling fails to parse the document.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        console.print(f"[cyan]Parsing:[/cyan] {file_path.name}")

        try:
            result = self._converter.convert(str(file_path))
        except Exception as exc:
            raise RuntimeError(f"Failed to parse document {file_path.name}: {exc}") from exc

        markdown = result.document.export_to_markdown()
        console.print(f"[green]Parsed:[/green] {file_path.name} ({len(markdown)} chars)")
        return markdown
