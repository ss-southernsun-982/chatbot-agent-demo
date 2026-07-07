# Preprocessing Service

Docling + Unlimited-OCR document parsing pipeline. Runs on demand (GPU-heavy bursts).

## Overview

Parses documents (PDF, DOCX, PPTX) using Docling with Unlimited-OCR as the OCR backend. Outputs structured Markdown files to a shared directory consumed by the main service.

## Setup

```bash
cp .env.example .env
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Usage

### Start the OCR inference server (separate process)

Unlimited-OCR runs as an sglang/vLLM inference server. Start it independently and set `UNLIMITED_OCR_SERVER_URL` in `.env`.

### Run the pipeline

```bash
python -m src.run_pipeline
```

### Idempotency

The pipeline tracks processed files in `.processed_manifest.json` using `SHA-256(content)` as the key. If content hasn't changed, the file is skipped.

### Atomic writes

Output files are written as `*.md.tmp` first, then atomically renamed. Half-written Markdown is never exposed.

## Output Convention

Every parsed file follows:

```
{YYYYMMDD}_{stem}_{sha1[:4]}.md
```

Example: `20260707_financial_report_a3f2.md`

Reprocessing creates a **new file**. Old outputs are never deleted.

## Project Structure

```
preprocessing-service/
├── pyproject.toml
├── README.md
├── .env.example
├── data/
│   ├── raw_documents/       # Input documents
│   └── parsed_output/       # Output Markdown (shared with main-service)
└── src/
    ├── config.py            # Pydantic settings
    ├── ocr_plugin/
    │   └── unlimited_ocr_options.py  # Custom Docling OCR adapter
    ├── docling_pipeline.py  # Core parsing logic
    ├── naming.py            # Filename convention utilities
    └── run_pipeline.py      # Entry point
```

## License Compatibility

| Library | License | Production OK |
|---------|---------|---------------|
| Unlimited-OCR | MIT | ✅ |
| jina-colbert-v2 | Apache-2.0 | ✅ |
| jina-embeddings-v3 | Apache-2.0 | ✅ |
| Docling | MIT | ✅ |
