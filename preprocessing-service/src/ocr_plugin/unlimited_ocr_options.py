"""Custom Docling OCR adapter for Baidu Unlimited-OCR.

Integrates with Docling's plugin interface by subclassing OcrOptions and OcrBaseModel.
POSTs page images to the Unlimited-OCR inference server and returns TextCell objects.
"""

import base64
import io
from collections.abc import Iterable
from typing import Any

import httpx
from docling.datamodel.pipeline_options import OcrOptions
from docling.models.ocr_base_model import OcrBaseModel
from PIL import Image as PILImage
from pydantic import BaseModel
from rich.console import Console

console = Console(stderr=True)


class BBox(BaseModel):
    """Bounding box with absolute pixel coordinates."""

    left: float
    top: float
    right: float
    bottom: float
    coord_origin: str = "TOPLEFT"


class TextCell(BaseModel):
    """Represents a recognized text region on a page."""

    text: str
    bbox: BBox
    confidence: float = 1.0


class UnlimitedOcrOptions(OcrOptions):
    """Configuration options for the Unlimited-OCR backend."""

    server_url: str = "http://localhost:8080/predict"
    timeout: float = 120.0
    ocr_type: str = "unlimited_ocr"


class UnlimitedOcrModel(OcrBaseModel):
    """Docling OCR model that delegates inference to an Unlimited-OCR server.

    Accepts page images, encodes them as base64 PNG, POSTs them to the server,
    and returns TextCell objects with bounding boxes for each recognized text region.
    """

    def __init__(
        self,
        enabled: bool,
        options: UnlimitedOcrOptions,
    ) -> None:
        super().__init__(enabled=enabled, options=options)
        self.options: UnlimitedOcrOptions = options
        self._client = httpx.Client(
            base_url=options.server_url,
            timeout=options.timeout,
        )

    def __call__(
        self,
        page_batches: Iterable[Any],
    ) -> Iterable[Any]:
        """Run OCR on batches of pages.

        Iterates over page batches. Each page must have an `image` attribute
        containing a PIL Image. Detected text cells are attached as `cells`
        on each page.

        Args:
            page_batches: Iterable of page-batch iterables. Each page object
                must expose a `.image` (PIL.Image.Image) and `.size` (width, height).

        Returns:
            The same page_batches structure, with cells populated on each page.
        """
        for page_batch in page_batches:
            for page in page_batch:
                if not self.enabled:
                    continue

                pil_image: PILImage.Image = page.image
                page_width, page_height = page.size

                cells = self._process_image(pil_image, page_width, page_height)
                page.cells = cells

        return page_batches

    def _process_image(
        self,
        image: PILImage.Image,
        page_width: float,
        page_height: float,
    ) -> list[TextCell]:
        """Encode an image, call the OCR server, and parse results.

        Args:
            image: PIL Image of the page.
            page_width: Width of the page in points.
            page_height: Height of the page in points.

        Returns:
            List of TextCell objects with bounding boxes in page coordinates.
        """
        img_bytes = io.BytesIO()
        image.save(img_bytes, format="PNG")
        img_b64 = base64.b64encode(img_bytes.getvalue()).decode("ascii")

        try:
            response = self._client.post(
                "",
                json={"image": img_b64},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            console.print(
                f"[red]OCR server returned {exc.response.status_code}: "
                f"{exc.response.text[:200]}[/red]"
            )
            return []
        except httpx.ConnectError:
            console.print(f"[red]Cannot connect to OCR server at {self.options.server_url}[/red]")
            return []

        result = response.json()
        return self._parse_ocr_response(result, page_width, page_height)

    def _parse_ocr_response(
        self,
        result: dict[str, Any],
        page_width: float,
        page_height: float,
    ) -> list[TextCell]:
        """Parse the OCR server response into TextCell objects.

        The server is expected to return a JSON object with a "results" key
        containing a list of detections. Each detection has:
          - "text": str
          - "polygon": [x1, y1, x2, y2, x3, y3, x4, y4] (4-corner polygon)
          - "confidence": float (optional, defaults to 1.0)

        Polygons are normalized to [0, 1] range and scaled to page dimensions.

        Args:
            result: Parsed JSON response from the OCR server.
            page_width: Page width in points for coordinate scaling.
            page_height: Page height in points for coordinate scaling.

        Returns:
            List of TextCell objects.
        """
        detections = result.get("results", [])
        cells: list[TextCell] = []

        for det in detections:
            text = det.get("text", "").strip()
            if not text:
                continue

            polygon = det.get("polygon", [])
            confidence = det.get("confidence", 1.0)

            if len(polygon) < 8:
                continue

            # Polygon corners: [x1,y1, x2,y2, x3,y3, x4,y4]
            # Coordinates may be normalized [0,1] or absolute pixels.
            # Assume normalized if max value <= 1.0.
            xs = [polygon[i] for i in range(0, 8, 2)]
            ys = [polygon[i] for i in range(1, 8, 2)]

            max_coord = max(max(xs), max(ys))
            if max_coord <= 1.0:
                # Normalized coordinates -> scale to page dimensions
                xs = [x * page_width for x in xs]
                ys = [y * page_height for y in ys]

            bbox = BBox(
                left=float(min(xs)),
                top=float(min(ys)),
                right=float(max(xs)),
                bottom=float(max(ys)),
            )

            cells.append(
                TextCell(
                    text=text,
                    bbox=bbox,
                    confidence=float(confidence),
                )
            )

        return cells
