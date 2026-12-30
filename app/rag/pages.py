"""Draws PDF pages as images, with a passage highlighted."""

import struct
import unicodedata
import zlib
from threading import Lock

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from app.errors import InvalidDocumentError

Rectangle = tuple[float, float, float, float]  # left, bottom, right, top

SCALE = 2  # 144 dpi, sharp on high-density screens
MAX_SIDE_PIXELS = 4000
HIGHLIGHT_RGBA = (244, 206, 188, 255)

# PDFium is not thread-safe and FastAPI runs the routes in several threads.
_lock = Lock()


def draw_page(content: bytes, number: int, passage: str) -> tuple[bytes, bool] | None:
    """Return the page as PNG and whether the passage was found on it.

    Return None if the page does not exist.
    """
    try:
        with _lock, pdfium.PdfDocument(content) as pdf:
            if not 1 <= number <= len(pdf):
                return None
            page = pdf[number - 1]
            rectangles = merge_lines(find_rectangles(page.get_textpage(), passage))
            for rectangle in rectangles:
                highlight(page, *rectangle)
            scale = min(SCALE, MAX_SIDE_PIXELS / max(page.get_size()))
            bitmap = page.render(scale=scale, rev_byteorder=True)
            return encode_png(bitmap), bool(rectangles)
    except pdfium.PdfiumError as e:
        # PDFium can reject a file that pypdf was able to read.
        raise InvalidDocumentError("The page could not be drawn.") from e


def find_rectangles(textpage: pdfium.PdfTextPage, passage: str) -> list[Rectangle]:
    """Locate the passage, comparing only letters and digits.

    The passage was extracted by pypdf, which places spaces, line breaks and hyphens
    differently from PDFium.
    """
    letters = []
    positions = []
    for index in range(textpage.count_chars()):
        character = chr(pdfium_c.FPDFText_GetUnicode(textpage, index))
        for letter in normalise(character):
            letters.append(letter)
            positions.append(index)
    wanted = normalise(passage)
    start = "".join(letters).find(wanted) if wanted else -1
    if start < 0:
        return []
    first = positions[start]
    last = positions[start + len(wanted) - 1]
    count = textpage.count_rects(first, last - first + 1)
    return [textpage.get_rect(index) for index in range(count)]


def merge_lines(rectangles: list[Rectangle]) -> list[Rectangle]:
    """Join the pieces of each line, because overlaps would look darker."""
    merged: list[Rectangle] = []
    for left, bottom, right, top in rectangles:
        if merged:
            last = merged[-1]
            shared = min(top, last[3]) - max(bottom, last[1])
            if shared > 0.5 * min(top - bottom, last[3] - last[1]):
                merged[-1] = (
                    min(left, last[0]),
                    min(bottom, last[1]),
                    max(right, last[2]),
                    max(top, last[3]),
                )
                continue
        merged.append((left, bottom, right, top))
    return merged


def normalise(text: str) -> str:
    # NFKC also turns ligatures such as "ﬁ" into separate letters.
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(character for character in text if character.isalnum())


def highlight(
    page: pdfium.PdfPage, left: float, bottom: float, right: float, top: float
) -> None:
    rectangle = pdfium_c.FPDFPageObj_CreateNewRect(
        left - 1, bottom, right - left + 2, top - bottom
    )
    pdfium_c.FPDFPageObj_SetFillColor(rectangle, *HIGHLIGHT_RGBA)
    # Multiply keeps the text readable under the colour, like a real highlighter.
    pdfium_c.FPDFPageObj_SetBlendMode(rectangle, b"Multiply")
    pdfium_c.FPDFPath_SetDrawMode(rectangle, pdfium_c.FPDF_FILLMODE_WINDING, 0)
    pdfium_c.FPDFPage_InsertObject(page, rectangle)


def encode_png(bitmap: pdfium.PdfBitmap) -> bytes:
    """Encode an RGB bitmap. Simple enough to avoid an image library."""
    data = memoryview(bitmap.buffer).cast("B")
    row_size = bitmap.width * 3
    rows = b"".join(
        b"\0" + data[start : start + row_size]
        for start in range(0, bitmap.height * bitmap.stride, bitmap.stride)
    )

    def block(kind: bytes, body: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + checksum

    header = struct.pack(">IIBBBBB", bitmap.width, bitmap.height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + block(b"IHDR", header)
        + block(b"IDAT", zlib.compress(rows, 6))
        + block(b"IEND", b"")
    )
